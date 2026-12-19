import argparse
import gzip
import json
import os
import pickle
import time
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from tqdm import tqdm

from cs336_basics.pretokenization_example import find_chunk_boundaries
from cs336_basics.tokenizer import Tokenizer

_WORKER_TOKENIZER: Tokenizer | None = None


def _init_worker(ckpt_path: str, special_tokens: list[str]) -> None:
    global _WORKER_TOKENIZER
    with open(ckpt_path, "rb") as f:
        vocab, merges = pickle.load(f)
    _WORKER_TOKENIZER = Tokenizer(vocab, merges, special_tokens=special_tokens)


def _encode_chunk(task: tuple[str, int, int]) -> tuple[int, np.ndarray]:
    input_path, start, end = task
    assert _WORKER_TOKENIZER is not None
    with open(input_path, "rb") as f:
        f.seek(start)
        chunk = f.read(end - start).decode("utf-8", errors="ignore")
    token_ids = _WORKER_TOKENIZER.encode(chunk)
    return end - start, np.asarray(token_ids, dtype=np.uint16)


def tokenize_to_bin(
    input_path: Path,
    output_path: Path,
    ckpt_path: Path,
    special_tokens: list[str],
    buffer_size: int = 1_000_000,
    num_workers: int | None = None,
    chunk_mb: int = 8,
    log_path: Path | None = None,
) -> None:
    with open(ckpt_path, "rb") as f:
        vocab, merges = pickle.load(f)

    if len(vocab) > np.iinfo(np.uint16).max + 1:
        raise ValueError(f"vocab_size={len(vocab)} exceeds uint16 range (65536).")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    is_gz = input_path.suffix == ".gz"
    workers = num_workers if num_workers is not None else min(8, os.cpu_count() or 1)
    workers = max(1, workers)

    total_tokens = 0
    start_time = time.perf_counter()

    if not is_gz and workers > 1 and input_path.stat().st_size >= 1024 * 1024 and special_tokens:
        file_size = input_path.stat().st_size
        chunk_bytes = max(1, chunk_mb) * 1024 * 1024
        desired_chunks = max(workers * 4, (file_size + chunk_bytes - 1) // chunk_bytes)
        split_token = special_tokens[0].encode("utf-8")

        with open(input_path, "rb") as f:
            boundaries = find_chunk_boundaries(f, desired_chunks, split_token)

        tasks = [(str(input_path), s, e) for s, e in zip(boundaries[:-1], boundaries[1:]) if e > s]
        max_in_flight = workers * 2

        with (
            open(output_path, "wb") as out_f,
            ProcessPoolExecutor(
                max_workers=workers,
                initializer=_init_worker,
                initargs=(str(ckpt_path), special_tokens),
            ) as executor,
            tqdm(
                total=file_size,
                unit="B",
                unit_scale=True,
                desc=f"Tokenizing {input_path.name} ({workers}w)",
            ) as pbar,
        ):
            in_flight = deque()
            task_iter = iter(tasks)

            for _ in range(min(max_in_flight, len(tasks))):
                in_flight.append(executor.submit(_encode_chunk, next(task_iter)))

            while in_flight:
                fut = in_flight.popleft()
                n_bytes, arr = fut.result()
                arr.tofile(out_f)
                total_tokens += int(arr.size)
                pbar.update(n_bytes)

                try:
                    in_flight.append(executor.submit(_encode_chunk, next(task_iter)))
                except StopIteration:
                    pass
    else:
        tokenizer = Tokenizer(vocab, merges, special_tokens=special_tokens)
        opener = gzip.open if is_gz else open
        buf: list[int] = []
        file_size = None if is_gz else input_path.stat().st_size

        with (
            opener(input_path, "rt", encoding="utf-8", errors="ignore") as in_f,
            open(output_path, "wb") as out_f,
            tqdm(
                total=file_size,
                unit="B",
                unit_scale=True,
                desc=f"Tokenizing {input_path.name}",
            ) as pbar,
        ):
            for line in in_f:
                if not is_gz:
                    pbar.update(len(line.encode("utf-8", errors="ignore")))
                buf.extend(tokenizer.encode(line))
                if len(buf) >= buffer_size:
                    np.asarray(buf, dtype=np.uint16).tofile(out_f)
                    total_tokens += len(buf)
                    buf.clear()
            if buf:
                np.asarray(buf, dtype=np.uint16).tofile(out_f)
                total_tokens += len(buf)

    elapsed = time.perf_counter() - start_time
    out_bytes = output_path.stat().st_size
    result = {
        "input_path": str(input_path),
        "output_path": str(output_path),
        "ckpt_path": str(ckpt_path),
        "vocab_size": len(vocab),
        "num_workers": workers if not is_gz else 1,
        "total_tokens": total_tokens,
        "output_size_mb": round(out_bytes / (1024**2), 2),
        "elapsed_seconds": round(elapsed, 2),
        "tokens_per_second": round(total_tokens / elapsed, 2) if elapsed > 0 else 0.0,
    }

    log_path = log_path or Path(__file__).resolve().parent / "results" / f"tokenize-{output_path.stem}-logs.json"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    print(f"Done: {input_path} -> {output_path}")
    print(f"  Total tokens : {total_tokens:,}")
    print(f"  Output size  : {result['output_size_mb']:.2f} MB (uint16)")
    print(f"  Elapsed time : {elapsed:.2f} s ({result['tokens_per_second']:,.0f} tokens/s)")
    print(f"  Saved log    : {log_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Encode a text dataset into a uint16 binary token file.")
    parser.add_argument("--input_path", type=str, required=True, help="Path to raw text dataset (.txt or .txt.gz)")
    parser.add_argument("--output_path", type=str, required=True, help="Path to output uint16 .bin file")
    parser.add_argument("--ckpt_path", type=str, required=True, help="Path to BPE tokenizer checkpoint (.pkl)")
    parser.add_argument("--special_tokens", nargs="+", default=["<|endoftext|>"], help="List of special tokens")
    parser.add_argument("--buffer_size", type=int, default=1_000_000, help="Tokens to buffer before flushing (streaming mode)")
    parser.add_argument("--num_workers", type=int, default=None, help="Number of worker processes for .txt files (default: min(8, cpu_count))")
    parser.add_argument("--chunk_mb", type=int, default=8, help="Target chunk size in MB per parallel task")
    parser.add_argument("--log_path", type=str, default=None, help="Path to save JSON log (optional)")
    args = parser.parse_args()

    tokenize_to_bin(
        input_path=Path(args.input_path),
        output_path=Path(args.output_path),
        ckpt_path=Path(args.ckpt_path),
        special_tokens=args.special_tokens,
        buffer_size=args.buffer_size,
        num_workers=args.num_workers,
        chunk_mb=args.chunk_mb,
        log_path=Path(args.log_path) if args.log_path else None,
    )
