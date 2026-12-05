from __future__ import annotations

import gzip
import json
import pickle
import random
from pathlib import Path

from cs336_basics.tokenizer import Tokenizer

ROOT_DIR = Path(__file__).resolve().parent.parent
CKPT_DIR = Path(__file__).resolve().parent / "bpe_ckpt"
RESULTS_PATH = Path(__file__).resolve().parent / "results" / "bpe-eval-compression.json"

TINYSTORIES_DATA = ROOT_DIR / "data" / "TinyStoriesV2-GPT4-valid.txt"
OWT_DATA = ROOT_DIR / "data" / "owt_valid.txt.gz"
SPECIAL_TOKEN = "<|endoftext|>"


def load_tokenizer(ckpt_path: Path) -> Tokenizer:
    """Load (vocab, merges) tuple from a pickle checkpoint into Tokenizer."""
    with open(ckpt_path, "rb") as f:
        vocab, merges = pickle.load(f)
    return Tokenizer(vocab, merges, special_tokens=[SPECIAL_TOKEN])


def sample_documents(
    filepath: Path,
    num_docs: int = 10,
    pool_size: int = 1000,
    seed: int = 114504,
) -> list[str]:
    """Stream documents separated by <|endoftext|> and randomly sample num_docs."""
    opener = gzip.open if filepath.suffix == ".gz" else open
    docs: list[str] = []
    buf: list[str] = []

    with opener(filepath, "rt", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if SPECIAL_TOKEN in line:
                parts = line.split(SPECIAL_TOKEN)
                buf.append(parts[0])
                doc = "".join(buf).strip()
                if doc:
                    docs.append(doc)
                    if len(docs) >= pool_size:
                        break
                for mid in parts[1:-1]:
                    mid_doc = mid.strip()
                    if mid_doc:
                        docs.append(mid_doc)
                        if len(docs) >= pool_size:
                            break
                if len(docs) >= pool_size:
                    break
                buf = [parts[-1]]
            else:
                buf.append(line)

    if len(docs) < pool_size and buf:
        tail = "".join(buf).strip()
        if tail:
            docs.append(tail)

    if len(docs) < num_docs:
        raise ValueError(f"Only found {len(docs)} documents in {filepath}, need at least {num_docs}.")

    rng = random.Random(seed)
    return rng.sample(docs, num_docs)


def evaluate_compression(tokenizer: Tokenizer, docs: list[str]) -> dict[str, int | float]:
    """Encode documents to integer IDs and compute bytes/token compression ratio."""
    total_bytes = 0
    total_tokens = 0
    for doc in docs:
        total_bytes += len(doc.encode("utf-8"))
        token_ids = tokenizer.encode(doc)
        total_tokens += len(token_ids)

    ratio = total_bytes / total_tokens if total_tokens > 0 else 0.0
    return {
        "num_docs": len(docs),
        "total_bytes": total_bytes,
        "total_tokens": total_tokens,
        "bytes_per_token": round(ratio, 4),
    }


def main() -> None:
    seed = 42
    num_docs = 10
    pool_size = 1000

    ts_tokenizer = load_tokenizer(CKPT_DIR / "tinystories_data.pkl")
    owt_tokenizer = load_tokenizer(CKPT_DIR / "owt_data.pkl")

    ts_docs = sample_documents(TINYSTORIES_DATA, num_docs=num_docs, pool_size=pool_size, seed=seed)
    owt_docs = sample_documents(OWT_DATA, num_docs=num_docs, pool_size=pool_size, seed=seed)

    results = {
        "config": {
            "num_docs_per_dataset": num_docs,
            "pool_size": pool_size,
            "seed": seed,
            "tinystories_dataset": str(TINYSTORIES_DATA.relative_to(ROOT_DIR)),
            "owt_dataset": str(OWT_DATA.relative_to(ROOT_DIR)),
            "tinystories_vocab_size": len(ts_tokenizer.vocab),
            "owt_vocab_size": len(owt_tokenizer.vocab),
        },
        "evaluations": {
            "tinystories_10k_on_tinystories": evaluate_compression(ts_tokenizer, ts_docs),
            "owt_32k_on_owt": evaluate_compression(owt_tokenizer, owt_docs),
            "tinystories_10k_on_owt": evaluate_compression(ts_tokenizer, owt_docs),
            "owt_32k_on_tinystories": evaluate_compression(owt_tokenizer, ts_docs),
        },
    }

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print("Compression Ratio Evaluation (bytes/token):")
    for name, metrics in results["evaluations"].items():
        print(
            f"  - {name}: {metrics['bytes_per_token']} bytes/token "
            f"({metrics['total_bytes']} bytes / {metrics['total_tokens']} tokens)"
        )
    print(f"\nSaved results to: {RESULTS_PATH}")


if __name__ == "__main__":
    main()
