import os
from cs336_basics.pretokenization_example import find_chunk_boundaries
import regex as re
from concurrent.futures import ProcessPoolExecutor
from tqdm import tqdm
import pickle
from pathlib import Path
import json
import time
import psutil
import heapq
import threading
import argparse
from dataclasses import dataclass, field

PAT = re.compile(r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+""")

def process_chunk(
    tasks
) -> dict[str, int]:
    input_path: str | os.PathLike = tasks[0]
    special_tokens: list[str] = tasks[1]
    start, end = tasks[2]
    with open(input_path, "rb") as f:
        f.seek(start)
        chunk = f.read(end - start).decode("utf-8", errors="ignore")
        # Run pre-tokenization on your chunk and store the counts for each pre-token
        
        pattern = "|".join(re.escape(token) for token in special_tokens)
        documents = re.split(pattern, chunk)
        
        mp = {}
        for text in documents:
            for word in PAT.finditer(text):
                wo = word.group()
                if wo in mp:
                    mp[wo] += 1
                else:
                    mp[wo] = 1
        return mp
                 

class HeapItem:
    __slots__ = ("data", "score")

    def __init__(self, data: tuple[bytes, bytes], score: int):
        self.data = data
        self.score = score

    def __lt__(self, other: "HeapItem") -> bool:
        if self.score != other.score:
            return self.score > other.score
        return self.data > other.data  

def train_bpe(
    input_path: str | os.PathLike,
    vocab_size: int,
    special_tokens: list[str]
) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
    
    with open(input_path, "rb") as f:
        num_processes = 8
        num_chunks = 128
        boundaries = find_chunk_boundaries(f, num_chunks, b"<|endoftext|>")

        # The following is a serial implementation, but you can parallelize this
        # by sending each start/end pair to a set of processes.
        
        tasks = list((input_path, special_tokens, i) for i in zip(boundaries[:-1], boundaries[1:]))
        
        bytes_pair_count: dict[tuple[bytes, bytes], int] = {}
        
        bytes_map: dict[str, int] = {}
        
        
        bytes_pos:dict[tuple[bytes, bytes], set] = {}
        with ProcessPoolExecutor(8) as executor:
            for mp in tqdm(executor.map(process_chunk, tasks), "chunk进度"):
                for word, cnt in mp.items():
                    if word in bytes_map:
                        bytes_map[word] += cnt
                    else:
                        bytes_map[word] = cnt
        bytes_list: list[tuple[list[bytes], int]] = [([bytes([p]) for p in i.encode()], j) for i, j in bytes_map.items()]
                                  
        for idx, (word, cnt) in enumerate(bytes_list):
            n = len(word)
            for i in range(n - 1):
                if (word[i], word[i + 1]) in bytes_pos:
                    bytes_pos[(word[i], word[i + 1])].add(idx) 
                else:
                    bytes_pos[(word[i], word[i + 1])] = {idx}
                    
                if (word[i], word[i + 1]) in bytes_pair_count:
                    bytes_pair_count[(word[i], word[i + 1])] += cnt
                else:
                    bytes_pair_count[(word[i], word[i + 1])] = cnt
        voc: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
        now_cnt = 255
        merges = []   
        heap = [HeapItem(i, j) for i, j in bytes_pair_count.items()]
        heapq.heapify(heap)
        for _ in range(vocab_size - 257):      
            pair_update: tuple[bytes, bytes] = ()
            mx = -1
            while len(heap):
                top = heapq.heappop(heap)     
                if top.score == bytes_pair_count[(top.data)]:                               
                    pair_update = top.data
                    mx = top.score
                    break
            if mx <= 1:
                break            
            merges.append(pair_update)
            now_cnt += 1
            voc[now_cnt] = pair_update[0] + pair_update[1]
            
            s = list(bytes_pos[pair_update])
            change_bytes : set[tuple[bytes, bytes]] = set()
            for idx in s:
                word, cnt = bytes_list[idx]

                new_word = []
                
                tmp = 0
                while tmp < len(word):
                    if (tmp < len(word) - 1) and (word[tmp], word[tmp + 1])  == pair_update:
                        new_word.append(voc[now_cnt])
                        tmp += 2
                    else:
                        new_word.append(word[tmp])
                        tmp += 1
                bytes_list[idx] = (new_word, cnt)        
                n = len(word)
                
                for i in range(n - 1):
                    bytes_pair_count[(word[i], word[i + 1])] -= cnt
                    change_bytes.add((word[i], word[i + 1]))

                    bytes_pos[(word[i], word[i + 1])].discard(idx)
                n = len(new_word)
                for i in range(n - 1):
                    if (new_word[i], new_word[i + 1]) in bytes_pair_count:
                        bytes_pair_count[(new_word[i], new_word[i + 1])] += cnt
                        change_bytes.add((new_word[i], new_word[i + 1])) 
                    else:
                        bytes_pair_count[(new_word[i], new_word[i + 1])] = cnt
                        change_bytes.add((new_word[i], new_word[i + 1]))
                    if (new_word[i], new_word[i + 1]) in bytes_pos:

                        bytes_pos[(new_word[i], new_word[i + 1])].add(idx)
                    else:
                        bytes_pos[(new_word[i], new_word[i + 1])] = {idx}
                        
            for i in change_bytes:
                score = bytes_pair_count[i]
                if score > 0:
                    heapq.heappush(heap, HeapItem(i, bytes_pair_count[i]))
        voc[now_cnt + 1] = "<|endoftext|>".encode()
               
        return (voc, merges)                
                
        
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train a BPE tokenizer")
    parser.add_argument("--input_path",type=str, required=True, help="训练数据集路径，例如 data/TinyStoriesV2-GPT4-train.txt")
    parser.add_argument("--vocab_size", type=int, required=True, help="词表大小，例如 10000 或 32000")
    parser.add_argument("--special_tokens", nargs="+", default=["<|endoftext|>"], help="特殊 token 列表")
    parser.add_argument("--name", type=str, default=None, help="保存文件名前缀（默认使用数据集文件名）")
    parser.add_argument("--ckpt_path", type=str, default=None, help="模型权重保存路径（可选）")
    parser.add_argument("--log_path", type=str, default=None, help="训练日志保存路径（可选）")
    args = parser.parse_args()

    exp_name = args.name or Path(args.input_path).stem
    base_dir = Path(__file__).resolve().parent
    ckpt_path = Path(args.ckpt_path) if args.ckpt_path else base_dir / "bpe_ckpt" / f"{exp_name}_data.pkl"
    log_path = Path(args.log_path) if args.log_path else base_dir / "results" / f"bpetraining-{exp_name}-logs.json"
    
    
    process = psutil.Process(os.getpid())
    stop_event = threading.Event()
    peak_memory = [0]

    def monitor_memory():
        while not stop_event.is_set():
            total_memory = 0
            processes = [process] + process.children(recursive=True)

            for p in processes:
                try:
                    info = p.memory_full_info()
                    total_memory += getattr(info, "pss", info.rss)
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    continue

            peak_memory[0] = max(peak_memory[0], total_memory)
            stop_event.wait(0.2)

    monitor = threading.Thread(
        target=monitor_memory,
        daemon=True
    )

    monitor.start()

    start_time = time.perf_counter()


    voc, merges = train_bpe(
        args.input_path,
        args.vocab_size,
        special_tokens=args.special_tokens,
    )

    elapsed = time.perf_counter() - start_time
    stop_event.set()
    monitor.join()
    
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    with open(ckpt_path, "wb") as f:
        pickle.dump((voc, merges), f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"Saved checkpoint to: {ckpt_path}")    

    print("bpe training: ")
    print(f"Training time: {elapsed:.2f} seconds")
    print(f"Peak memory: {peak_memory[0] / 1024**3:.2f} GB")  
    
    # 词表中最长的词元是什么
    # print(词表中最长的词元是什么)    
    
    # 把结果保存到 D:\大模型\assignment1-basics-main\cs336_basics\results\bpe-logs.json

    # 1. 词表中最长的词元是什么
    longest_id, longest_token = max(voc.items(), key=lambda item: len(item[1]))
    longest_token_str = longest_token.decode("utf-8", errors="replace")
    print(
        f"Longest token: id={longest_id}, "
        f"len={len(longest_token)} bytes, "
        f"bytes={longest_token!r}, str={longest_token_str!r}"
    )

    log_path.parent.mkdir(parents=True, exist_ok=True)
    result = {
        "input_path": args.input_path,
        "vocab_size": len(voc),
        "num_merges": len(merges),
        "training_time_seconds": round(elapsed, 2),
        "peak_memory_gb": round(peak_memory[0] / 1024**3, 2),
        "ckpt_path": str(ckpt_path),
        "longest_token": {
            "id": longest_id,
            "byte_length": len(longest_token),
            "bytes_repr": repr(longest_token),
            "text": longest_token_str,
        },
    }
    with open(log_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)