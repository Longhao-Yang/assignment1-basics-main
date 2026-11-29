import regex as re
import pickle
import threading
from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor
from collections.abc import Iterable, Iterator

PAT = re.compile(r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+""")

class Tokenizer:
    def __init__(self, vocab: dict[int, bytes], merges: list[tuple[bytes, bytes]], special_tokens=None):
        self.vocab = vocab
        self.merges = merges
        self.special_tokens = special_tokens
        self.merges_to_id = dict([(j, i + 256) for i, j in enumerate(self.merges)])
        self.vocab_to_id:dict[bytes, int] = dict([(j, i) for i, j in vocab.items()])

    @classmethod
    def from_files(cls, vocab_filepath, merges_filepath, special_tokens=None):
        with open(vocab_filepath, "rb") as f:
            vocab = pickle.load(f) 
        with open(merges_filepath, "rb") as f:
            merges = pickle.load(f) 
        return cls(vocab, merges, special_tokens)       
        
    def encode(self, text: str) -> list[int]:   
        if  self.special_tokens == None:
            documents = [text]
        else:
            sorted_tokens = sorted(self.special_tokens, key=len, reverse=True)
            pattern = "(" + "|".join(re.escape(token) for token in sorted_tokens) + ")"
            documents = re.split(pattern, text)

        ret = []
        for i in documents:
            if self.special_tokens and i in self.special_tokens:
                ret.append(self.vocab_to_id[i.encode()])
                continue
            for word in PAT.finditer(i):
                wo = word.group()
                bytes_word: list[bytes] = [bytes([i]) for i in wo.encode()]
                while True:
                    mx = 100000000
                    idx = -1
                    for j in range(len(bytes_word) - 1):
                        if (bytes_word[j], bytes_word[j + 1]) in self.merges_to_id:
                            id = self.merges_to_id[(bytes_word[j], bytes_word[j + 1])]
                            if id < mx:
                                mx = id 
                                idx = j
                                
                    if idx == -1:
                        break
                    else:
                        bytes_word[idx: idx + 2] = [self.vocab[mx]]
                for j in range(len(bytes_word)):
                    ret.append(self.vocab_to_id[bytes_word[j]])
                    # if j != len(bytes_word) - 1:
                    #     ret.append(self.vocab_to_id[j])
                    
        return ret       
    def encode_iterable(self, iterable: Iterable[str]) -> Iterator[int]:
        for i in iterable:
            yield from self.encode(i)
    
    def decode(self, ids: list[int]) -> str:
        return b"".join([self.vocab[i] for i in ids]).decode(errors="replace")
        