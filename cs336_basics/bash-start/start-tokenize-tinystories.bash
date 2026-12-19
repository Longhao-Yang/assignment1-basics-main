#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"
cd "$ROOT_DIR"

export PATH="$HOME/.local/bin:$PATH"

uv run python -m cs336_basics.tokenize_dataset \
  --input_path data/TinyStoriesV2-GPT4-valid.txt \
  --output_path data/tinystories_valid.bin \
  --ckpt_path cs336_basics/bpe_ckpt/tinystories_data.pkl \
  --special_tokens "<|endoftext|>"

uv run python -m cs336_basics.tokenize_dataset \
  --input_path data/TinyStoriesV2-GPT4-train.txt \
  --output_path data/tinystories_train.bin \
  --ckpt_path cs336_basics/bpe_ckpt/tinystories_data.pkl \
  --special_tokens "<|endoftext|>"
