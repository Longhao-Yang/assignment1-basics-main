#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"
cd "$ROOT_DIR"

export PATH="$HOME/.local/bin:$PATH"

uv run python -m cs336_basics.main \
  --train_data data/tinystories_train.bin \
  --val_data data/tinystories_valid.bin \
  --run_name tinystories_lr1e-3_bs128 \
  --vocab_size 10000 \
  --context_length 256 \
  --d_model 512 \
  --num_layers 4 \
  --num_heads 16 \
  --d_ff 1344 \
  --rope_theta 10000 \
  --batch_size 128 \
  --total_steps 10000 \
  --max_lr 1e-3 \
  --min_lr 1e-4 \
  --warmup_iters 500 \
  --beta1 0.9 \
  --beta2 0.95 \
  --eps 1e-8 \
  --weight_decay 0.1 \
  --grad_clip 1.0 \
  --device auto \
  --dtype bf16 \
  --compile \
  --log_interval 50 \
  --eval_interval 500 \
  --eval_iters 50 \
  --ckpt_interval 2000 \
  --use_wandb \
  --wandb_project cs336-assignment1 \
  --wandb_mode online \
  "$@"
