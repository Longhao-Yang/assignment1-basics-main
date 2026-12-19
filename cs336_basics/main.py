import argparse
import contextlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from cs336_basics.AdamW import AdamW
from cs336_basics.cosine_annealing_schedule import cosine_annealing_schedule
from cs336_basics.cross_entropy import cross_entropy
from cs336_basics.data_loader import get_batch
from cs336_basics.gradient_clipping import gradient_clipping
from cs336_basics.load_checkpoint import load_checkpoint
from cs336_basics.save_checkpoint import save_checkpoint
from cs336_basics.transformer import Transformer


def load_dataset(path: str, dtype: str) -> np.ndarray:
    p = Path(path)
    return np.load(p, mmap_mode="r") if p.suffix == ".npy" else np.memmap(p, dtype=getattr(np, dtype), mode="r")


@torch.no_grad()
def evaluate_sampled(model, val_data, batch_size, context_length, device, eval_iters, amp_ctx) -> tuple[float, float]:
    model.eval()
    losses = []
    for _ in range(eval_iters):
        x, y = get_batch(val_data, batch_size, context_length, device)
        with amp_ctx():
            logits = model(x)
            loss = cross_entropy(logits.float().reshape(-1, logits.size(-1)), y.reshape(-1))
        losses.append(loss.item())
    model.train()
    avg_loss = sum(losses) / len(losses)
    return avg_loss, math.exp(avg_loss) if avg_loss < 100 else float("inf")


@torch.no_grad()
def evaluate_full_sequential(model, val_data, batch_size, context_length, device, amp_ctx) -> tuple[float, float, int]:
    """Deterministically evaluate perplexity over the entire validation set using non-overlapping chunks."""
    model.eval()
    num_chunks = (len(val_data) - 1) // context_length
    offsets = np.arange(context_length, dtype=np.int64)
    total_loss_sum = 0.0
    total_tokens = 0

    for chunk_start in range(0, num_chunks, batch_size):
        chunk_end = min(chunk_start + batch_size, num_chunks)
        starts = np.arange(chunk_start, chunk_end, dtype=np.int64) * context_length
        idx = starts[:, None] + offsets[None, :]
        x = torch.as_tensor(val_data[idx], dtype=torch.long, device=device)
        y = torch.as_tensor(val_data[idx + 1], dtype=torch.long, device=device)

        with amp_ctx():
            logits = model(x)
            loss = cross_entropy(logits.float().reshape(-1, logits.size(-1)), y.reshape(-1))

        batch_tokens = (chunk_end - chunk_start) * context_length
        total_loss_sum += loss.item() * batch_tokens
        total_tokens += batch_tokens

    model.train()
    avg_loss = total_loss_sum / total_tokens
    return avg_loss, math.exp(avg_loss) if avg_loss < 100 else float("inf"), total_tokens


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a Transformer LM from scratch (CS336 Assignment 1).")
    # Data & I/O
    parser.add_argument("--train_data", type=str, required=True)
    parser.add_argument("--val_data", type=str, required=True)
    parser.add_argument("--data_dtype", type=str, default="uint16")
    parser.add_argument("--ckpt_dir", type=str, default="cs336_basics/lm_ckpt")
    parser.add_argument("--log_dir", type=str, default="cs336_basics/results")
    parser.add_argument("--run_name", type=str, default="tinystories_run")
    parser.add_argument("--resume_from", type=str, default=None)
    # Model architecture (PDF Section 7.2.1 defaults)
    parser.add_argument("--vocab_size", type=int, default=10000)
    parser.add_argument("--context_length", type=int, default=256)
    parser.add_argument("--d_model", type=int, default=512)
    parser.add_argument("--num_layers", type=int, default=4)
    parser.add_argument("--num_heads", type=int, default=16)
    parser.add_argument("--d_ff", type=int, default=1344)
    parser.add_argument("--rope_theta", type=float, default=10000.0)
    # Training & optimizer
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--total_steps", type=int, default=10000)
    parser.add_argument("--max_lr", type=float, default=1e-3)
    parser.add_argument("--min_lr", type=float, default=1e-4)
    parser.add_argument("--warmup_iters", type=int, default=500)
    parser.add_argument("--cosine_cycle_iters", type=int, default=None)
    parser.add_argument("--beta1", type=float, default=0.9)
    parser.add_argument("--beta2", type=float, default=0.95)
    parser.add_argument("--eps", type=float, default=1e-8)
    parser.add_argument("--weight_decay", type=float, default=0.1)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    # Hardware & precision
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--dtype", type=str, choices=["fp32", "bf16"], default="bf16")
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    # Logging, evaluation & checkpointing
    parser.add_argument("--log_interval", type=int, default=50)
    parser.add_argument("--eval_interval", type=int, default=500)
    parser.add_argument("--eval_iters", type=int, default=50)
    parser.add_argument("--ckpt_interval", type=int, default=2000)
    parser.add_argument("--skip_final_full_eval", action="store_true")
    # Weights & Biases
    parser.add_argument("--use_wandb", action="store_true")
    parser.add_argument("--wandb_project", type=str, default="cs336-assignment1")
    parser.add_argument("--wandb_mode", type=str, choices=["online", "offline", "disabled"], default="online")
    args = parser.parse_args()

    if args.cosine_cycle_iters is None:
        args.cosine_cycle_iters = args.total_steps

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    is_cuda = device.startswith("cuda")
    if is_cuda:
        torch.set_float32_matmul_precision("high")
    use_bf16 = args.dtype == "bf16" and is_cuda
    amp_ctx = (
        (lambda: torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16))
        if use_bf16
        else contextlib.nullcontext
    )

    train_data = load_dataset(args.train_data, args.data_dtype)
    val_data = load_dataset(args.val_data, args.data_dtype)

    ckpt_dir = Path(args.ckpt_dir) / args.run_name
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_dir = Path(args.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = log_dir / f"{args.run_name}_metrics.jsonl"
    config_path = log_dir / f"{args.run_name}_config.json"

    raw_model = Transformer(
        d_model=args.d_model,
        num_heads=args.num_heads,
        d_ff=args.d_ff,
        context_length=args.context_length,
        rope_theta=args.rope_theta,
        vocab_size=args.vocab_size,
        num_layers=args.num_layers,
    ).to(device)

    total_params = sum(p.numel() for p in raw_model.parameters())
    non_emb_params = total_params - raw_model.emb_layer.weight.numel()

    optimizer = AdamW(
        raw_model.parameters(),
        lr=args.max_lr,
        weight_decay=args.weight_decay,
        betas=(args.beta1, args.beta2),
        eps=args.eps,
    )

    start_step = 0
    if args.resume_from is not None:
        start_step = load_checkpoint(args.resume_from, raw_model, optimizer)
        print(f"Resumed checkpoint from {args.resume_from} at step {start_step}")

    model = torch.compile(raw_model) if args.compile else raw_model

    tokens_per_step = args.batch_size * args.context_length
    config_to_save = {
        **vars(args),
        "resolved_device": device,
        "use_bf16": use_bf16,
        "total_params": total_params,
        "non_emb_params": non_emb_params,
        "train_tokens_dataset": int(len(train_data)),
        "val_tokens_dataset": int(len(val_data)),
        "planned_total_tokens": tokens_per_step * args.total_steps,
    }
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(config_to_save, f, indent=2, ensure_ascii=False)

    print("=" * 72)
    print(f"Run name       : {args.run_name}")
    print(f"Device / dtype : {device} / {'bf16' if use_bf16 else 'fp32'} (compile={args.compile})")
    print(f"Parameters     : {total_params:,} total ({non_emb_params:,} non-embedding)")
    print(f"Dataset tokens : train={len(train_data):,}, val={len(val_data):,}")
    print(f"Planned tokens : {tokens_per_step * args.total_steps:,} (bs={args.batch_size}, steps={args.total_steps}, ctx={args.context_length})")
    print(f"Checkpoints    : {ckpt_dir}")
    print(f"Metrics log    : {metrics_path}")
    print("=" * 72)

    wandb_run = None
    if args.use_wandb:
        import wandb

        wandb_run = wandb.init(project=args.wandb_project, name=args.run_name, config=config_to_save, mode=args.wandb_mode)

    def write_jsonl(record: dict) -> None:
        with open(metrics_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    best_val_loss = float("inf")
    train_start_time = time.perf_counter()
    interval_start_time = train_start_time
    interval_steps = 0

    model.train()
    for step in range(start_step + 1, args.total_steps + 1):
        lr = cosine_annealing_schedule(step, args.max_lr, args.min_lr, args.warmup_iters, args.cosine_cycle_iters)
        for group in optimizer.param_groups:
            group["lr"] = lr

        x, y = get_batch(train_data, args.batch_size, args.context_length, device)
        optimizer.zero_grad(set_to_none=True)
        with amp_ctx():
            logits = model(x)
            loss = cross_entropy(logits.float().reshape(-1, logits.size(-1)), y.reshape(-1))

        loss.backward()
        if args.grad_clip > 0:
            gradient_clipping(raw_model.parameters(), args.grad_clip)
        optimizer.step()

        interval_steps += 1
        tokens_seen = step * tokens_per_step

        if step % args.log_interval == 0 or step == 1 or step == args.total_steps:
            if is_cuda:
                torch.cuda.synchronize()
            now = time.perf_counter()
            wall_clock_sec = now - train_start_time
            tok_per_sec = (interval_steps * tokens_per_step) / (now - interval_start_time)
            train_loss = loss.item()
            train_ppl = math.exp(train_loss) if train_loss < 100 else float("inf")

            print(
                f"[step {step:6d}/{args.total_steps}] time={wall_clock_sec:7.1f}s | "
                f"lr={lr:.6e} | train_loss={train_loss:.4f} (ppl={train_ppl:.2f}) | {tok_per_sec:,.0f} tok/s"
            )
            write_jsonl({
                "event": "train",
                "step": step,
                "wall_clock_sec": round(wall_clock_sec, 3),
                "tokens_seen": tokens_seen,
                "lr": lr,
                "train_loss": train_loss,
                "train_ppl": train_ppl,
                "tokens_per_sec": round(tok_per_sec, 2),
            })
            if wandb_run is not None:
                wandb_run.log(
                    {
                        "train/loss": train_loss,
                        "train/ppl": train_ppl,
                        "train/lr": lr,
                        "perf/tokens_per_sec": tok_per_sec,
                        "wall_clock_sec": wall_clock_sec,
                        "tokens_seen": tokens_seen,
                    },
                    step=step,
                )
            interval_start_time = time.perf_counter()
            interval_steps = 0

        if step % args.eval_interval == 0 or step == args.total_steps:
            if is_cuda:
                torch.cuda.synchronize()
            val_loss, val_ppl = evaluate_sampled(
                model, val_data, args.batch_size, args.context_length, device, args.eval_iters, amp_ctx
            )
            wall_clock_sec = time.perf_counter() - train_start_time
            print(f"  >>> [eval step {step:6d}] time={wall_clock_sec:7.1f}s | val_loss={val_loss:.4f} | val_ppl={val_ppl:.2f}")
            write_jsonl({
                "event": "eval",
                "step": step,
                "wall_clock_sec": round(wall_clock_sec, 3),
                "tokens_seen": tokens_seen,
                "val_loss": val_loss,
                "val_ppl": val_ppl,
            })
            if wandb_run is not None:
                wandb_run.log(
                    {"val/loss": val_loss, "val/ppl": val_ppl, "wall_clock_sec": wall_clock_sec, "tokens_seen": tokens_seen},
                    step=step,
                )
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                save_checkpoint(raw_model, optimizer, step, ckpt_dir / "best.pt")
            interval_start_time = time.perf_counter()
            interval_steps = 0

        if args.ckpt_interval > 0 and step % args.ckpt_interval == 0:
            ckpt_path = ckpt_dir / f"ckpt_step_{step}.pt"
            save_checkpoint(raw_model, optimizer, step, ckpt_path)
            print(f"  >>> Saved checkpoint: {ckpt_path}")

    final_ckpt_path = ckpt_dir / "final.pt"
    save_checkpoint(raw_model, optimizer, args.total_steps, final_ckpt_path)
    print(f"Saved final checkpoint: {final_ckpt_path}")

    if not args.skip_final_full_eval:
        if is_cuda:
            torch.cuda.synchronize()
        final_val_loss, final_val_ppl, eval_tokens = evaluate_full_sequential(
            model, val_data, args.batch_size, args.context_length, device, amp_ctx
        )
        wall_clock_sec = time.perf_counter() - train_start_time
        print("=" * 72)
        print(
            f"[FINAL FULL EVAL] val_loss={final_val_loss:.4f} | val_ppl={final_val_ppl:.2f} | "
            f"eval_tokens={eval_tokens:,} | total_time={wall_clock_sec:.1f}s"
        )
        print("=" * 72)
        write_jsonl({
            "event": "final_eval",
            "step": args.total_steps,
            "wall_clock_sec": round(wall_clock_sec, 3),
            "tokens_seen": args.total_steps * tokens_per_step,
            "final_val_loss": final_val_loss,
            "final_val_ppl": final_val_ppl,
            "eval_tokens": eval_tokens,
        })
        if wandb_run is not None:
            wandb_run.log(
                {"final/val_loss": final_val_loss, "final/val_ppl": final_val_ppl, "wall_clock_sec": wall_clock_sec},
                step=args.total_steps,
            )

    if wandb_run is not None:
        wandb_run.finish()


if __name__ == "__main__":
    main()
