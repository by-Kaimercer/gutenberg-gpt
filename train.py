"""Train a GPT on complete-book splits and log measured progress."""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from data import BookData
from model import GPT, GPTConfig

ROOT = Path(__file__).resolve().parent


def learning_rate(step, args):
    if step < args.warmup_steps:
        return args.lr * (step + 1) / args.warmup_steps
    progress = (step - args.warmup_steps) / max(1, args.max_steps - args.warmup_steps)
    return args.min_lr + 0.5 * (args.lr - args.min_lr) * (1 + math.cos(math.pi * progress))


def save_checkpoint(path, model, optimizer, args, step, val_loss=None):
    torch.save({
        "model": model.state_dict(), "config": vars(model.config),
        "optimizer": optimizer.state_dict(), "args": vars(args),
        "step": step, "val_loss": val_loss,
    }, path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokenizer", choices=["bpe", "char"], default="bpe")
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--max-steps", type=int, default=20000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--block-size", type=int, default=128)
    parser.add_argument("--n-layer", type=int, default=6)
    parser.add_argument("--n-head", type=int, default=6)
    parser.add_argument("--n-embd", type=int, default=384)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--min-lr", type=float, default=3e-5)
    parser.add_argument("--warmup-steps", type=int, default=100)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--eval-interval", type=int, default=250)
    parser.add_argument("--eval-batches", type=int, default=None, help="Deprecated: evaluation is exhaustive")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--resume", default=None)
    args = parser.parse_args()
    if args.max_steps < 1 or args.batch_size < 1:
        parser.error("max-steps and batch-size must be positive")
    run_name = args.run_name or args.tokenizer
    out_dir = Path(args.out_dir) if args.out_dir else ROOT / "out" / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(vars(args), indent=2), encoding="utf-8")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    torch.set_float32_matmul_precision("high")
    data = BookData(ROOT / "tokenizers" / f"{args.tokenizer}.json")
    config = GPTConfig(block_size=args.block_size, vocab_size=data.tokenizer.vocab_size,
                       n_layer=args.n_layer, n_head=args.n_head, n_embd=args.n_embd,
                       dropout=args.dropout)
    model = GPT(config).to(device)
    decay = [p for n, p in model.named_parameters() if p.ndim >= 2]
    other = [p for n, p in model.named_parameters() if p.ndim < 2]
    optimizer = torch.optim.AdamW([
        {"params": decay, "weight_decay": args.weight_decay},
        {"params": other, "weight_decay": 0.0},
    ], lr=args.lr, betas=(0.9, 0.95), eps=1e-8, fused=device.type == "cuda")
    start_step = 0
    best_val = float("inf")
    previous_seconds = 0.0
    log_path = out_dir / "log.jsonl"
    if args.resume:
        checkpoint = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        start_step = checkpoint["step"]
        best_val = checkpoint.get("val_loss") or float("inf")
        if log_path.exists():
            with log_path.open(encoding="utf-8") as f:
                previous = [json.loads(line) for line in f if line.strip()]
            previous_seconds = previous[-1]["elapsed_seconds"] if previous else 0.0
    print(json.dumps({"run": run_name, "parameters": model.get_num_params(False),
                      "vocab_size": config.vocab_size, "device": str(device),
                      "train_tokens": sum(len(b["tokens"]) for b in data.books.values() if b["split"] == "train")}), flush=True)
    start = time.perf_counter()
    last_eval_time = start
    for step in range(start_step, args.max_steps):
        lr = learning_rate(step, args)
        for group in optimizer.param_groups:
            group["lr"] = lr
        x, y = data.get_batch("train", args.batch_size, args.block_size, device)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits, loss = model(x, y)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        if step == start_step or (step + 1) % 10 == 0:
            print(f"step {step + 1}/{args.max_steps} loss {loss.item():.4f} lr {lr:.2e} elapsed {time.perf_counter() - start:.1f}s", flush=True)
        record = {"step": step + 1, "train_loss": loss.item(), "lr": lr,
                  "grad_norm": float(grad_norm), "elapsed_seconds": previous_seconds + time.perf_counter() - start}
        if step == 0 or (step + 1) % args.eval_interval == 0 or step + 1 == args.max_steps:
            val_loss, bpb, per_book = data.evaluate(model, args.batch_size, args.block_size, device, args.eval_batches)
            record.update(val_loss=val_loss, val_bpb=bpb, val_perplexity=math.exp(val_loss), per_book=per_book)
            record["eval_seconds"] = time.perf_counter() - last_eval_time
            last_eval_time = time.perf_counter()
            print(f"validation step {step + 1}: loss {val_loss:.4f} ppl {math.exp(val_loss):.2f} bpb {bpb:.4f}", flush=True)
            if val_loss < best_val:
                best_val = val_loss
                save_checkpoint(out_dir / "best.pt", model, optimizer, args, step + 1, val_loss)
        with log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
    save_checkpoint(out_dir / "last.pt", model, optimizer, args, args.max_steps, best_val)
    summary = {"run": run_name, "tokenizer": args.tokenizer, "parameters": model.get_num_params(False),
               "steps": args.max_steps, "best_val_loss": best_val,
               "tokens_per_step": args.batch_size * args.block_size,
               "train_tokens_seen": args.max_steps * args.batch_size * args.block_size,
               "training_seconds": previous_seconds + time.perf_counter() - start,
               "resumed_from_step": start_step}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
