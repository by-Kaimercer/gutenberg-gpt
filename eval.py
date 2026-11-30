"""Evaluate held-out books, compare tokenizers, plot logs, and save samples."""
import argparse
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from data import BookData
from model import GPT, GPTConfig

ROOT = Path(__file__).resolve().parent


def read_logs(path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", nargs="+", default=["bpe", "char"])
    parser.add_argument("--eval-batches", type=int, default=None, help="Deprecated: evaluation is exhaustive")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--samples-per-temperature", type=int, default=2)
    parser.add_argument("--sample-tokens", type=int, default=160)
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output = ROOT / "results"
    output.mkdir(exist_ok=True)
    report = {"evaluation": "whole-book holdout; exhaustive non-overlapping sequences; per-book target losses pooled by evaluated token count", "runs": {}}
    plt.figure(figsize=(9, 5.5))
    for run in args.runs:
        checkpoint_path = ROOT / "out" / run / "best.pt"
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
        model = GPT(GPTConfig(**checkpoint["config"])).to(device)
        model.load_state_dict(checkpoint["model"])
        tokenizer_name = checkpoint["args"]["tokenizer"]
        data = BookData(ROOT / "tokenizers" / f"{tokenizer_name}.json")
        val_loss, bpb, per_book = data.evaluate(model, args.batch_size,
                                                checkpoint["config"]["block_size"], device, args.eval_batches)
        summary = json.loads((ROOT / "out" / run / "summary.json").read_text(encoding="utf-8"))
        logs = read_logs(ROOT / "out" / run / "log.jsonl")
        evals = [row for row in logs if "val_loss" in row]
        evals_by_step = {row["step"]: row for row in evals}
        evals = list(evals_by_step.values())
        train_by_step = {}
        for row in logs:
            train_by_step.setdefault(row["step"], []).append(row["train_loss"])
        train_points = [(step, sum(values) / len(values)) for step, values in train_by_step.items() if step % 100 == 0]
        train_points = sorted(train_points)
        report["runs"][run] = {
            "checkpoint": str(checkpoint_path.relative_to(ROOT)), "checkpoint_step": checkpoint["step"],
            "tokenizer": tokenizer_name, "vocab_size": data.tokenizer.vocab_size,
            "parameters": model.get_num_params(False), "val_loss": val_loss,
            "val_perplexity": math.exp(val_loss), "val_bits_per_byte": bpb,
            "per_book": per_book, "train_tokens_seen": summary["train_tokens_seen"],
            "training_seconds": summary["training_seconds"],
        }
        plt.plot([r[0] for r in train_points], [r[1] for r in train_points], alpha=0.75, label=f"{run} train (100-step mean)")
        plt.plot([r["step"] for r in evals], [r["val_loss"] for r in evals], marker="o", linestyle="--", label=f"{run} val")
        print(json.dumps({run: report["runs"][run]}), flush=True)
        samples = []
        for temperature in (0.5, 0.8, 1.0):
            for sample_index in range(args.samples_per_temperature):
                for prompt in ("It is a truth universally acknowledged", "The night was dark"):
                    ids = data.tokenizer.encode(prompt)
                    idx = torch.tensor(ids, dtype=torch.long, device=device)[None, :]
                    torch.manual_seed(1000 + sample_index + int(temperature * 10))
                    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                        generated = model.generate(idx, args.sample_tokens, temperature, 40)
                    samples.append({"temperature": temperature, "seed": 1000 + sample_index + int(temperature * 10),
                                    "prompt": prompt, "text": data.tokenizer.decode(generated[0].tolist())})
        (output / f"samples_{run}.json").write_text(json.dumps(samples, indent=2), encoding="utf-8")
        (output / f"samples_{run}.md").write_text("\n\n".join(
            f"## Temperature {s['temperature']} (seed {s['seed']})\n\n```text\n{s['text']}\n```" for s in samples
        ), encoding="utf-8")
    plt.xlabel("Optimizer step")
    plt.ylabel("Cross-entropy loss (nats/token)")
    plt.title("Training and whole-book validation loss")
    plt.legend()
    plt.grid(alpha=0.2)
    plt.tight_layout()
    plt.savefig(output / "loss_curve.png", dpi=160)
    (output / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Wrote {output / 'metrics.json'} and loss_curve.png")


if __name__ == "__main__":
    main()
