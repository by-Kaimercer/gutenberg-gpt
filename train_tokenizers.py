"""Fit both tokenizers on training books only, then serialize them."""
import argparse
import json
import time
from pathlib import Path

from tokenizer import BytePairEncoding, CharTokenizer

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--vocab-size", type=int, default=3072)
    parser.add_argument("--max-train-bytes", type=int, default=4_000_000,
                        help="Deterministic training-only prefix used for BPE fitting")
    args = parser.parse_args()
    manifest = json.loads((ROOT / "data/manifest.json").read_text(encoding="utf-8"))
    text = "\n".join(
        (ROOT / "data/clean" / f"pg{row['id']}.txt").read_text(encoding="utf-8")
        for row in manifest if row["split"] == "train"
    )
    fit_text = text.encode("utf-8")[:args.max_train_bytes].decode("utf-8", errors="ignore")
    out = ROOT / "tokenizers"
    out.mkdir(exist_ok=True)
    start = time.perf_counter()
    bpe = BytePairEncoding(args.vocab_size)
    bpe.train(fit_text, verbose=True)
    bpe.save(out / "bpe.json")
    char = CharTokenizer()
    char.train(text)
    char.save(out / "char.json")
    stats = {}
    fit_seconds = time.perf_counter() - start
    for name, tokenizer in [("bpe", bpe), ("char", char)]:
        train_tokens = val_tokens = None
        for row in manifest:
            count = len(tokenizer.encode((ROOT / "data/clean" / f"pg{row['id']}.txt").read_text(encoding="utf-8")))
            if row["split"] == "train":
                train_tokens = (train_tokens or 0) + count
            else:
                val_tokens = (val_tokens or 0) + count
        stats[name] = {"tokenizer": name, "vocab_size": tokenizer.vocab_size,
                          "train_tokens": train_tokens, "val_tokens": val_tokens,
                          "train_bytes_per_token": len(text.encode("utf-8")) / train_tokens,
                          "fit_seconds": fit_seconds, "fit_bytes": len(fit_text.encode("utf-8"))}
        print(json.dumps(stats[name]), flush=True)
    (out / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
