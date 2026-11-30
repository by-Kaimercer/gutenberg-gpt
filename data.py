"""Tokenize complete books and provide random training batches."""
import json
import hashlib
from pathlib import Path

import numpy as np
import torch

from tokenizer import load_tokenizer

ROOT = Path(__file__).resolve().parent


class BookData:
    def __init__(self, tokenizer_path, data_dir=ROOT / "data"):
        self.tokenizer = load_tokenizer(tokenizer_path)
        self.manifest = json.loads((Path(data_dir) / "manifest.json").read_text(encoding="utf-8"))
        fingerprint = hashlib.sha256(Path(tokenizer_path).read_bytes() + (Path(data_dir) / "manifest.json").read_bytes()).hexdigest()[:16]
        cache_path = Path(data_dir) / "cache" / f"{Path(tokenizer_path).stem}_{fingerprint}.npz"
        if cache_path.exists():
            cached = np.load(cache_path)
            self.books = {}
            for entry in self.manifest:
                text = (Path(data_dir) / "clean" / f"pg{entry['id']}.txt").read_text(encoding="utf-8")
                self.books[entry["id"]] = {"tokens": cached[str(entry["id"])], "n_bytes": len(text.encode("utf-8")), "split": entry["split"], "title": entry["title"]}
            return
        self.books = {}
        for entry in self.manifest:
            text = (Path(data_dir) / "clean" / f"pg{entry['id']}.txt").read_text(encoding="utf-8")
            ids = self.tokenizer.encode(text)
            print(f"Tokenized {entry['title']}: {len(ids):,} tokens", flush=True)
            self.books[entry["id"]] = {
                "tokens": np.asarray(ids, dtype=np.uint16),
                "n_bytes": len(text.encode("utf-8")),
                "split": entry["split"],
                "title": entry["title"],
            }
        cache_path.parent.mkdir(exist_ok=True)
        np.savez(cache_path, **{str(book_id): book["tokens"] for book_id, book in self.books.items()})

    def get_batch(self, split, batch_size, block_size, device, generator=None):
        candidates = [book for book in self.books.values() if book["split"] == split]
        if not candidates:
            raise ValueError(f"No {split} books")
        weights = np.asarray([len(book["tokens"]) for book in candidates], dtype=np.float64)
        weights /= weights.sum()
        indices = generator.choice(len(candidates), size=batch_size, p=weights) if generator is not None else np.random.choice(len(candidates), size=batch_size, p=weights)
        xs, ys = [], []
        for index in indices:
            tokens = candidates[index]["tokens"]
            start = np.random.randint(0, len(tokens) - block_size)
            chunk = tokens[start:start + block_size + 1].astype(np.int64)
            xs.append(chunk[:-1])
            ys.append(chunk[1:])
        x = torch.from_numpy(np.stack(xs)).to(device)
        y = torch.from_numpy(np.stack(ys)).to(device)
        return x, y

    @torch.no_grad()
    def evaluate(self, model, batch_size, block_size, device, batches_per_book=None):
        """Non-overlapping next-token windows; aggregate exact target counts and bytes."""
        model.eval()
        results = []
        for book_id, book in self.books.items():
            if book["split"] != "val":
                continue
            tokens = book["tokens"]
            # Each sequence is an independent next-token task. Drop the tiny
            # remainder rather than padding targets or leaking across books.
            n_sequences = (len(tokens) - 1) // block_size
            starts = np.arange(n_sequences) * block_size
            loss_sum = 0.0
            target_count = 0
            for offset in range(0, n_sequences, batch_size):
                selected = starts[offset:offset + batch_size]
                chunks = np.stack([tokens[s:s + block_size + 1] for s in selected]).astype(np.int64)
                batch = torch.from_numpy(chunks).to(device)
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    _, loss = model(batch[:, :-1], batch[:, 1:])
                loss_sum += loss.item() * len(selected) * block_size
                target_count += len(selected) * block_size
            mean_loss = loss_sum / target_count
            results.append({"id": book_id, "title": book["title"], "loss": mean_loss,
                            "evaluated_tokens": target_count, "book_bytes": book["n_bytes"]})
        model.train()
        total_tokens = sum(row["evaluated_tokens"] for row in results)
        val_loss = sum(row["loss"] * row["evaluated_tokens"] for row in results) / total_tokens
        tokenized_val_tokens = sum(row["evaluated_tokens"] for row in results)
        total_bytes = sum(row["book_bytes"] for row in results)
        for row in results:
            row["perplexity"] = float(np.exp(row["loss"]))
            row["bits_per_byte"] = row["loss"] * row["evaluated_tokens"] / (np.log(2) * row["book_bytes"])
        bpb = val_loss * tokenized_val_tokens / (np.log(2) * total_bytes)
        return val_loss, float(bpb), results
