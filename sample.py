"""Generate text from a trained checkpoint."""
import argparse
from pathlib import Path

import torch

from model import GPT, GPTConfig
from tokenizer import load_tokenizer

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default=str(ROOT / "out/bpe/best.pt"))
    parser.add_argument("--prompt", default="It is a truth universally acknowledged")
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--num-tokens", type=int, default=200)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.num_tokens < 0:
        parser.error("num-tokens must be non-negative")
    device = torch.device(args.device)
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    tokenizer = load_tokenizer(ROOT / "tokenizers" / f"{checkpoint['args']['tokenizer']}.json")
    model = GPT(GPTConfig(**checkpoint["config"])).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    ids = tokenizer.encode(args.prompt)
    if not ids:
        raise ValueError("Prompt must not be empty")
    torch.manual_seed(args.seed)
    idx = torch.tensor(ids, dtype=torch.long, device=device)[None, :]
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        generated = model.generate(idx, args.num_tokens, args.temperature, args.top_k)
    print(tokenizer.decode(generated[0].tolist()))


if __name__ == "__main__":
    main()
