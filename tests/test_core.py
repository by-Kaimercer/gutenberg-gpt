import json
import tempfile
import unittest
from pathlib import Path

import torch

from model import GPT, GPTConfig
from tokenizer import BytePairEncoding, CharTokenizer, load_tokenizer


class TokenizerTests(unittest.TestCase):
    def test_bpe_roundtrip_and_persistence(self):
        text = "It is a truth universally acknowledged. café\n" * 20
        tokenizer = BytePairEncoding(300)
        tokenizer.train(text)
        self.assertEqual(tokenizer.vocab_size, 300)
        self.assertEqual(tokenizer.decode(tokenizer.encode(text)), text)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bpe.json"
            tokenizer.save(path)
            loaded = load_tokenizer(path)
            self.assertEqual(loaded.encode(text), tokenizer.encode(text))

    def test_bpe_ranks_apply_in_training_order(self):
        tokenizer = BytePairEncoding(258)
        tokenizer.train("abcabcabc")
        self.assertEqual(tokenizer.decode(tokenizer.encode("abc")), "abc")
        self.assertLess(len(tokenizer.encode("abc")), 3)


class ModelTests(unittest.TestCase):
    def test_causal_forward_and_tying(self):
        torch.manual_seed(1)
        model = GPT(GPTConfig(block_size=16, vocab_size=64, n_layer=2, n_head=2, n_embd=32, dropout=0))
        model.eval()
        idx = torch.randint(0, 64, (2, 16))
        logits, loss = model(idx[:, :-1], idx[:, 1:])
        self.assertEqual(logits.shape, (2, 15, 64))
        self.assertTrue(torch.isfinite(loss))
        changed = idx.clone()
        changed[:, 8] = (changed[:, 8] + 1) % 64
        logits_changed, _ = model(changed)
        torch.testing.assert_close(logits[:, :8], logits_changed[:, :8])
        self.assertIs(model.transformer.wte.weight, model.lm_head.weight)

    def test_generate_validates_temperature(self):
        model = GPT(GPTConfig(block_size=8, vocab_size=32, n_layer=1, n_head=1, n_embd=16))
        with self.assertRaises(ValueError):
            model.generate(torch.zeros(1, 1, dtype=torch.long), 1, temperature=0)


if __name__ == "__main__":
    unittest.main()
