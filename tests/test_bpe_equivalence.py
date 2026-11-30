"""Differential checks for the heap-based implementation vs simple minbpe."""
import random
import unittest

from tokenizer import BytePairEncoding


class BPEEquivalenceTests(unittest.TestCase):
    def test_randomized_training_and_encoding(self):
        random.seed(1)
        for _ in range(30):
            text = "".join(random.choice("abcde xy") for _ in range(random.randint(10, 500)))
            size = random.randint(256, 280)
            fast = BytePairEncoding(size)
            fast.train(text)
            ids = list(text.encode())
            merges = {}
            for i in range(size - 256):
                counts = {}
                for pair in zip(ids, ids[1:]):
                    counts[pair] = counts.get(pair, 0) + 1
                if not counts:
                    break
                pair = min(counts, key=lambda p: (-counts[p], p))
                merges[pair] = 256 + i
                ids = BytePairEncoding._merge(ids, pair, 256 + i)
            self.assertEqual(fast.merges, merges)
            naive = list(text.encode())
            while len(naive) >= 2:
                pairs = [p for p in zip(naive, naive[1:]) if p in merges]
                if not pairs:
                    break
                pair = min(pairs, key=lambda p: merges[p])
                naive = BytePairEncoding._merge(naive, pair, merges[pair])
            self.assertEqual(fast.encode(text), naive)

    def test_empty_and_short_text(self):
        for text in ("", "a"):
            tokenizer = BytePairEncoding(300)
            tokenizer.train(text)
            self.assertEqual(tokenizer.encode(text), list(text.encode()))


if __name__ == "__main__":
    unittest.main()
