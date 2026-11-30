"""Byte-level BPE tokenizer and a simple char tokenizer, minbpe-style, stdlib only.

BPE operates on raw UTF-8 bytes. The base vocabulary is the 256 byte values;
training learns merges over adjacent byte-id pairs greedily by frequency,
with ties broken deterministically (lowest pair wins). Because merges work
on byte pairs regardless of what characters they span, learned tokens can
cross whitespace and even UTF-8 codepoint boundaries.
"""

import json
import heapq
from collections import Counter, defaultdict


class BytePairEncoding:
    def __init__(self, vocab_size=3072):
        if vocab_size < 256:
            raise ValueError(f"vocab_size must be >= 256, got {vocab_size}")
        self.vocab_size = vocab_size
        self.merges = {}  # (int, int) -> int, in learned order

    def train(self, text, verbose=False):
        ids = list(text.encode("utf-8"))
        num_merges = self.vocab_size - 256
        self.merges = {}
        # Linked positions let us update counts only around each merge instead
        # of rescanning the full corpus for every new token.
        if not ids:
            return
        previous = list(range(-1, len(ids) - 1))
        following = list(range(1, len(ids) + 1))
        following[-1] = -1
        counts = Counter(zip(ids, ids[1:]))
        positions = defaultdict(set)
        for index, pair in enumerate(zip(ids, ids[1:])):
            positions[pair].add(index)
        heap = [(-count, pair) for pair, count in counts.items()]
        heapq.heapify(heap)
        for i in range(num_merges):
            while heap:
                negative_count, best_pair = heapq.heappop(heap)
                if counts.get(best_pair) == -negative_count and -negative_count > 0:
                    break
            else:
                break
            merge_id = 256 + i
            for left_index in sorted(positions[best_pair]):
                right_index = following[left_index]
                if right_index < 0 or (ids[left_index], ids[right_index]) != best_pair:
                    continue
                before = previous[left_index]
                after = following[right_index]
                if before >= 0:
                    pair = (ids[before], ids[left_index])
                    counts[pair] -= 1
                    heapq.heappush(heap, (-counts[pair], pair))
                if after >= 0:
                    pair = (ids[right_index], ids[after])
                    counts[pair] -= 1
                    heapq.heappush(heap, (-counts[pair], pair))
                counts[best_pair] -= 1
                ids[left_index] = merge_id
                following[left_index] = after
                following[right_index] = -1
                if after >= 0:
                    previous[after] = left_index
                if before >= 0:
                    pair = (ids[before], merge_id)
                    counts[pair] += 1
                    positions[pair].add(before)
                    heapq.heappush(heap, (-counts[pair], pair))
                if after >= 0:
                    pair = (merge_id, ids[after])
                    counts[pair] += 1
                    positions[pair].add(left_index)
                    heapq.heappush(heap, (-counts[pair], pair))
            self.merges[best_pair] = merge_id
            if verbose:
                print(f"merge {i + 1}/{num_merges}: {best_pair} -> {merge_id} "
                      f"(count {-negative_count})")

    @staticmethod
    def _merge(ids, pair, new_id):
        out = []
        i = 0
        n = len(ids)
        while i < n:
            if i < n - 1 and ids[i] == pair[0] and ids[i + 1] == pair[1]:
                out.append(new_id)
                i += 2
            else:
                out.append(ids[i])
                i += 1
        return out

    def encode(self, text):
        ids = list(text.encode("utf-8"))
        if not self.merges:
            return ids
        # Linked positions make this O(n + merged pairs), rather than
        # rebuilding pair lists after every merge on a whole novel.
        previous = list(range(-1, len(ids) - 1))
        following = list(range(1, len(ids) + 1))
        if ids:
            following[-1] = -1
        heap = [(self.merges[pair], index) for index, pair in enumerate(zip(ids, ids[1:])) if pair in self.merges]
        heapq.heapify(heap)
        while heap:
            rank, left = heapq.heappop(heap)
            right = following[left]
            if right < 0 or (ids[left], ids[right]) not in self.merges:
                continue
            if self.merges[(ids[left], ids[right])] != rank:
                continue
            before = previous[left]
            after = following[right]
            ids[left] = rank
            following[left] = after
            following[right] = -1
            if after >= 0:
                previous[after] = left
                pair = (ids[left], ids[after])
                if pair in self.merges:
                    heapq.heappush(heap, (self.merges[pair], left))
            if before >= 0:
                pair = (ids[before], ids[left])
                if pair in self.merges:
                    heapq.heappush(heap, (self.merges[pair], before))
        alive = set()
        cursor = 0
        while cursor >= 0:
            alive.add(cursor)
            cursor = following[cursor]
        ids = [ids[index] for index in sorted(alive)]
        return ids

    def decode(self, ids):
        id_to_pair = {v: k for k, v in self.merges.items()}
        max_id = 255 + len(self.merges)

        def expand(token_id):
            if token_id < 256:
                return bytes([token_id])
            if token_id not in id_to_pair:
                raise ValueError(f"Invalid token id {token_id} (max known id {max_id})")
            left, right = id_to_pair[token_id]
            return expand(left) + expand(right)

        out = bytearray()
        for tid in ids:
            if not isinstance(tid, int) or tid < 0 or tid > max_id:
                raise ValueError(f"Invalid token id {tid} (valid range 0..{max_id})")
            out.extend(expand(tid))
        return bytes(out).decode("utf-8")

    def save(self, path):
        data = {
            "version": 1,
            "type": "bpe",
            "vocab_size": self.vocab_size,
            "merges": [[list(pair), idx] for pair, idx in self.merges.items()],
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f)

    @classmethod
    def load(cls, path):
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if data.get("type") != "bpe":
            raise ValueError(f"Expected type 'bpe', got {data.get('type')!r}")
        tok = cls(vocab_size=data["vocab_size"])
        tok.merges = {tuple(pair): idx for pair, idx in data["merges"]}
        return tok


class CharTokenizer:
    def __init__(self):
        self.char_to_id = {}
        self.id_to_char = {}

    def train(self, text):
        chars = sorted(set(text))
        self.char_to_id = {ch: i for i, ch in enumerate(chars)}
        self.id_to_char = {i: ch for ch, i in self.char_to_id.items()}
        self.unk_id = len(chars)

    @property
    def vocab_size(self):
        # +1 for the reserved UNK slot covering characters unseen at training time
        # (e.g. held-out books may contain rare symbols absent from the train split).
        return len(self.char_to_id) + 1

    def encode(self, text):
        return [self.char_to_id.get(ch, self.unk_id) for ch in text]

    def decode(self, ids):
        out = []
        for tid in ids:
            if tid == self.unk_id:
                out.append("�")
            elif tid not in self.id_to_char:
                raise ValueError(f"Invalid token id {tid} (vocab size {self.vocab_size})")
            else:
                out.append(self.id_to_char[tid])
        return "".join(out)

    def save(self, path):
        chars = [self.id_to_char[i] for i in range(len(self.id_to_char))]
        data = {
            "version": 1,
            "type": "char",
            "vocab_size": len(chars) + 1,
            "chars": chars,
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f)

    @classmethod
    def load(cls, path):
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if data.get("type") != "char":
            raise ValueError(f"Expected type 'char', got {data.get('type')!r}")
        tok = cls()
        tok.char_to_id = {ch: i for i, ch in enumerate(data["chars"])}
        tok.id_to_char = {i: ch for ch, i in tok.char_to_id.items()}
        tok.unk_id = len(data["chars"])
        return tok


def load_tokenizer(path):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    kind = data.get("type")
    if kind == "bpe":
        return BytePairEncoding.load(path)
    if kind == "char":
        return CharTokenizer.load(path)
    raise ValueError(f"Unknown tokenizer type {kind!r} in {path}")
