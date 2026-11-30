# gutenberg-gpt

A decoder-only transformer written from scratch in PyTorch, trained on classic
public-domain novels, with a from-scratch byte-level BPE tokenizer and a
character-level baseline. Follows Andrej Karpathy's "Let's build GPT: from
scratch" video and his nanoGPT repo as the reference design.

This is a measured project, not a toy demo: 30 real novels, whole-book
validation, two full training runs, and honest numbers below.

## What was built and why

| File | Purpose |
|------|---------|
| `model.py` | GPT with a `GPTConfig` dataclass, multi-head causal self-attention (PyTorch `scaled_dot_product_attention`), MLP, pre-LayerNorm residual blocks, learned token+position embeddings, and tied input/output embeddings. Weight tying cuts parameters and is standard practice since GPT-2. |
| `tokenizer.py` | Byte-level BPE written from scratch in Karpathy's minbpe style: `train`, `encode`, `decode`, `save`, `load`. 256 base byte IDs plus learned merges. A `CharTokenizer` provides the baseline. Heap-based linked-list encoding keeps whole novels fast to tokenize. |
| `download_data.py` | Fetches the 30 books sequentially (2s delay) from an official Project Gutenberg mirror, validates each book's title/author against its header, strips the Gutenberg header/footer, and writes `data/manifest.json` (ID, title, author, URL, split, SHA-256). |
| `data.py` | Tokenizes whole books, splits by **whole book** (26 train / 4 val), samples training batches, and evaluates exhaustively over non-overlapping windows. |
| `train.py` | AdamW, cosine LR with warmup, gradient clipping, bf16 autocast, periodic validation on held-out books, best/last checkpoints in gitignored `out/`, JSONL logs. |
| `sample.py` | CLI generation with `--prompt`, `--temperature`, `--top-k`, `--num-tokens`. |
| `eval.py` | Computes val loss, perplexity and bits-per-byte on the held-out books, plots the train/val curve, and saves samples at temperatures 0.5 / 0.8 / 1.0. |

## Data and license

30 public-domain English novels (19th-century focus: Austen, Dickens, the
Brontës, Eliot, Hardy, plus Shelley, Wilde, Stoker, Conan Doyle), totalling
**28.04 MB** of clean text. Every book's ID, title, author and source URL is in
`data/manifest.json`.

These works are public domain in the **United States** because their copyrights
have expired (all were published well before 1931). The raw downloads carry the
Project Gutenberg trademark and license; the header/footer (including the
license) is stripped, leaving the underlying public-domain text, which is what
the models train on. If you are outside the US, check your local copyright laws
before downloading or redistributing these texts. See the
[Project Gutenberg license](https://www.gutenberg.org/policy/license.html).

Downloads come from an official Project Gutenberg mirror
(`mirror.cs.odu.edu`), at a polite sequential rate. Raw and cleaned text are
gitignored; the manifest is committed.

**Whole-book split.** Four novels are held out entirely and are never seen
during training or tokenizer fitting: *Persuasion* (Austen), *The Tenant of
Wildfell Hall* (Anne Brontë), *Silas Marner* (Eliot), and *Far from the
Madding Crowd* (Hardy). Validation therefore measures generalization to unseen
books, not memorization of random chunks.

## Results

Both models share the same architecture (6 layers, 6 heads, 384 embedding
dims, block size 128), the same optimizer settings, the same seed, and the same
budget of **20,000 steps × 4,096 tokens = 81.92M tokens**. The only differences
are the tokenizer and the resulting embedding-matrix size. Numbers below are
from `results/metrics.json`, computed exhaustively over all four held-out
books.

| Model | Vocab | Params | Val loss (nats/token) | Val perplexity | **Val bits/byte** | Train time |
|-------|------:|-------:|----------------------:|---------------:|------------------:|-----------:|
| **Byte-BPE** | 3,072 | 11.88M | 3.8448 | 46.75 | **1.5196** | 638 s |
| **Character** | 145 | 10.75M | 1.1680 | 3.2157 | **1.6482** | 674 s |

**BPE wins on bits-per-byte** (1.5196 vs 1.6482, ~7.8% lower), the metric that
is comparable across tokenizers. Raw per-token loss and perplexity are *not*
comparable between the two: a BPE token carries ~3.6 bytes while a char token
carries ~1, so the char model's lower per-token loss is expected and does not
mean it models the text better. Bits-per-byte normalizes for this.

Per-book validation loss (nats/token):

| Held-out book | BPE | Character |
|---------------|----:|----------:|
| Persuasion | 3.978 | 1.108 |
| The Tenant of Wildfell Hall | 3.719 | 1.131 |
| Silas Marner | 3.826 | 1.189 |
| Far from the Madding Crowd | 3.927 | 1.238 |

Total GPU training across both runs: ~22 minutes on an RTX 5050 Laptop (8 GB,
Blackwell sm_120, bf16 autocast). A 30-step smoke run (~23 s) was done first.

### Loss curve

![Training and validation loss](results/loss_curve.png)

### Samples

Generated from the best BPE checkpoint (`top_k=40`). More samples, including the
character model, are in `results/samples_bpe.md` and `results/samples_char.md`.

**Temperature 0.5** — prompt "It is a truth universally acknowledged":

> It is a truth universally acknowledged. For all I ever saw you think that I am
> in that case, to be a mere lover, a wild bat, and I don't know what you may say
> in your ways. But I don't know whether you were a mere marriage or a lot or a
> man's wife, or to whom you would never have borne so much to your own family."

**Temperature 0.8** — prompt "The night was dark":

> The night was dark; she was dressed, and the paper was empty. The little
> cabinet was closed out of sight like the door-steps before the clock; a young
> person was lying on the opposite side of the fender-thumbrella's, and the
> servants went down as he could see them.

**Temperature 1.0** — prompt "It is a truth universally acknowledged":

> It is a truth universally acknowledged: my father and mother were to have made
> me the world clearing off. It's too young to know that I am once deeply in
> life. If one ever saw his frame and his figure were not the only pungress, and
> that I am not to be my poor brother, and the fliestive and cruel for some time
> that I have seen for my father, or his wife yet, be so disfigured and prophesy.

## What the model can and can't do

**Can:**
- Produce fluent, grammatically plausible 19th-century-style English prose with
  period-appropriate vocabulary, dialogue formatting and character names drawn
  from the training corpus.
- Continue a prompt in the corpus style; lower temperature (0.5) gives more
  coherent text, higher temperature (1.0) gives more variety and more errors.
- Serve as a clear, readable reference implementation of a small GPT and a
  byte-level BPE tokenizer with a real train/eval loop.

**Can't:**
- Be factual, follow instructions, answer questions, or reason. It is a pure
  next-token language model with no instruction tuning, RLHF or retrieval.
- Stay coherent over long passages; the 128-token context window is small, and
  narratives drift, invent words, and lose plot threads within a paragraph.
- Avoid memorized-sounding names and period biases inherited from the corpus,
  and it will happily produce gibberish words, especially at high temperature.
- Generalize beyond its narrow domain (19th-century English fiction). It is not
  a general-purpose chat model and should not be treated as one.

## Reproduce

Requires Python 3.11 and a CUDA GPU (tested on RTX 5050 / sm_120, PyTorch
2.11+cu128). CPU works but is slow.

```bash
uv venv .venv --python 3.11
uv pip install -r requirements.txt
```

```bash
# 1. Download + clean the 30 novels, write data/manifest.json
python download_data.py --delay 2

# 2. Fit BPE (3072) and char tokenizers on training books only
python train_tokenizers.py --vocab-size 3072

# 3. Smoke test (~23s), then the two 20k-step runs
python train.py --tokenizer bpe --run-name smoke --max-steps 30 --warmup-steps 5 --eval-interval 15
python train.py --tokenizer bpe --run-name bpe  --max-steps 20000 --warmup-steps 200 --eval-interval 1000
python train.py --tokenizer char --run-name char --max-steps 20000 --warmup-steps 200 --eval-interval 1000

# 4. Evaluate both, plot the curve, save samples
python eval.py --runs bpe char

# 5. Generate
python sample.py --checkpoint out/bpe/best.pt --prompt "It is a truth universally acknowledged" --temperature 0.8 --top-k 40 --num-tokens 200

# Tests
python -m unittest discover -s tests -v
```

Checkpoints and logs are written to `out/` (gitignored); metrics, the loss curve
and samples are in `results/`. `best.pt` is ~143 MB, so it is not committed;
re-run training to regenerate it.

## Credit

Reference design and teaching: Andrej Karpathy, "Let's build GPT: from scratch,
in code" and the nanoGPT repository. Tokenizer follows his minbpe approach.
Texts: Project Gutenberg (public domain in the US).
