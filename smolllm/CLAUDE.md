# smolllm internals

## tokenizer.py — BPE tokenizer

### Core algorithm: Byte Pair Encoding

The tokenizer operates on raw bytes (base vocab = 256 byte values) and iteratively merges the most frequent adjacent pair into a new token. This is the same algorithm used by GPT-2/3/4, with the GPT-4 regex pre-tokenization pattern.

**Pre-tokenization.** Before BPE, text is split using a regex pattern (`GPT4_SPLIT_PATTERN`) that isolates contractions (`'s`, `'t`, `'ll`), letter sequences, digit groups (1-3 digits), punctuation, and whitespace. This prevents merges from crossing word boundaries and ensures consistent tokenization.

**Training (`Tokenizer.train`):**

1. Parse the corpus into word frequencies using `_parse_corpus` (single string) or `_parse_texts` (iterator of strings). Parsing uses `ProcessPoolExecutor` for parallelism on large corpora.
2. Convert each unique word (as bytes) into a `Word` object holding `tokens: list[int]` and `frequency: int`.
3. Build a `PairTracker` that maps every adjacent token pair to its total frequency across all words, and tracks which words contain each pair.
4. Build a max-heap of `(-frequency, pair)` for O(log n) best-pair selection.
5. Repeat `vocab_size - 256` times:
   - Pop the highest-frequency pair from the heap (lazy deletion skips stale entries).
   - Assign it a new token ID (`256 + merge_index`).
   - For every word containing this pair: remove old pairs from tracker, merge the pair in the word's token list (`Word.merge_pair`), add new pairs back to tracker, push affected pairs onto the heap.

**Encoding (`Tokenizer.encode`):**
- Pre-tokenize with regex, convert each match to bytes, then apply BPE merges.
- `_encode_word` repeatedly finds the pair with the lowest merge rank (earliest learned merge) and merges it, until no more merges apply. This is the "min-rank" strategy ensuring deterministic encoding regardless of application order.

**Decoding (`Tokenizer.decode`):**
- Look up each token ID in `vocab` (maps ID -> bytes), concatenate, decode as UTF-8 with `errors="replace"`.

### Key data structures

- `Word`: mutable token list + frequency. `merge_pair()` returns newly created pairs for incremental tracker updates.
- `PairTracker`: `pair_freq` (pair -> count), `pair_to_words` (pair -> set of word indices), lazy-deletion max-heap. Avoids rebuilding the heap after each merge.

---

## model.py — GPT decoder-only transformer

A LLaMA-style decoder-only transformer with RoPE. Default: 6 layers, 6 heads, 384 embedding dim.

### Architecture

```
Input tokens (B, T)
  -> wte (token embedding)
  -> Dropout
  -> N x Block:
       -> LayerNorm -> CausalSelfAttention (with RoPE on Q/K) -> residual add
       -> LayerNorm -> MLP (Linear 4x expand -> GELU -> Linear project back) -> residual add
  -> LayerNorm
  -> lm_head (linear projection to vocab_size)
```

**Weight tying:** `lm_head.weight` is shared with `wte.weight` (reduces params).

**Rotary Position Embeddings (RoPE):**
- `precompute_rope_freqs()`: precomputes cos/sin tables of shape `(seq_len, head_dim//2)` using `theta=10000.0`.
- `apply_rotary_emb()`: splits Q/K into even/odd pairs and applies rotation via real cos/sin arithmetic.
- Stored as buffers `rope_cos`/`rope_sin` on the model (zero learnable parameters). Sliced to `[:T]` at each forward pass.

**CausalSelfAttention:**
- Single `c_attn` linear projects to Q, K, V concatenated (3 * n_embd).
- Splits into `n_head` heads, applies RoPE to Q and K, then uses `F.scaled_dot_product_attention(is_causal=True)` (enables flash attention).
- Output projection `c_proj` with residual dropout.

**Initialization:**
- All linear/embedding weights: N(0, 0.02).
- Residual projection (`c_proj`) weights scaled by `1/sqrt(2*n_layer)` to keep variance stable through deep residual streams.

**Generation (`GPT.generate`):**
- Autoregressive: at each step, crop to `block_size`, forward for logits at last position, apply temperature + optional top-k filtering, sample from softmax.

---

## dataloader.py — Efficient data pipeline

### split_shards

Splits available parquet files into train (all but last) and eval (last shard). If only 1 shard, uses it for both with a warning.

### TokenBuffer

The core data engine. Reads parquet files in batches of 1000 rows, batch-tokenizes via `tokenizer.encode_batch()`, and flattens all tokens into a single contiguous 1-D `torch.Tensor`.

- `get_contiguous(n)`: returns a slice of exactly `n` tokens. If the buffer is too small, refills from the next parquet batch (leftover tokens carried over). Returns `None` only when all files are exhausted.
- Shuffle mode: randomizes shard order and document order within each parquet batch.

### DataLoader

Wraps `TokenBuffer` to produce `(x, y)` batches with zero-copy batch formation:

```python
chunk = buffer.get_contiguous(B * T + 1)  # one contiguous slice
x = chunk[:-1].reshape(B, T)              # no torch.stack, no per-sample alloc
y = chunk[1:].reshape(B, T)               # shifted by 1 token
```

- `infinite=True` (training): auto-resets at epoch boundary.
- `infinite=False` (eval): single pass, raises `StopIteration` when exhausted.
- Implements `__iter__`/`__next__` for `for x, y in loader` usage.

### PrefetchDataLoader

Wraps `DataLoader` with a single daemon thread + `queue.Queue(maxsize=2)`. The thread calls `get_batch()` in a loop and fills the queue, overlapping I/O with GPU compute. Threading (not multiprocessing) works because parquet I/O releases the GIL.

- `stop()`: signals the thread and joins it.
- `reset()`: stops, resets the underlying loader, and restarts the thread.

---

## train.py — Training loop

### TrainConfig

Dataclass with all hyperparameters. Key derived properties:
- `tokens_per_batch = batch_size * block_size` (tokens in one micro-batch)
- `gradient_accumulation_steps = total_batch_size // tokens_per_batch`
- `eval_iters = eval_tokens // tokens_per_batch`

### Learning rate schedule (`get_lr`)

Linear warmup for `warmup_iters`, then cosine decay from `learning_rate` to `min_lr` over `lr_decay_iters` (defaults to `max_iters`).

### Training loop (`train`)

1. **Setup:** load tokenizer, split shards, create train/eval data loaders, build model, compile with `torch.compile`, configure AdamW optimizer (weight decay on 2D+ params only).
2. **Main loop** (each iteration):
   - Set LR from schedule.
   - Gradient accumulation: for `grad_accum_steps` micro-steps, fetch batch from `train_loader`, forward, scale loss by `1/grad_accum_steps`, backward, accumulate loss.
   - Clip gradients (max norm 1.0).
   - Optimizer step.
   - Periodic logging: loss, grad norm, LR, throughput (tok/s), latency breakdown (data/fwd/bwd/clip/opt), GPU utilization.
   - Periodic eval: `estimate_loss` on eval loader, save best checkpoint.
   - Periodic sample generation.
3. **Cleanup:** stop prefetch thread, save final checkpoint, print summary.

### estimate_loss

Resets the eval loader, iterates up to `eval_iters` batches, averages cross-entropy loss. The eval loader reads from a held-out shard (or the same shard if only 1 available).

### Latency tracking

`LatencyTracker` uses `RunningAverage` (windowed deque) for each phase. `Timer` context manager optionally calls `torch.cuda.synchronize()` for accurate GPU timing.

---

## dataset.py — Data download

Downloads parquet shards from `karpathy/fineweb-edu-100b-shuffle` on Hugging Face using `hf_hub_download`. Parallelized with `ThreadPoolExecutor`.

---

## train_tokenizer.py — Tokenizer training script

CLI wrapper around `Tokenizer.train()`. Streams texts from parquet shards via a generator (`iter_texts`), trains BPE to target vocab size, saves to JSON.

---

## eval_tokenizer.py — Tokenizer evaluation

Measures roundtrip accuracy (encode -> decode == original) and compression ratio (bytes/token) on either built-in test cases or a parquet dataset. Can compare against GPT-2/4/4o tokenizers via `tiktoken`.

---

## profiler.py — PyTorch profiler integration

`ProfilerManager` wraps `torch.profiler.profile` with a wait/warmup/active schedule. Exports TensorBoard-compatible traces and optionally flame graph stacks. Used by passing `--profile` to the training script; stops training early after the profiling cycle completes.
