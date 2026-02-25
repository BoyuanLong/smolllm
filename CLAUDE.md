# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

smolllm is a from-scratch small language model pretraining project. It implements the full LLM pipeline: data downloading, BPE tokenizer training, model pretraining on fineweb-edu, and supervised fine-tuning (mid-training) on a multi-task mixture. The codebase is designed as a single-GPU educational project following modern LLM best practices.

## Build & Development Commands

```bash
# Install dependencies (creates .venv automatically via uv)
uv sync

# Run tests
uv run pytest tests/ -v

# Download dataset shards (default: 1 shard)
uv run python -m smolllm.dataset --num_shards 10

# Train tokenizer (default: vocab_size=8192, uses all shards)
uv run python -m smolllm.train_tokenizer --vocab_size 8192 --num_shards 1

# Evaluate tokenizer (roundtrip accuracy and compression)
uv run python -m smolllm.eval_tokenizer checkpoints/tokenizer.json --dataset data/shard_00000.parquet

# Train model (pretraining) - uses default config
uv run python -m smolllm.train --num_shards 1

# Full pipeline (download data, train tokenizer, pretrain model)
./train.sh

# Mid-training (Supervised Fine-tuning)
uv run python -m smolllm.prepare_sft_data --output_dir data/sft
uv run python -m smolllm.mid_train --checkpoint_path checkpoints/best_model.pt
# Or use the convenience script:
./mid_train.sh

# Benchmark training performance
uv run python -m smolllm.benchmark --output baseline.json
uv run python -m smolllm.benchmark --compare baseline.json optimized.json

# Train with optimization flags
uv run python -m smolllm.train --cudnn-benchmark --tf32-matmul --use-fused-adamw
```

## Repository Structure

```
smolllm/
  model.py              # GPT model (LLaMA-style transformer)
  train.py              # Pretraining loop (TrainConfig, StabilityMonitor, etc.)
  mid_train.py          # Supervised fine-tuning loop (MidTrainConfig)
  tokenizer.py          # BPE tokenizer (Tokenizer) + tiktoken wrapper (TiktokenTokenizer)
  train_tokenizer.py    # CLI to train tokenizer on parquet shards
  eval_tokenizer.py     # CLI to evaluate tokenizer quality
  dataloader.py         # TokenBuffer, DataLoader, PrefetchDataLoader for pretraining
  sft_dataset.py        # SFT dataset classes and SFTDataLoader
  dataset.py            # CLI to download fineweb-edu parquet shards
  prepare_sft_data.py   # CLI to download SFT data (identity_conversations.jsonl)
  benchmark.py          # Training performance benchmarking tool
  core_eval.py          # CORE benchmark evaluation (in-context learning accuracy)
  bpb_eval.py           # Bits-per-byte evaluation
  profiler.py           # PyTorch profiler integration
  triton_kernels.py     # Fused Triton kernels (RoPE forward/backward)
tests/
  conftest.py           # Shared fixtures (sample corpora)
  test_tokenizer.py     # BPE tokenizer tests
  test_tiktoken_tokenizer.py  # TiktokenTokenizer tests
  test_dataloader.py    # DataLoader + BOS/EOS masking tests
  test_sft_dataset.py   # SFT dataset tests
  test_stability.py     # StabilityMonitor + GQA tests
  test_mfu.py           # MFU computation tests
  test_optimizations.py # Optimization flag tests
  test_bpb_eval.py      # BPB evaluation tests
  test_core_eval.py     # CORE evaluation tests
scripts/
  inspect_parquet.py    # Utility to inspect parquet shard contents
docs/                   # Design docs (benchmarking, optimization, SFT, etc.)
train.sh                # Full pretraining pipeline script
mid_train.sh            # SFT convenience script
```

## Model Architecture

LLaMA-style decoder-only transformer in `smolllm/model.py`:

- **Positional encoding:** RoPE (rotary positional embeddings), precomputed cos/sin buffers
- **Attention:** Grouped Query Attention (GQA) with configurable `kv_ratio` (1=MHA, >1=GQA), fused QKV projection
- **Normalization:** Parameterless `F.rms_norm` (no learnable scale/bias)
- **Activation:** ReLU-squared (`F.relu(x).square()`) in the MLP
- **No bias** in any linear layers
- **No dropout** anywhere
- **Weight tying** between token embeddings and LM head (`wte.weight = lm_head.weight`)
- **Init:** Uniform for linear layers, normal(0, 1) for embeddings, zeros for output projections (`c_proj`)
- Optional: activation checkpointing, FlexAttention, Triton fused RoPE kernels

### Model dimension derivation

Model dimensions are derived from 4 knobs in `TrainConfig`:

- `n_layer` (depth), `aspect_ratio`, `head_dim`, `kv_ratio`
- `n_embd = round_up(n_layer * aspect_ratio, head_dim)`
- `n_head = n_embd // head_dim`
- `n_kv_head = n_head // kv_ratio`

### Key classes

- `GPTConfig` dataclass: model hyperparameters (vocab_size, block_size, n_layer, n_head, n_kv_head, n_embd)
- `GPT`: the model; `forward(idx, targets)` returns `(logits, loss)`, `generate()` for autoregressive sampling with optional EOS stopping

## Tokenizer

Two tokenizer implementations in `smolllm/tokenizer.py`:

- `Tokenizer` — pure-Python BPE with GPT-4 regex pattern, heap-based pair selection
- `TiktokenTokenizer` — wraps `Tokenizer` for training, delegates encode/decode to `tiktoken.Encoding` for speed

Special tokens (10 total, assigned at top of vocab range):
`<|bos|>`, `<|eos|>`, `<|user_start|>`, `<|user_end|>`, `<|assistant_start|>`, `<|assistant_end|>`, `<|python_start|>`, `<|python_end|>`, `<|output_start|>`, `<|output_end|>`

Training supports both single-string and iterable corpus inputs, with parallel shard processing via `train_parallel()`.

## Data Pipeline

### Pretraining

- Source: `karpathy/fineweb-edu-100b-shuffle` (HuggingFace), downloaded as parquet to `data/`
- `TokenBuffer` reads parquet files, batch-tokenizes via `encode_batch()`, and streams contiguous token chunks
- Documents are wrapped with `<|bos|>` and `<|eos|>` tokens
- `DataLoader` slices `B*T+1` chunks into `(x, y)` batches; masks `<|bos|>` tokens in targets to `-1`
- `PrefetchDataLoader` adds a background thread for overlapping I/O with compute
- Train/eval split: all shards except the last for training, last shard for eval

### SFT (Mid-training)

- `SFTDataset` base class with implementations: `SmolTalk`, `MMLU`, `GSM8K`, `CustomJSON`, `SimpleSpelling`, `SpellingBee`
- `TaskMixture` concatenates multiple datasets; `SFTDataLoader` tokenizes on-the-fly into a rolling buffer
- Conversations formatted as: `<|bos|><|user_start|>msg<|user_end|><|assistant_start|>msg<|assistant_end|>...`

**Training mixture (~848K examples):**
- SmolTalk: 460K general conversation examples
- MMLU (auxiliary_train): 100K multiple choice problems (ARC, MC_TEST, OBQA, RACE)
- GSM8K: 8K math reasoning problems with calculator tool use
- identity_conversations.jsonl: 1K synthetic identity conversations (2 epochs = 2K)
- SimpleSpelling: 200K spelling examples ("spell the word X")
- SpellingBee: 80K character counting ("how many 'r' in 'strawberry'")

**Validation mixture (~39K examples):**
- SmolTalk test: 24K, MMLU test: 5.2K, GSM8K test: 420

## Training

### Pretraining (`smolllm/train.py`)

- `TrainConfig` dataclass with all hyperparameters
- Default: depth=6, aspect_ratio=64, head_dim=64, kv_ratio=1, block_size=512, batch_size=32, total_batch_size=16384
- `data_param_ratio=20` auto-computes `max_iters` from model params (Chinchilla scaling)
- AdamW optimizer with weight decay on 2D params only, cosine LR schedule with warmup
- Mixed precision via `torch.amp.autocast` (bfloat16 on CUDA/MPS, float32 on CPU)
- `torch.compile` applied by default; `torch.set_float32_matmul_precision("high")`
- `StabilityMonitor` tracks per-layer grad norms, weight norms, update ratios; detects NaN/Inf and loss spikes
- Checkpoints saved at best eval loss to `checkpoints/best_model.pt`
- Logging to console + file + W&B (optional, `--no_wandb` to disable)
- CORE and BPB evaluations at configurable intervals (`--core_interval`, `--bpb_interval`)

### SFT (`smolllm/mid_train.py`)

- `MidTrainConfig` dataclass; loads pretrained checkpoint, cleans `_orig_mod.` prefixes from `torch.compile`
- Default: batch_size=16, total_batch_size=8192, learning_rate=1e-4, max_iters=10000
- Saves best and final SFT checkpoints to `checkpoints/sft/`

## Evaluation

- **BPB** (`bpb_eval.py`): Bits-per-byte metric, normalizes loss by token byte lengths for fair cross-tokenizer comparison. Formula: `BPB = (sum(per_token_loss * token_byte_length) / total_bytes) / ln(2)`
- **CORE** (`core_eval.py`): In-context learning benchmark with multiple choice, schema, and language modeling tasks. Downloads eval bundle from S3, uses batched forward passes. Reports per-task accuracy and a centered aggregate `core_metric`.

## Testing Conventions

- Tests use `pytest` with fixtures in `tests/conftest.py`
- Tests create small models (2 layers, 64 dim, vocab ~280-300) for fast CPU execution
- Temporary parquet files via `tempfile.TemporaryDirectory`
- Tokenizers trained on small corpora (vocab_size=300) for tests
- Run: `uv run pytest tests/ -v`

## Key Conventions

- All modules runnable as CLI: `uv run python -m smolllm.<module>`
- Configuration via dataclasses (`TrainConfig`, `MidTrainConfig`, `GPTConfig`, `BenchmarkConfig`)
- Python 3.13+ required; uses `type | None` union syntax throughout
- No bias in linear layers, no dropout anywhere in the model
- `uv` for dependency management (pyproject.toml + uv.lock)
- Checkpoints saved as PyTorch dicts with keys: `model`, `optimizer`, `model_config`, `iter_num`, `best_loss`
- `torch.compile` state dict prefixes (`_orig_mod.`) cleaned on checkpoint load

## Optimization Flags

Available via CLI args on `train.py` and `benchmark.py`:
- `--cudnn-benchmark` — Enable cuDNN autotuning
- `--tf32-matmul` — Enable TF32 precision on Ampere+ GPUs
- `--use-fused-adamw` — Use CUDA fused AdamW
- `--use-8bit-adamw` — Use bitsandbytes 8-bit AdamW
- `--activation-checkpointing` — Gradient checkpointing to reduce memory
- `--use-flex-attention` — FlexAttention instead of SDPA
- `--use-triton-kernels` — Fused Triton RoPE kernels
- `--torch-compile-mode` — `default`, `reduce-overhead`, or `max-autotune`
