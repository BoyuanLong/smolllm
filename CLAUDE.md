# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

smolllm - A small language model pretraining project using the fineweb-edu dataset.

## Build & Development Commands

```bash
# Install dependencies (creates .venv automatically)
uv sync

# Download dataset shards (default: 1 shard)
uv run python -m smolllm.dataset --num_shards 10

# Train tokenizer (default: vocab_size=8192, uses all shards)
uv run python -m smolllm.train_tokenizer --vocab_size 8192 --num_shards 1

# Evaluate tokenizer (roundtrip accuracy and compression)
uv run python -m smolllm.eval_tokenizer checkpoints/tokenizer.json --dataset data/shard_00000.parquet

# Train model (pretraining) - uses default config
uv run python -m smolllm.train --num_shards 1

# Default config: depth=6, aspect_ratio=64, head_dim=64, kv_ratio=1,
# block_size=512, batch_size=32, total_batch_size=16384 tokens,
# eval_every=100, sample_every=100, data_param_ratio=20 (auto max_iters)

# Run tests
uv run pytest tests/ -v
```

## Model Architecture

LLaMA-style decoder-only transformer following modern LLM best practices:

- **Positional encoding:** RoPE (rotary positional embeddings)
- **Attention:** Grouped Query Attention (GQA) with configurable `kv_ratio` (1=MHA, >1=GQA)
- **Normalization:** Parameterless `F.rms_norm` (no learnable scale/bias)
- **Activation:** ReLU² (`F.relu(x).square()`) in the MLP
- **No bias** in any linear layers
- **No dropout** anywhere
- **Weight tying** between token embeddings and LM head

### Model dimension derivation

Model dimensions are derived from 4 knobs:

- `n_layer` (depth), `aspect_ratio`, `head_dim`, `kv_ratio`
- `n_embd = round_up(n_layer * aspect_ratio, head_dim)`
- `n_head = n_embd // head_dim`
- `n_kv_head = n_head // kv_ratio`

## Data

Uses the `karpathy/fineweb-edu-100b-shuffle` dataset from Hugging Face. Data is downloaded to `data/` directory as parquet files.
