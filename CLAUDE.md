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

# Run tests
uv run pytest tests/ -v
```

## Data

Uses the `karpathy/fineweb-edu-100b-shuffle` dataset from Hugging Face. Data is downloaded to `data/` directory as parquet files.
