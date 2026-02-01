# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

smolllm - A small language model pretraining project using the fineweb-edu dataset.

## Build & Development Commands

```bash
# Install dependencies (creates .venv automatically)
uv sync

# Download dataset shards (default: 1 shard)
uv run python smolllm/dataset.py --num_shards 10
```

## Data

Uses the `karpathy/fineweb-edu-100b-shuffle` dataset from Hugging Face. Data is downloaded to `data/` directory as parquet files.
