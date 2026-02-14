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

# Mid-training (Supervised Fine-tuning)
# Download SFT datasets (including identity_conversations.jsonl)
uv run python -m smolllm.prepare_sft_data --output_dir data/sft

# Fine-tune from a pretrained checkpoint
uv run python -m smolllm.mid_train --checkpoint_path checkpoints/best_model.pt

# Or use the convenience script
./mid_train.sh

# Default SFT config: batch_size=16, total_batch_size=8192 tokens,
# learning_rate=1e-4 (lower than pretraining), max_iters=10000

# Benchmark training performance (for optimization)
uv run python -m smolllm.benchmark --output baseline.json

# Compare benchmark results
uv run python -m smolllm.benchmark --compare baseline.json optimized.json

# Train with optimization flags
uv run python -m smolllm.train --cudnn-benchmark --tf32-matmul --use-fused-adamw
```

## Performance Optimization

For iterative training speed optimization, see **[docs/OPTIMIZATION_WORKFLOW.md](docs/OPTIMIZATION_WORKFLOW.md)**.

Key tools:
- `smolllm/benchmark.py` - Quick (2-5 min) reproducible performance measurements
- Optimization flags in `train.py`: `--cudnn-benchmark`, `--tf32-matmul`, `--use-fused-adamw`, `--torch-compile-mode`

Typical workflow:
1. Run baseline: `uv run python -m smolllm.benchmark --output baseline.json`
2. Test optimization: `uv run python -m smolllm.benchmark --cudnn-benchmark --output optimized.json`
3. Compare: `uv run python -m smolllm.benchmark --compare baseline.json optimized.json`
4. Validate: `uv run pytest tests/ -v && uv run python -m smolllm.train --max_iters 500`
5. Commit if improvement ≥ 2%, revert otherwise

See the workflow guide for detailed optimization opportunities and best practices.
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

### Pretraining Data

Uses the `karpathy/fineweb-edu-100b-shuffle` dataset from Hugging Face. Data is downloaded to `data/` directory as parquet files.

### Mid-training (SFT) Data

Supervised fine-tuning uses a task mixture of conversational and instruction-following datasets:

**Training mixture (848K examples):**
- SmolTalk: 460K general conversation examples
- MMLU (auxiliary_train): 100K multiple choice problems (ARC, MC_TEST, OBQA, RACE)
- GSM8K: 8K math reasoning problems with calculator tool use
- identity_conversations.jsonl: 1K synthetic identity conversations (2 epochs = 2K)
- SimpleSpelling: 200K spelling examples ("spell the word X")
- SpellingBee: 80K character counting ("how many 'r' in 'strawberry'")

**Validation mixture (~39K examples):**
- SmolTalk test: 24K examples
- MMLU test: 5.2K examples (subset to match train ratio)
- GSM8K test: 420 examples (subset to match train ratio)
