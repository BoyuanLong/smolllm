# Mid-Training (Supervised Fine-Tuning) Guide

This guide explains how to fine-tune a pretrained smolllm model on instruction/conversation data.

## Overview

Mid-training (also called supervised fine-tuning or SFT) takes a pretrained language model and fine-tunes it on conversational data to improve instruction-following and task-specific capabilities.

The training uses a task mixture inspired by the nanochat dataset specification:

```python
train_dataset = TaskMixture([
    SmolTalk(split="train"),              # 460K general conversations
    MMLU(subset="auxiliary_train"),       # 100K multiple choice problems
    GSM8K(subset="main"),                 # 8K math reasoning with calculator
    CustomJSON("identity_conversations"), # 1K synthetic identity (2x for 2 epochs)
    SimpleSpelling(size=200000),          # 200K spelling tasks
    SpellingBee(size=80000),              # 80K character counting
])  # Total: ~848K examples
```

## Quick Start

### 1. Prepare Data

Download the identity conversations dataset and verify HuggingFace datasets are accessible:

```bash
uv run python -m smolllm.prepare_sft_data --output_dir data/sft
```

This will:
- Download `identity_conversations.jsonl` from Karpathy's S3
- Verify access to SmolTalk, MMLU, and GSM8K on HuggingFace

### 2. Run Mid-Training

Using the convenience script:

```bash
./mid_train.sh
```

Or directly with Python:

```bash
uv run python -m smolllm.mid_train \
    --checkpoint_path checkpoints/best_model.pt \
    --identity_conversations data/sft/identity_conversations.jsonl \
    --batch_size 16 \
    --learning_rate 1e-4 \
    --max_iters 10000
```

### 3. Monitor Training

Training logs are saved to `checkpoints/sft/mid_train.log`. Key metrics:
- **Train loss**: Should decrease steadily (target: <2.0)
- **Eval loss**: Best checkpoint is saved when this improves
- **Samples**: Generated every 100 iterations to verify behavior

Example output:
```
iter   100/10000 (  1.0%) | loss 2.1234 (avg 2.3456) | grad 0.89 | lr 1.00e-04 | 45,231 tok/s | elapsed 2.3m | ETA 3.8h
  gpu: util 87% | mem 4.2/8.0GB (53%)
  stability: grad_norm [1.2e-01, 3.4e-01] | update_ratio [2.1e-04, 5.6e-04]
```

## Configuration

### Default Parameters

```python
batch_size: 16              # Smaller than pretraining for memory efficiency
total_batch_size: 8192      # Total tokens per iteration (includes grad accumulation)
learning_rate: 1e-4         # Lower than pretraining (3e-4) to preserve pretrained knowledge
max_iters: 10000            # ~84M tokens (848K examples * 100 tokens/example avg)
warmup_iters: 100
weight_decay: 0.1
```

### Environment Variables

You can override defaults via environment variables:

```bash
export CHECKPOINT_PATH="checkpoints/best_model.pt"
export BATCH_SIZE=8
export LEARNING_RATE=5e-5
export MAX_ITERS=20000
./mid_train.sh
```

### Command Line Arguments

All parameters can be overridden via CLI:

```bash
uv run python -m smolllm.mid_train \
    --checkpoint_path checkpoints/best_model.pt \
    --batch_size 8 \
    --learning_rate 5e-5 \
    --max_iters 20000 \
    --checkpoint_dir checkpoints/sft_run2 \
    --wandb_project my-sft-experiment
```

Run `uv run python -m smolllm.mid_train --help` for all options.

## Task Mixture Details

### SmolTalk (460K train, 24K test)
General conversational data from HuggingFaceTB/smoltalk.

**Format:**
```json
{
  "messages": [
    {"role": "user", "content": "Hello!"},
    {"role": "assistant", "content": "Hi! How can I help you?"}
  ]
}
```

### MMLU (100K train, 5.2K test subset)
Multiple choice questions from various academic subjects.

**Format:**
```
Question: What is the capital of France?

A. London
B. Paris
C. Berlin
D. Madrid

Answer: B
```

### GSM8K (8K train, 420 test subset)
Grade school math problems with step-by-step solutions.

**Example:**
```
Q: Janet has 3 apples. She buys 2 more. How many does she have?
A: Janet starts with 3 apples. She buys 2 more.
   3 + 2 = 5
   Therefore, Janet has 5 apples.
   #### 5
```

### Identity Conversations (1K, 2 epochs)
Synthetic conversations teaching the model about itself (name, purpose, limitations).

**Example:**
```json
{
  "messages": [
    {"role": "user", "content": "What is your name?"},
    {"role": "assistant", "content": "I am SmolLLM, a small language model."}
  ]
}
```

### SimpleSpelling (200K synthetic)
Teaches basic spelling by example.

```
Q: Spell the word 'apple'.
A: apple
```

### SpellingBee (80K synthetic)
Character counting task (like the viral "how many r in strawberry" problem).

```
Q: How many 'r' are in 'strawberry'?
A: 3
```

## Conversation Format

All examples are formatted using ChatML-style special tokens:

```
<|bos|><|im_start|>user
{user message}<|im_end|>
<|im_start|>assistant
{assistant message}<|im_end|>
```

This format is handled automatically by `format_conversation()` in `sft_dataset.py`.

## Checkpoints

Mid-training saves two checkpoints:

- `checkpoints/sft/best_sft_model.pt` - Best model based on eval loss
- `checkpoints/sft/final_sft_model.pt` - Final model after all iterations

Each checkpoint contains:
```python
{
    "model": state_dict,
    "optimizer": optimizer_state,
    "model_config": GPTConfig,
    "iter_num": int,
    "best_loss": float,
    "scaler": GradScaler (if using fp16),
}
```

## Resuming from Checkpoint

To resume mid-training from a previous SFT checkpoint:

```bash
uv run python -m smolllm.mid_train \
    --checkpoint_path checkpoints/sft/best_sft_model.pt \
    --checkpoint_dir checkpoints/sft_continued
```

Note: This loads the model weights and optimizer state, but starts iteration count from 0.

## Hyperparameter Tuning

### Learning Rate

- **Default (1e-4)**: Safe for most cases, preserves pretrained knowledge well
- **Higher (3e-4)**: Faster adaptation but may overwrite pretraining
- **Lower (5e-5)**: More conservative, better for small datasets

### Batch Size

- **Larger batches** (32+): More stable gradients, better for large datasets
- **Smaller batches** (8-16): More gradient noise, can help with generalization

### Max Iterations

Rule of thumb: `max_iters = dataset_size / (batch_size * grad_accum_steps) * num_epochs`

For the default task mixture (848K examples):
- 1 epoch: ~6,500 iters (at batch_size=16, grad_accum=32)
- 3 epochs: ~19,500 iters
- Default (10K iters): ~1.5 epochs

## Monitoring with W&B

Mid-training automatically logs to Weights & Biases if available:

```bash
# Login to W&B (one time)
wandb login

# Run with W&B logging
uv run python -m smolllm.mid_train \
    --wandb_project smolllm-sft \
    --wandb_run_name my-experiment

# Disable W&B
uv run python -m smolllm.mid_train --no_wandb
```

## Troubleshooting

### Out of Memory

Reduce batch size or block size:
```bash
uv run python -m smolllm.mid_train --batch_size 8 --block_size 256
```

### Loss Not Decreasing

- Check learning rate (may be too low)
- Verify checkpoint loaded correctly
- Check for data formatting issues in custom datasets

### NaN/Inf in Loss

Training will abort by default. Check:
- Learning rate (may be too high)
- Gradient clipping is enabled (default: max_norm=1.0)
- Mixed precision settings

Disable abort to continue past NaN (not recommended):
```bash
uv run python -m smolllm.mid_train --no-nan_abort
```

## Custom Datasets

To add your own conversational dataset:

```python
from smolllm.sft_dataset import CustomJSON, TaskMixture

# Your JSONL file format:
# {"messages": [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]}
# ... one example per line

# In mid_train.py, modify create_task_mixture():
train_dataset = TaskMixture([
    SmolTalk(split="train"),
    CustomJSON(filepath="data/my_custom_data.jsonl"),  # Add your data here
    # ... other datasets
])
```

## Performance Tips

1. **Use gradient accumulation** to simulate larger batch sizes without OOM
2. **Enable torch.compile** (default) for ~20% speedup
3. **Use bfloat16** on modern GPUs (automatic on CUDA with bf16 support)
4. **Prefetch data** is automatic in the DataLoader

## Next Steps

After mid-training, you can:

1. **Evaluate on benchmarks**: Use the trained model for zero-shot evaluation
2. **Further fine-tune**: Run additional mid-training on domain-specific data
3. **Deploy**: Export the model for inference

Example evaluation:
```bash
uv run python -m smolllm.core_eval \
    --checkpoint checkpoints/sft/best_sft_model.pt
```

## Architecture Notes

The SFT pipeline is built on:

- `sft_dataset.py`: Dataset classes and conversation formatting
- `mid_train.py`: Training loop and config
- `prepare_sft_data.py`: Data download and verification

All datasets inherit from `SFTDataset` and yield examples with a `messages` field containing a list of `{"role": str, "content": str}` dictionaries.
