# Mid-Training Quick Start

## TL;DR

```bash
# 1. Download SFT data
uv run python -m smolllm.prepare_sft_data

# 2. Run mid-training
./mid_train.sh

# 3. Test the fine-tuned model
uv run python -m smolllm.generate \
    --checkpoint checkpoints/sft/best_sft_model.pt \
    --prompt "Spell the word 'strawberry'."
```

## What is Mid-Training?

Mid-training (supervised fine-tuning) takes your pretrained model and teaches it to:
- Follow instructions
- Answer questions
- Have conversations
- Solve specific tasks (math, spelling, etc.)

**Before mid-training:**
```
Prompt: "Spell the word 'apple'."
Output: "The quick brown fox jumps..." (random continuation)
```

**After mid-training:**
```
Prompt: "Spell the word 'apple'."
Output: "apple"
```

## Prerequisites

You need a pretrained checkpoint. If you don't have one:

```bash
# Quick pretrain (1 shard, ~10 minutes on GPU)
uv run python -m smolllm.dataset --num_shards 1
uv run python -m smolllm.train_tokenizer --vocab_size 8192 --num_shards 1
./train.sh  # Creates checkpoints/best_model.pt
```

## Step-by-Step Guide

### 1. Install Dependencies

```bash
uv sync
```

### 2. Prepare SFT Data

```bash
# Download identity_conversations.jsonl and verify datasets
uv run python -m smolllm.prepare_sft_data
```

Expected output:
```
Downloading identity_conversations.jsonl...
Downloaded to data/sft/identity_conversations.jsonl
Verified: 1000 examples in identity_conversations.jsonl

Verifying HuggingFace datasets...
  Checking HuggingFaceTB/smoltalk (train)... ✓
  Checking cais/mmlu (auxiliary_train)... ✓
  Checking openai/gsm8k (main)... ✓
All datasets accessible!
```

### 3. Run Mid-Training

**Option A: Use the script (recommended)**

```bash
./mid_train.sh
```

**Option B: Python command**

```bash
uv run python -m smolllm.mid_train \
    --checkpoint_path checkpoints/best_model.pt \
    --max_iters 10000
```

**Option C: Custom configuration**

```bash
# Lower learning rate, more iterations
export LEARNING_RATE=5e-5
export MAX_ITERS=20000
./mid_train.sh
```

### 4. Monitor Progress

Training logs go to `checkpoints/sft/mid_train.log`.

Watch in real-time:
```bash
tail -f checkpoints/sft/mid_train.log
```

Key indicators:
- **Loss decreasing**: Good! Target: <2.0
- **Samples improving**: Check generated text every 100 iters
- **Eval loss**: Best checkpoint saved when this improves

### 5. Test Your Model

Generate text with the fine-tuned model:

```bash
uv run python -c "
from smolllm.model import GPT
from smolllm.tokenizer import TiktokenTokenizer
import torch

# Load model
checkpoint = torch.load('checkpoints/sft/best_sft_model.pt')
model = GPT.from_pretrained('checkpoints/sft/best_sft_model.pt')
tokenizer = TiktokenTokenizer.load('checkpoints/tokenizer.json')

# Generate
prompt = \"Spell the word 'strawberry'.\"
tokens = tokenizer.encode(prompt)
x = torch.tensor([tokens])
y = model.generate(x, max_new_tokens=50)
print(tokenizer.decode(y[0].tolist()))
"
```

## Common Workflows

### Quick Test (Fast Training)

For testing the pipeline:

```bash
uv run python -m smolllm.mid_train \
    --max_iters 100 \
    --batch_size 8 \
    --checkpoint_dir checkpoints/sft_test
```

### Production Training

For best results:

```bash
export MAX_ITERS=20000
export LEARNING_RATE=1e-4
export BATCH_SIZE=32
export TOTAL_BATCH_SIZE=16384
./mid_train.sh
```

### Resume from Checkpoint

To continue training:

```bash
uv run python -m smolllm.mid_train \
    --checkpoint_path checkpoints/sft/best_sft_model.pt \
    --max_iters 5000 \
    --checkpoint_dir checkpoints/sft_continued
```

## Configuration Cheat Sheet

| Parameter | Default | Low (Fast) | High (Quality) |
|-----------|---------|------------|----------------|
| `max_iters` | 10000 | 1000 | 20000 |
| `learning_rate` | 1e-4 | 5e-5 | 3e-4 |
| `batch_size` | 16 | 8 | 32 |
| `total_batch_size` | 8192 | 4096 | 16384 |
| `warmup_iters` | 100 | 50 | 200 |

## Troubleshooting

### "Checkpoint not found"

```bash
# Make sure you have a pretrained checkpoint
ls checkpoints/best_model.pt

# If not, train one first
./train.sh
```

### "Dataset not found"

```bash
# Re-run data preparation
uv run python -m smolllm.prepare_sft_data --output_dir data/sft
```

### Out of Memory

```bash
# Reduce batch size
export BATCH_SIZE=8
./mid_train.sh
```

### Loss not improving

- Try lower learning rate: `export LEARNING_RATE=5e-5`
- Check samples: are they making sense?
- Verify checkpoint loaded: check logs for "✓ Loaded checkpoint"

## Dataset Overview

The task mixture trains on ~848K examples:

| Dataset | Size | Type | Purpose |
|---------|------|------|---------|
| SmolTalk | 460K | Conversation | General chat ability |
| MMLU | 100K | Multiple choice | Knowledge & reasoning |
| GSM8K | 8K | Math | Step-by-step problem solving |
| Identity | 2K | Conversation | Model self-awareness |
| SimpleSpelling | 200K | Task | Basic spelling |
| SpellingBee | 80K | Task | Character counting |

## Next Steps

After mid-training:

1. **Evaluate**: Test on held-out benchmarks
2. **Deploy**: Use the model for inference
3. **Iterate**: Fine-tune on your domain-specific data

## Advanced: Custom Datasets

Add your own data in JSONL format:

```json
{"messages": [{"role": "user", "content": "Question?"}, {"role": "assistant", "content": "Answer."}]}
```

Then modify `smolllm/mid_train.py`:

```python
from smolllm.sft_dataset import CustomJSON

train_dataset = TaskMixture([
    # ... existing datasets
    CustomJSON(filepath="data/my_data.jsonl"),
])
```

## Resources

- Full guide: [docs/MID_TRAINING.md](MID_TRAINING.md)
- Dataset API: [smolllm/sft_dataset.py](../smolllm/sft_dataset.py)
- Training script: [smolllm/mid_train.py](../smolllm/mid_train.py)

## Support

For issues:
- Check logs: `checkpoints/sft/mid_train.log`
- Verify data: `uv run python -m smolllm.prepare_sft_data`
- Test datasets: `uv run pytest tests/test_sft_dataset.py -v`
