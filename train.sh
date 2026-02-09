#!/bin/bash
set -e

# Default values
NUM_SHARDS=${NUM_SHARDS:-10}
VOCAB_SIZE=${VOCAB_SIZE:-8192}
MAX_ITERS=${MAX_ITERS:-5000}
CORE_INTERVAL=${CORE_INTERVAL:-500}
BPB_INTERVAL=${BPB_INTERVAL:-500}

echo "=== SmolLLM Training Pipeline ==="
echo "NUM_SHARDS: $NUM_SHARDS"
echo "VOCAB_SIZE: $VOCAB_SIZE"
echo "MAX_ITERS: $MAX_ITERS"
echo "CORE_INTERVAL: $CORE_INTERVAL"
echo "BPB_INTERVAL: $BPB_INTERVAL"
echo ""

# Step 1: Download dataset
echo "=== Step 1: Downloading dataset shards ==="
uv run python -m smolllm.dataset --num_shards "$NUM_SHARDS"

# Step 2: Train tokenizer
echo "=== Step 2: Training tokenizer ==="
uv run python -m smolllm.train_tokenizer --vocab_size "$VOCAB_SIZE" --num_shards "$NUM_SHARDS"

# Step 3: Train model
echo "=== Step 3: Training model ==="
uv run python -m smolllm.train \
    --num_shards "$NUM_SHARDS" \
    --max_iters "$MAX_ITERS" \
    --core_interval "$CORE_INTERVAL" \
    --bpb_interval "$BPB_INTERVAL"

echo "=== Training complete ==="
