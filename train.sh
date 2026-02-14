#!/bin/bash
set -e

# Default values
NUM_SHARDS=${NUM_SHARDS:-5}
VOCAB_SIZE=${VOCAB_SIZE:-65536}
SKIP_TOKENIZER=${SKIP_TOKENIZER:-0}

# Model architecture
DEPTH=${DEPTH:-6}                          # number of transformer layers (n_layer)
ASPECT_RATIO=${ASPECT_RATIO:-64}           # base_dim = DEPTH * ASPECT_RATIO, then rounded up to HEAD_DIM multiple
HEAD_DIM=${HEAD_DIM:-128}                   # dimension per attention head
MAX_SEQ_LEN=${MAX_SEQ_LEN:-512}            # context length (block_size)
KV_RATIO=${KV_RATIO:-4}                    # Q-to-KV head ratio (1 = MHA, >1 = GQA)

# Training
DATA_PARAM_RATIO=${DATA_PARAM_RATIO:-20}  # Chinchilla data-to-param ratio (auto max_iters)
TOTAL_BATCH_SIZE=${TOTAL_BATCH_SIZE:-16384} # total batch size in tokens
DEVICE_BATCH_SIZE=${DEVICE_BATCH_SIZE:-32} # per-device micro batch size
CORE_INTERVAL=${CORE_INTERVAL:-2500}
BPB_INTERVAL=${BPB_INTERVAL:-500}
LOSS_SPIKE_THRESHOLD=${LOSS_SPIKE_THRESHOLD:-2.0}

echo "=== SmolLLM Training Pipeline ==="
echo "NUM_SHARDS: $NUM_SHARDS"
echo "VOCAB_SIZE: $VOCAB_SIZE"
echo "SKIP_TOKENIZER: $SKIP_TOKENIZER"
echo ""
echo "Model: depth=$DEPTH, aspect_ratio=$ASPECT_RATIO, head_dim=$HEAD_DIM, max_seq_len=$MAX_SEQ_LEN"
echo "Training: data_param_ratio=$DATA_PARAM_RATIO, total_batch_size=$TOTAL_BATCH_SIZE, device_batch_size=$DEVICE_BATCH_SIZE"
echo "Eval: core_interval=$CORE_INTERVAL, bpb_interval=$BPB_INTERVAL"
echo "Stability: loss_spike_threshold=$LOSS_SPIKE_THRESHOLD"
echo ""

# Step 1: Download dataset
echo "=== Step 1: Downloading dataset shards ==="
uv run python -m smolllm.dataset --num_shards "$NUM_SHARDS"

# Step 2: Train tokenizer
if [ "$SKIP_TOKENIZER" = "0" ]; then
    echo "=== Step 2: Training tokenizer ==="
    uv run python -m smolllm.train_tokenizer --vocab_size "$VOCAB_SIZE" --num_shards "$NUM_SHARDS"
else
    echo "=== Step 2: Skipping tokenizer training ==="
fi

# Verify tokenizer vocab size matches expected
TOKENIZER_PATH="checkpoints/tokenizer.json"
if [ ! -f "$TOKENIZER_PATH" ]; then
    echo "ERROR: Tokenizer not found at $TOKENIZER_PATH" >&2
    exit 1
fi
ACTUAL_VOCAB=$(python3 -c "import json; print(json.load(open('$TOKENIZER_PATH'))['vocab_size'])")
if [ "$ACTUAL_VOCAB" != "$VOCAB_SIZE" ]; then
    echo "ERROR: Tokenizer vocab size mismatch: expected $VOCAB_SIZE, got $ACTUAL_VOCAB" >&2
    echo "  Re-run with SKIP_TOKENIZER=0 to retrain the tokenizer." >&2
    exit 1
fi

# Step 3: Train model
echo "=== Step 3: Training model ==="
uv run python -m smolllm.train \
    --num_shards "$NUM_SHARDS" \
    --n_layer "$DEPTH" \
    --aspect_ratio "$ASPECT_RATIO" \
    --head_dim "$HEAD_DIM" \
    --block_size "$MAX_SEQ_LEN" \
    --data_param_ratio "$DATA_PARAM_RATIO" \
    --total_batch_size "$TOTAL_BATCH_SIZE" \
    --batch_size "$DEVICE_BATCH_SIZE" \
    --core_interval "$CORE_INTERVAL" \
    --bpb_interval "$BPB_INTERVAL" \
    --loss_spike_threshold "$LOSS_SPIKE_THRESHOLD" \
    --kv_ratio "$KV_RATIO"

echo "=== Training complete ==="
