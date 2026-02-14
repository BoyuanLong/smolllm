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
N_KV_HEAD=${N_KV_HEAD:-}                   # KV heads for GQA (empty = MHA, same as n_head)

# Training
NUM_ITERATIONS=${NUM_ITERATIONS:-5000}     # max training iterations
TOTAL_BATCH_SIZE=${TOTAL_BATCH_SIZE:-16384} # total batch size in tokens
DEVICE_BATCH_SIZE=${DEVICE_BATCH_SIZE:-32} # per-device micro batch size
CORE_INTERVAL=${CORE_INTERVAL:-500}
BPB_INTERVAL=${BPB_INTERVAL:-500}
LOSS_SPIKE_THRESHOLD=${LOSS_SPIKE_THRESHOLD:-2.0}

# Derived values: round base_dim up to nearest multiple of head_dim
BASE_DIM=$((DEPTH * ASPECT_RATIO))
N_EMBD=$(( ((BASE_DIM + HEAD_DIM - 1) / HEAD_DIM) * HEAD_DIM ))
N_HEAD=$((N_EMBD / HEAD_DIM))

echo "=== SmolLLM Training Pipeline ==="
echo "NUM_SHARDS: $NUM_SHARDS"
echo "VOCAB_SIZE: $VOCAB_SIZE"
echo "SKIP_TOKENIZER: $SKIP_TOKENIZER"
echo ""
echo "Model: depth=$DEPTH, aspect_ratio=$ASPECT_RATIO, head_dim=$HEAD_DIM"
echo "  -> n_head=$N_HEAD, n_kv_head=${N_KV_HEAD:-$N_HEAD} (${N_KV_HEAD:+GQA}${N_KV_HEAD:-MHA}), n_embd=$N_EMBD, max_seq_len=$MAX_SEQ_LEN"
echo "Training: num_iterations=$NUM_ITERATIONS, total_batch_size=$TOTAL_BATCH_SIZE, device_batch_size=$DEVICE_BATCH_SIZE"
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

# Step 3: Train model
echo "=== Step 3: Training model ==="
uv run python -m smolllm.train \
    --num_shards "$NUM_SHARDS" \
    --n_layer "$DEPTH" \
    --n_head "$N_HEAD" \
    --n_embd "$N_EMBD" \
    --block_size "$MAX_SEQ_LEN" \
    --max_iters "$NUM_ITERATIONS" \
    --total_batch_size "$TOTAL_BATCH_SIZE" \
    --batch_size "$DEVICE_BATCH_SIZE" \
    --core_interval "$CORE_INTERVAL" \
    --bpb_interval "$BPB_INTERVAL" \
    --loss_spike_threshold "$LOSS_SPIKE_THRESHOLD" \
    ${N_KV_HEAD:+--n_kv_head "$N_KV_HEAD"}

echo "=== Training complete ==="
