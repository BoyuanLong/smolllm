#!/bin/bash
# Mid-training (supervised fine-tuning) script
# Fine-tunes a pretrained model on instruction/conversation data

set -e

# Default values
CHECKPOINT_PATH="${CHECKPOINT_PATH:-checkpoints/best_model.pt}"
IDENTITY_CONVERSATIONS="${IDENTITY_CONVERSATIONS:-data/sft/identity_conversations.jsonl}"
BATCH_SIZE="${BATCH_SIZE:-16}"
TOTAL_BATCH_SIZE="${TOTAL_BATCH_SIZE:-8192}"
LEARNING_RATE="${LEARNING_RATE:-1e-4}"
MAX_ITERS="${MAX_ITERS:-10000}"
CHECKPOINT_DIR="${CHECKPOINT_DIR:-checkpoints/sft}"

echo "========================================="
echo "Mid-training (Supervised Fine-tuning)"
echo "========================================="
echo "Checkpoint: $CHECKPOINT_PATH"
echo "Identity conversations: $IDENTITY_CONVERSATIONS"
echo "Batch size: $BATCH_SIZE"
echo "Total batch size: $TOTAL_BATCH_SIZE"
echo "Learning rate: $LEARNING_RATE"
echo "Max iterations: $MAX_ITERS"
echo "Output: $CHECKPOINT_DIR"
echo "========================================="
echo ""

# Check if checkpoint exists
if [ ! -f "$CHECKPOINT_PATH" ]; then
    echo "Error: Checkpoint not found at $CHECKPOINT_PATH"
    echo "Please train a model first using: ./train.sh"
    exit 1
fi

# Check if identity conversations exist
if [ ! -f "$IDENTITY_CONVERSATIONS" ]; then
    echo "Identity conversations not found. Downloading..."
    uv run python -m smolllm.prepare_sft_data --output_dir "$(dirname "$IDENTITY_CONVERSATIONS")"
fi

# Run mid-training
uv run python -m smolllm.mid_train \
    --checkpoint_path "$CHECKPOINT_PATH" \
    --identity_conversations "$IDENTITY_CONVERSATIONS" \
    --batch_size "$BATCH_SIZE" \
    --total_batch_size "$TOTAL_BATCH_SIZE" \
    --learning_rate "$LEARNING_RATE" \
    --max_iters "$MAX_ITERS" \
    --checkpoint_dir "$CHECKPOINT_DIR" \
    "$@"
