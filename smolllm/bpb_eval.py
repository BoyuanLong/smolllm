"""BPB (bits per byte) evaluation for language models.

BPB normalizes loss by bytes instead of tokens, enabling fair comparison
across tokenizers with different vocabulary sizes and compression rates.

Formula: BPB = (sum(per_token_loss * token_byte_length) / total_bytes) / ln(2)
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F

if TYPE_CHECKING:
    from smolllm.model import GPT
    from smolllm.tokenizer import TiktokenTokenizer


@torch.no_grad()
def compute_bpb(
    model: "GPT",
    eval_loader,
    tokenizer: "TiktokenTokenizer",
    device: torch.device,
    max_batches: int | None = None,
    device_type: str = "cpu",
    amp_dtype: torch.dtype = torch.bfloat16,
) -> dict:
    """Compute bits per byte (BPB) on the evaluation set.

    Args:
        model: The language model to evaluate.
        eval_loader: DataLoader providing (x, y) batches.
        tokenizer: Tokenizer with vocabulary for token length lookup.
        device: Device to run evaluation on.
        max_batches: Maximum number of batches to evaluate (None = all).
        device_type: Device type string for autocast.
        amp_dtype: Dtype for autocast.

    Returns:
        Dictionary with:
            - bpb: bits per byte
            - total_bytes: total bytes evaluated
            - total_tokens: total tokens evaluated
            - avg_token_length: average bytes per token
    """
    model.eval()

    # Precompute token lengths tensor (vocab_size,)
    token_lengths = tokenizer.get_token_lengths_tensor(device)

    total_weighted_loss = 0.0
    total_bytes = 0
    total_tokens = 0

    eval_loader.reset()
    for batch_idx, (x, y) in enumerate(eval_loader):
        if max_batches is not None and batch_idx >= max_batches:
            break

        # Forward pass to get logits
        with torch.amp.autocast(device_type=device_type, dtype=amp_dtype):
            logits, _ = model(x, y)

        # Compute per-token cross entropy loss (no reduction)
        # logits: (B, T, vocab_size), y: (B, T)
        B, T, V = logits.shape
        per_token_loss = F.cross_entropy(
            logits.view(-1, V),
            y.view(-1),
            reduction="none",
            ignore_index=-1,
        )  # Shape: (B * T,)

        # Get byte lengths for target tokens
        target_lengths = token_lengths[y.view(-1)]  # Shape: (B * T,)

        # Weight losses by byte length and sum
        weighted_loss = (per_token_loss * target_lengths).sum().item()
        batch_bytes = target_lengths.sum().item()
        batch_tokens = (y != -1).sum().item()  # Count non-padding tokens

        total_weighted_loss += weighted_loss
        total_bytes += batch_bytes
        total_tokens += batch_tokens

    model.train()

    # Compute BPB: divide by total bytes and convert to bits (divide by ln(2))
    if total_bytes > 0:
        bpb = (total_weighted_loss / total_bytes) / math.log(2)
        avg_token_length = total_bytes / total_tokens if total_tokens > 0 else 0.0
    else:
        bpb = float("inf")
        avg_token_length = 0.0

    return {
        "bpb": bpb,
        "total_bytes": int(total_bytes),
        "total_tokens": total_tokens,
        "avg_token_length": avg_token_length,
    }
