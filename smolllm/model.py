"""Simple GPT-style transformer decoder model for pretraining."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as torch_checkpoint

try:
    from torch.nn.attention.flex_attention import flex_attention, create_block_mask
    FLEX_ATTENTION_AVAILABLE = True
except ImportError:
    FLEX_ATTENTION_AVAILABLE = False


def precompute_rope_freqs(
    head_dim: int, seq_len: int, theta: float = 10000.0
) -> tuple[torch.Tensor, torch.Tensor]:
    """Precompute cos/sin tables for RoPE.

    Returns (cos, sin) each of shape (seq_len, head_dim // 2).
    """
    freqs = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    t = torch.arange(seq_len, dtype=torch.float32)
    angles = torch.outer(t, freqs)  # (seq_len, head_dim // 2)
    return torch.cos(angles), torch.sin(angles)


def apply_rotary_emb(
    xq: torch.Tensor, xk: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply rotary positional embeddings to query and key tensors.

    Args:
        xq: Query tensor of shape (B, n_head, T, head_dim)
        xk: Key tensor of shape (B, n_head, T, head_dim)
        cos: Cosine table of shape (T, head_dim // 2)
        sin: Sine table of shape (T, head_dim // 2)
    """
    # cos/sin: (T, head_dim//2) -> (1, 1, T, head_dim//2)
    cos = cos.unsqueeze(0).unsqueeze(0)
    sin = sin.unsqueeze(0).unsqueeze(0)

    # Split into even/odd pairs, rotate, interleave back
    xq1, xq2 = xq.float()[..., ::2], xq.float()[..., 1::2]
    xk1, xk2 = xk.float()[..., ::2], xk.float()[..., 1::2]

    xq_out = torch.stack([xq1 * cos - xq2 * sin, xq1 * sin + xq2 * cos], dim=-1).flatten(-2)
    xk_out = torch.stack([xk1 * cos - xk2 * sin, xk1 * sin + xk2 * cos], dim=-1).flatten(-2)
    return xq_out.type_as(xq), xk_out.type_as(xk)


@dataclass
class GPTConfig:
    """Configuration for GPT model."""

    vocab_size: int = 8192
    block_size: int = 256  # maximum sequence length
    n_layer: int = 6
    n_head: int = 6
    n_kv_head: int | None = None  # KV heads for GQA (None = same as n_head, i.e. MHA)
    n_embd: int = 384
    activation_checkpointing: bool = False
    use_flex_attention: bool = False
    use_triton_kernels: bool = False


class CausalSelfAttention(nn.Module):
    """Multi-head causal self-attention with Grouped Query Attention (GQA) support."""

    def __init__(self, config: GPTConfig):
        super().__init__()
        assert config.n_embd % config.n_head == 0

        self.n_head = config.n_head
        self.n_kv_head = config.n_kv_head if config.n_kv_head is not None else config.n_head
        assert config.n_head % self.n_kv_head == 0, "n_head must be divisible by n_kv_head"
        self.n_rep = self.n_head // self.n_kv_head
        self.head_dim = config.n_embd // config.n_head
        self.n_embd = config.n_embd
        self.use_flex_attention = config.use_flex_attention
        self.use_triton_kernels = config.use_triton_kernels

        # Fused QKV projection (single matmul instead of 3 separate)
        self.q_dim = config.n_embd
        self.kv_dim = self.n_kv_head * self.head_dim
        self.qkv_proj = nn.Linear(config.n_embd, self.q_dim + 2 * self.kv_dim, bias=False)
        # output projection
        self.c_proj = nn.Linear(config.n_embd, config.n_embd, bias=False)

    def forward(self, x: torch.Tensor, rope_cos: torch.Tensor, rope_sin: torch.Tensor) -> torch.Tensor:
        B, T, C = x.size()

        # project to Q, K, V with single fused matmul
        qkv = self.qkv_proj(x)
        q = qkv[..., :self.q_dim].view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = qkv[..., self.q_dim:self.q_dim + self.kv_dim].view(B, T, self.n_kv_head, self.head_dim).transpose(1, 2)
        v = qkv[..., self.q_dim + self.kv_dim:].view(B, T, self.n_kv_head, self.head_dim).transpose(1, 2)

        # apply rotary positional embeddings to Q and K
        if self.use_triton_kernels:
            from smolllm.triton_kernels import fused_apply_rotary_emb
            q, k = fused_apply_rotary_emb(q, k, rope_cos, rope_sin)
        else:
            q, k = apply_rotary_emb(q, k, rope_cos, rope_sin)

        # expand KV heads to match Q heads for GQA
        if self.n_rep > 1:
            k = k.unsqueeze(2).expand(B, self.n_kv_head, self.n_rep, T, self.head_dim).reshape(B, self.n_head, T, self.head_dim)
            v = v.unsqueeze(2).expand(B, self.n_kv_head, self.n_rep, T, self.head_dim).reshape(B, self.n_head, T, self.head_dim)

        # causal self-attention
        if self.use_flex_attention and FLEX_ATTENTION_AVAILABLE:
            def causal_mask(b, h, q_idx, kv_idx):
                return q_idx >= kv_idx
            block_mask = create_block_mask(causal_mask, B=B, H=None, Q_LEN=T, KV_LEN=T, device=x.device)
            y = flex_attention(q, k, v, block_mask=block_mask)
        else:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)

        # reassemble all head outputs
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        y = self.c_proj(y)
        return y


class MLP(nn.Module):
    """Feed-forward network."""

    def __init__(self, config: GPTConfig):
        super().__init__()
        self.c_fc = nn.Linear(config.n_embd, 4 * config.n_embd, bias=False)
        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.c_fc(x)
        x = F.relu(x).square()
        x = self.c_proj(x)
        return x


class Block(nn.Module):
    """Transformer block: rms_norm -> attention -> rms_norm -> mlp."""

    def __init__(self, config: GPTConfig):
        super().__init__()
        self.attn = CausalSelfAttention(config)
        self.mlp = MLP(config)
        self.norm_shape = (config.n_embd,)

    def forward(self, x: torch.Tensor, rope_cos: torch.Tensor, rope_sin: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(F.rms_norm(x, self.norm_shape), rope_cos, rope_sin)
        x = x + self.mlp(F.rms_norm(x, self.norm_shape))
        return x


class GPT(nn.Module):
    """GPT language model."""

    def __init__(self, config: GPTConfig):
        super().__init__()
        self.config = config
        self.activation_checkpointing = config.activation_checkpointing

        head_dim = config.n_embd // config.n_head
        self.transformer = nn.ModuleDict(
            dict(
                wte=nn.Embedding(config.vocab_size, config.n_embd),
                h=nn.ModuleList([Block(config) for _ in range(config.n_layer)]),
            )
        )
        self.norm_shape = (config.n_embd,)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)

        # RoPE cos/sin buffers (not learned parameters)
        rope_cos, rope_sin = precompute_rope_freqs(head_dim, config.block_size)
        self.register_buffer("rope_cos", rope_cos)
        self.register_buffer("rope_sin", rope_sin)

        # weight tying
        self.transformer.wte.weight = self.lm_head.weight

        # init weights
        self.apply(self._init_weights)

        # wte: large std for distinct token representations (also used by lm_head via tying)
        torch.nn.init.normal_(self.transformer.wte.weight, mean=0.0, std=1.0)

        # output projections: zeros so residual branches are identity at init
        for pn, p in self.named_parameters():
            if pn.endswith("c_proj.weight"):
                torch.nn.init.zeros_(p)

        print(f"Model parameters: {self.get_num_params() / 1e6:.2f}M")

    def get_num_params(self) -> int:
        """Return the number of parameters in the model."""
        return sum(p.numel() for p in self.parameters())

    def estimate_flops_per_token(self) -> int:
        """Estimate FLOPs per token using the PaLM/Chinchilla approximation.

        Uses 6 * (N - N_emb) where N_emb = vocab_size * n_embd (embedding
        lookup is a gather, not a matmul).
        """
        n_emb = self.config.vocab_size * self.config.n_embd
        return 6 * (self.get_num_params() - n_emb)

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            s = math.sqrt(3) / math.sqrt(self.config.n_embd)
            torch.nn.init.uniform_(module.weight, -s, s)

    def forward(
        self, idx: torch.Tensor, targets: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Forward pass.

        Args:
            idx: Input token indices of shape (batch_size, seq_len)
            targets: Target token indices of shape (batch_size, seq_len), optional

        Returns:
            Tuple of (logits, loss) where loss is None if targets not provided
        """
        B, T = idx.size()
        assert T <= self.config.block_size, f"Sequence length {T} exceeds block size {self.config.block_size}"

        # Token embeddings (no positional embeddings — RoPE is applied in attention)
        x = self.transformer.wte(idx)

        # Slice RoPE tables for current sequence length
        rope_cos, rope_sin = self.rope_cos[:T], self.rope_sin[:T]

        # Transformer blocks
        for block in self.transformer.h:
            if self.activation_checkpointing:
                x = torch_checkpoint(block, x, rope_cos, rope_sin, use_reentrant=False)
            else:
                x = block(x, rope_cos, rope_sin)

        # Final RMS norm
        x = F.rms_norm(x, self.norm_shape)

        # LM head and loss
        if targets is not None:
            logits = self.lm_head(x)
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-1)
        else:
            # inference: only compute logits for last position
            logits = self.lm_head(x[:, [-1], :])
            loss = None

        return logits, loss

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: int | None = None,
        eos_token_id: int | None = None,
    ) -> torch.Tensor:
        """Generate new tokens autoregressively.

        Args:
            idx: Starting token indices of shape (batch_size, seq_len)
            max_new_tokens: Number of tokens to generate
            temperature: Sampling temperature
            top_k: If set, only sample from top k tokens
            eos_token_id: If set, stop generation when this token is sampled

        Returns:
            Token indices of shape (batch_size, seq_len + generated_tokens)
        """
        for _ in range(max_new_tokens):
            # crop context if needed
            idx_cond = idx if idx.size(1) <= self.config.block_size else idx[:, -self.config.block_size :]

            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / temperature

            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float("-inf")

            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)

            # Stop if EOS token is generated
            if eos_token_id is not None and (idx_next == eos_token_id).any():
                break

        return idx
