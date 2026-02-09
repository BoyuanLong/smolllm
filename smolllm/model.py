"""Simple GPT-style transformer decoder model for pretraining."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ForwardTiming:
    """Timing breakdown for forward pass (in milliseconds)."""
    embedding: float = 0.0
    blocks: list[float] = field(default_factory=list)
    ln_f: float = 0.0
    lm_head: float = 0.0
    loss: float = 0.0
    total: float = 0.0

    def __str__(self) -> str:
        blocks_str = ", ".join(f"{t:.2f}" for t in self.blocks[:3])
        if len(self.blocks) > 3:
            blocks_str += f", ... ({len(self.blocks)} total, avg {sum(self.blocks)/len(self.blocks):.2f})"
        return (
            f"emb {self.embedding:.2f} | blocks [{blocks_str}] | "
            f"ln_f {self.ln_f:.2f} | lm_head {self.lm_head:.2f} | loss {self.loss:.2f} | "
            f"total {self.total:.2f}ms"
        )


@dataclass
class GPTConfig:
    """Configuration for GPT model."""

    vocab_size: int = 8192
    block_size: int = 256  # maximum sequence length
    n_layer: int = 6
    n_head: int = 6
    n_embd: int = 384
    dropout: float = 0.1
    bias: bool = False  # use bias in linear layers and layernorms


class CausalSelfAttention(nn.Module):
    """Multi-head causal self-attention."""

    def __init__(self, config: GPTConfig):
        super().__init__()
        assert config.n_embd % config.n_head == 0

        # key, query, value projections for all heads in a batch
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd, bias=config.bias)
        # output projection
        self.c_proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)

        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.dropout = config.dropout

        # causal mask
        self.register_buffer(
            "mask",
            torch.tril(torch.ones(config.block_size, config.block_size)).view(
                1, 1, config.block_size, config.block_size
            ),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.size()

        # calculate query, key, values for all heads in batch
        q, k, v = self.c_attn(x).split(self.n_embd, dim=2)
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)

        # causal self-attention using scaled dot product
        att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1)))
        att = att.masked_fill(self.mask[:, :, :T, :T] == 0, float("-inf"))
        att = F.softmax(att, dim=-1)
        att = self.attn_dropout(att)
        y = att @ v

        # reassemble all head outputs
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        y = self.resid_dropout(self.c_proj(y))
        return y


class MLP(nn.Module):
    """Feed-forward network."""

    def __init__(self, config: GPTConfig):
        super().__init__()
        self.c_fc = nn.Linear(config.n_embd, 4 * config.n_embd, bias=config.bias)
        self.gelu = nn.GELU()
        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.c_fc(x)
        x = self.gelu(x)
        x = self.c_proj(x)
        x = self.dropout(x)
        return x


class Block(nn.Module):
    """Transformer block: layernorm -> attention -> layernorm -> mlp."""

    def __init__(self, config: GPTConfig):
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.n_embd, bias=config.bias)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = nn.LayerNorm(config.n_embd, bias=config.bias)
        self.mlp = MLP(config)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x


class GPT(nn.Module):
    """GPT language model."""

    def __init__(self, config: GPTConfig):
        super().__init__()
        self.config = config
        self.timing_enabled = False
        self.last_timing: ForwardTiming | None = None

        self.transformer = nn.ModuleDict(
            dict(
                wte=nn.Embedding(config.vocab_size, config.n_embd),
                wpe=nn.Embedding(config.block_size, config.n_embd),
                drop=nn.Dropout(config.dropout),
                h=nn.ModuleList([Block(config) for _ in range(config.n_layer)]),
                ln_f=nn.LayerNorm(config.n_embd, bias=config.bias),
            )
        )
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)

        # weight tying
        self.transformer.wte.weight = self.lm_head.weight

        # init weights
        self.apply(self._init_weights)
        # apply special scaled init to residual projections
        for pn, p in self.named_parameters():
            if pn.endswith("c_proj.weight"):
                torch.nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * config.n_layer))

        print(f"Model parameters: {self.get_num_params() / 1e6:.2f}M")

    def get_num_params(self, non_embedding: bool = True) -> int:
        """Return the number of parameters in the model."""
        n_params = sum(p.numel() for p in self.parameters())
        if non_embedding:
            n_params -= self.transformer.wpe.weight.numel()
        return n_params

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def _sync_device(self, device: torch.device) -> None:
        """Synchronize device for accurate timing."""
        if device.type == "cuda":
            torch.cuda.synchronize()
        elif device.type == "mps":
            torch.mps.synchronize()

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
        device = idx.device
        B, T = idx.size()
        assert T <= self.config.block_size, f"Sequence length {T} exceeds block size {self.config.block_size}"

        timing = ForwardTiming() if self.timing_enabled else None

        if timing:
            self._sync_device(device)
            t0 = time.perf_counter()

        # Embeddings
        pos = torch.arange(0, T, dtype=torch.long, device=device)
        tok_emb = self.transformer.wte(idx)
        pos_emb = self.transformer.wpe(pos)
        x = self.transformer.drop(tok_emb + pos_emb)

        if timing:
            self._sync_device(device)
            timing.embedding = (time.perf_counter() - t0) * 1000
            t0 = time.perf_counter()

        # Transformer blocks
        for i, block in enumerate(self.transformer.h):
            if timing:
                block_start = time.perf_counter()

            x = block(x)

            if timing:
                self._sync_device(device)
                timing.blocks.append((time.perf_counter() - block_start) * 1000)

        # Final layer norm
        if timing:
            t0 = time.perf_counter()

        x = self.transformer.ln_f(x)

        if timing:
            self._sync_device(device)
            timing.ln_f = (time.perf_counter() - t0) * 1000
            t0 = time.perf_counter()

        # LM head
        if targets is not None:
            logits = self.lm_head(x)

            if timing:
                self._sync_device(device)
                timing.lm_head = (time.perf_counter() - t0) * 1000
                t0 = time.perf_counter()

            # Loss
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-1)

            if timing:
                self._sync_device(device)
                timing.loss = (time.perf_counter() - t0) * 1000
        else:
            # inference: only compute logits for last position
            logits = self.lm_head(x[:, [-1], :])
            loss = None

            if timing:
                self._sync_device(device)
                timing.lm_head = (time.perf_counter() - t0) * 1000

        if timing:
            timing.total = timing.embedding + sum(timing.blocks) + timing.ln_f + timing.lm_head + timing.loss
            self.last_timing = timing

        return logits, loss

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: int | None = None,
    ) -> torch.Tensor:
        """Generate new tokens autoregressively.

        Args:
            idx: Starting token indices of shape (batch_size, seq_len)
            max_new_tokens: Number of tokens to generate
            temperature: Sampling temperature
            top_k: If set, only sample from top k tokens

        Returns:
            Token indices of shape (batch_size, seq_len + max_new_tokens)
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

        return idx
