"""Tests for training speed optimizations."""

from __future__ import annotations

import pytest
import torch

from smolllm.model import GPT, GPTConfig, apply_rotary_emb, precompute_rope_freqs


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_config(**overrides) -> GPTConfig:
    """Create a small GPTConfig for testing."""
    defaults = dict(
        vocab_size=256,
        block_size=32,
        n_layer=2,
        n_head=4,
        n_kv_head=2,
        n_embd=64,
    )
    defaults.update(overrides)
    return GPTConfig(**defaults)


def _make_batch(config: GPTConfig, batch_size: int = 2):
    """Create random input and target tensors."""
    idx = torch.randint(0, config.vocab_size, (batch_size, config.block_size))
    targets = torch.randint(0, config.vocab_size, (batch_size, config.block_size))
    return idx, targets


# ---------------------------------------------------------------------------
# 1. Activation Checkpointing
# ---------------------------------------------------------------------------

class TestActivationCheckpointing:
    def test_gradients_match(self):
        """Verify that activation checkpointing produces the same gradients."""
        torch.manual_seed(42)
        config_ref = _make_config(activation_checkpointing=False)
        model_ref = GPT(config_ref)

        torch.manual_seed(42)
        config_ckpt = _make_config(activation_checkpointing=True)
        model_ckpt = GPT(config_ckpt)

        # Same input
        torch.manual_seed(123)
        idx, targets = _make_batch(config_ref)

        # Forward + backward on reference model
        _, loss_ref = model_ref(idx, targets)
        loss_ref.backward()
        grads_ref = {n: p.grad.clone() for n, p in model_ref.named_parameters() if p.grad is not None}

        # Forward + backward on checkpointed model
        _, loss_ckpt = model_ckpt(idx, targets)
        loss_ckpt.backward()
        grads_ckpt = {n: p.grad.clone() for n, p in model_ckpt.named_parameters() if p.grad is not None}

        # Losses should match
        assert torch.allclose(loss_ref, loss_ckpt, atol=1e-5), \
            f"Loss mismatch: {loss_ref.item()} vs {loss_ckpt.item()}"

        # Gradients should match
        for name in grads_ref:
            assert name in grads_ckpt, f"Missing gradient for {name}"
            assert torch.allclose(grads_ref[name], grads_ckpt[name], atol=1e-5), \
                f"Gradient mismatch for {name}: max diff {(grads_ref[name] - grads_ckpt[name]).abs().max()}"

    def test_forward_output_matches(self):
        """Verify forward outputs match with and without checkpointing."""
        torch.manual_seed(42)
        config_ref = _make_config(activation_checkpointing=False)
        model_ref = GPT(config_ref)

        torch.manual_seed(42)
        config_ckpt = _make_config(activation_checkpointing=True)
        model_ckpt = GPT(config_ckpt)

        idx, _ = _make_batch(config_ref)
        logits_ref, _ = model_ref(idx)
        logits_ckpt, _ = model_ckpt(idx)

        assert torch.allclose(logits_ref, logits_ckpt, atol=1e-5)


# ---------------------------------------------------------------------------
# 2. 8-bit AdamW
# ---------------------------------------------------------------------------

class TestEightBitAdamW:
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
    def test_loss_decreases(self):
        """Verify that training with 8-bit AdamW decreases loss."""
        import bitsandbytes as bnb

        device = torch.device("cuda")
        config = _make_config()
        model = GPT(config).to(device)

        optimizer = bnb.optim.AdamW8bit(model.parameters(), lr=1e-3, betas=(0.9, 0.95))

        torch.manual_seed(42)
        idx, targets = _make_batch(config, batch_size=4)
        idx, targets = idx.to(device), targets.to(device)

        losses = []
        for _ in range(5):
            optimizer.zero_grad()
            _, loss = model(idx, targets)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())

        # Loss should decrease over 5 steps
        assert losses[-1] < losses[0], \
            f"Loss did not decrease: {losses[0]:.4f} -> {losses[-1]:.4f}"


# ---------------------------------------------------------------------------
# 3. FlexAttention
# ---------------------------------------------------------------------------

class TestFlexAttention:
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
    def test_output_matches_sdpa(self):
        """Verify FlexAttention output matches SDPA within tolerance."""
        try:
            from torch.nn.attention.flex_attention import flex_attention, create_block_mask
        except ImportError:
            pytest.skip("FlexAttention not available in this PyTorch version")

        device = torch.device("cuda")

        torch.manual_seed(42)
        config_sdpa = _make_config(use_flex_attention=False)
        model_sdpa = GPT(config_sdpa).to(device)

        torch.manual_seed(42)
        config_flex = _make_config(use_flex_attention=True)
        model_flex = GPT(config_flex).to(device)

        torch.manual_seed(123)
        idx, targets = _make_batch(config_sdpa)
        idx, targets = idx.to(device), targets.to(device)

        with torch.no_grad():
            logits_sdpa, loss_sdpa = model_sdpa(idx, targets)
            logits_flex, loss_flex = model_flex(idx, targets)

        assert torch.allclose(logits_sdpa, logits_flex, atol=1e-4), \
            f"Logits max diff: {(logits_sdpa - logits_flex).abs().max()}"
        assert torch.allclose(loss_sdpa, loss_flex, atol=1e-4), \
            f"Loss mismatch: {loss_sdpa.item()} vs {loss_flex.item()}"


# ---------------------------------------------------------------------------
# 4. Fused RoPE (Triton)
# ---------------------------------------------------------------------------

class TestFusedRoPE:
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
    def test_forward_matches_reference(self):
        """Verify fused RoPE forward matches reference implementation."""
        from smolllm.triton_kernels import fused_apply_rotary_emb

        device = torch.device("cuda")
        B, n_head, T, head_dim = 2, 4, 16, 64
        half_dim = head_dim // 2

        torch.manual_seed(42)
        q = torch.randn(B, n_head, T, head_dim, device=device)
        k = torch.randn(B, n_head, T, head_dim, device=device)

        cos, sin = precompute_rope_freqs(head_dim, T)
        cos, sin = cos.to(device), sin.to(device)

        # Reference
        q_ref, k_ref = apply_rotary_emb(q, k, cos, sin)

        # Fused
        q_fused, k_fused = fused_apply_rotary_emb(q, k, cos, sin)

        assert torch.allclose(q_ref, q_fused.to(q_ref.dtype), atol=1e-4), \
            f"Q max diff: {(q_ref - q_fused.to(q_ref.dtype)).abs().max()}"
        assert torch.allclose(k_ref, k_fused.to(k_ref.dtype), atol=1e-4), \
            f"K max diff: {(k_ref - k_fused.to(k_ref.dtype)).abs().max()}"

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
    def test_backward_matches_reference(self):
        """Verify fused RoPE backward matches reference implementation."""
        from smolllm.triton_kernels import fused_apply_rotary_emb

        device = torch.device("cuda")
        B, n_head, T, head_dim = 2, 4, 16, 64

        torch.manual_seed(42)
        q = torch.randn(B, n_head, T, head_dim, device=device, requires_grad=True)
        k = torch.randn(B, n_head, T, head_dim, device=device, requires_grad=True)
        q_fused = q.detach().clone().requires_grad_(True)
        k_fused = k.detach().clone().requires_grad_(True)

        cos, sin = precompute_rope_freqs(head_dim, T)
        cos, sin = cos.to(device), sin.to(device)

        # Reference forward + backward
        q_out_ref, k_out_ref = apply_rotary_emb(q, k, cos, sin)
        loss_ref = (q_out_ref.sum() + k_out_ref.sum())
        loss_ref.backward()

        # Fused forward + backward
        q_out_fused, k_out_fused = fused_apply_rotary_emb(q_fused, k_fused, cos, sin)
        loss_fused = (q_out_fused.sum() + k_out_fused.sum())
        loss_fused.backward()

        assert torch.allclose(q.grad, q_fused.grad, atol=1e-4), \
            f"Q grad max diff: {(q.grad - q_fused.grad).abs().max()}"
        assert torch.allclose(k.grad, k_fused.grad, atol=1e-4), \
            f"K grad max diff: {(k.grad - k_fused.grad).abs().max()}"

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
    def test_different_shapes(self):
        """Test fused RoPE with various shapes."""
        from smolllm.triton_kernels import fused_apply_rotary_emb

        device = torch.device("cuda")
        shapes = [
            (1, 1, 8, 32),
            (4, 8, 32, 64),
            (2, 6, 16, 128),
        ]

        for B, n_head, T, head_dim in shapes:
            torch.manual_seed(42)
            q = torch.randn(B, n_head, T, head_dim, device=device)
            k = torch.randn(B, n_head, T, head_dim, device=device)

            cos, sin = precompute_rope_freqs(head_dim, T)
            cos, sin = cos.to(device), sin.to(device)

            q_ref, k_ref = apply_rotary_emb(q, k, cos, sin)
            q_fused, k_fused = fused_apply_rotary_emb(q, k, cos, sin)

            assert torch.allclose(q_ref, q_fused.to(q_ref.dtype), atol=1e-4), \
                f"Shape {(B, n_head, T, head_dim)}: Q max diff {(q_ref - q_fused.to(q_ref.dtype)).abs().max()}"
