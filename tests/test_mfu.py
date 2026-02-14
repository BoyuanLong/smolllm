"""Tests for MFU (Model FLOPs Utilization) measurement."""

from __future__ import annotations

from unittest.mock import patch

import pytest

from smolllm.model import GPT, GPTConfig
from smolllm.train import GPU_PEAK_TFLOPS, get_gpu_peak_flops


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
        n_kv_head=4,
        n_embd=64,
    )
    defaults.update(overrides)
    return GPTConfig(**defaults)


# ---------------------------------------------------------------------------
# estimate_flops_per_token tests
# ---------------------------------------------------------------------------

class TestEstimateFlopsPerToken:
    def test_positive(self):
        """FLOPs per token should be positive."""
        config = _make_config()
        model = GPT(config)
        assert model.estimate_flops_per_token() > 0

    def test_matches_formula(self):
        """Should equal 6 * (N - N_emb)."""
        config = _make_config()
        model = GPT(config)
        n_params = model.get_num_params()
        n_emb = config.vocab_size * config.n_embd
        expected = 6 * (n_params - n_emb)
        assert model.estimate_flops_per_token() == expected

    def test_scales_with_depth(self):
        """More layers should mean more FLOPs per token."""
        config_shallow = _make_config(n_layer=2)
        config_deep = _make_config(n_layer=4)
        model_shallow = GPT(config_shallow)
        model_deep = GPT(config_deep)
        assert model_deep.estimate_flops_per_token() > model_shallow.estimate_flops_per_token()

    def test_scales_with_width(self):
        """Wider model should mean more FLOPs per token."""
        config_narrow = _make_config(n_embd=64, n_head=4, n_kv_head=4)
        config_wide = _make_config(n_embd=128, n_head=8, n_kv_head=8)
        model_narrow = GPT(config_narrow)
        model_wide = GPT(config_wide)
        assert model_wide.estimate_flops_per_token() > model_narrow.estimate_flops_per_token()

    def test_gqa_fewer_flops_than_mha(self):
        """GQA (fewer KV heads) should have fewer FLOPs than MHA."""
        config_mha = _make_config(n_embd=128, n_head=8, n_kv_head=8)
        config_gqa = _make_config(n_embd=128, n_head=8, n_kv_head=2)
        model_mha = GPT(config_mha)
        model_gqa = GPT(config_gqa)
        assert model_gqa.estimate_flops_per_token() < model_mha.estimate_flops_per_token()


# ---------------------------------------------------------------------------
# get_gpu_peak_flops tests
# ---------------------------------------------------------------------------

class TestGetGpuPeakFlops:
    def test_a100(self):
        """Should return A100 peak FLOPS."""
        with patch("smolllm.train.torch.cuda.is_available", return_value=True), \
             patch("smolllm.train.torch.cuda.get_device_name", return_value="NVIDIA A100-SXM4-80GB"):
            result = get_gpu_peak_flops()
            assert result == GPU_PEAK_TFLOPS["A100"] * 1e12

    def test_h100(self):
        """Should return H100 peak FLOPS."""
        with patch("smolllm.train.torch.cuda.is_available", return_value=True), \
             patch("smolllm.train.torch.cuda.get_device_name", return_value="NVIDIA H100 80GB HBM3"):
            result = get_gpu_peak_flops()
            assert result == GPU_PEAK_TFLOPS["H100"] * 1e12

    def test_rtx_4090(self):
        """Should return RTX 4090 peak FLOPS."""
        with patch("smolllm.train.torch.cuda.is_available", return_value=True), \
             patch("smolllm.train.torch.cuda.get_device_name", return_value="NVIDIA GeForce RTX 4090"):
            result = get_gpu_peak_flops()
            assert result == GPU_PEAK_TFLOPS["RTX 4090"] * 1e12

    def test_unknown_gpu(self):
        """Should return None for unrecognized GPU."""
        with patch("smolllm.train.torch.cuda.is_available", return_value=True), \
             patch("smolllm.train.torch.cuda.get_device_name", return_value="Some Future GPU 9000"):
            result = get_gpu_peak_flops()
            assert result is None

    def test_no_cuda(self):
        """Should return None when CUDA is not available."""
        with patch("smolllm.train.torch.cuda.is_available", return_value=False):
            result = get_gpu_peak_flops()
            assert result is None

    def test_longest_match(self):
        """Should prefer longest matching key (RTX 4090 over T4)."""
        with patch("smolllm.train.torch.cuda.is_available", return_value=True), \
             patch("smolllm.train.torch.cuda.get_device_name", return_value="NVIDIA GeForce RTX 4090"):
            result = get_gpu_peak_flops()
            # RTX 4090 (len=8) should win over T4 (len=2) even though T4 is a substring
            assert result == GPU_PEAK_TFLOPS["RTX 4090"] * 1e12
