"""Tests for StabilityMonitor training stability monitoring."""

import logging
import math

import pytest
import torch

from smolllm.model import GPT, GPTConfig
from smolllm.train import StabilityMonitor, TrainConfig


BLOCK_SIZE = 64


@pytest.fixture
def small_model():
    """Create a small GPT model for testing."""
    config = GPTConfig(
        vocab_size=280,
        block_size=BLOCK_SIZE,
        n_layer=2,
        n_head=2,
        n_embd=64,
    )
    model = GPT(config)
    model.train()
    return model


@pytest.fixture
def train_config():
    return TrainConfig(loss_spike_threshold=2.0, nan_abort=True)


@pytest.fixture
def monitor(small_model, train_config):
    logger = logging.getLogger("test_stability")
    return StabilityMonitor(small_model, train_config, logger)


class TestGQA:
    """Test Grouped Query Attention support."""

    def test_gqa_forward_backward(self):
        """GQA model (n_kv_head < n_head) should run forward and backward."""
        config = GPTConfig(
            vocab_size=280,
            block_size=BLOCK_SIZE,
            n_layer=2,
            n_head=4,
            n_kv_head=2,
            n_embd=64,
        )
        model = GPT(config)
        model.train()

        x = torch.randint(0, 280, (2, BLOCK_SIZE))
        y = torch.randint(0, 280, (2, BLOCK_SIZE))
        _, loss = model(x, y)
        loss.backward()

        # Verify gradients exist
        for name, param in model.named_parameters():
            if param.requires_grad:
                assert param.grad is not None, f"{name} has no gradient"

    def test_gqa_fewer_params(self):
        """GQA model should have fewer parameters than MHA with the same n_head."""
        base = dict(vocab_size=280, block_size=BLOCK_SIZE, n_layer=2, n_embd=64, n_head=4)
        mha_model = GPT(GPTConfig(**base))
        gqa_model = GPT(GPTConfig(**base, n_kv_head=2))

        mha_params = mha_model.get_num_params()
        gqa_params = gqa_model.get_num_params()
        assert gqa_params < mha_params, f"GQA ({gqa_params}) should have fewer params than MHA ({mha_params})"

    def test_mha_default(self):
        """n_kv_head=None should behave as standard MHA (same param count as n_kv_head=n_head)."""
        base = dict(vocab_size=280, block_size=BLOCK_SIZE, n_layer=2, n_embd=64, n_head=4)
        mha_none = GPT(GPTConfig(**base, n_kv_head=None))
        mha_explicit = GPT(GPTConfig(**base, n_kv_head=4))

        assert mha_none.get_num_params() == mha_explicit.get_num_params()

    def test_train_config_derives_n_kv_head(self):
        """TrainConfig should derive n_kv_head from n_head // kv_ratio."""
        config = TrainConfig(n_layer=4, aspect_ratio=64, head_dim=64, kv_ratio=2)
        assert config.n_head == 4
        assert config.n_kv_head == 2

    def test_train_config_kv_ratio_1_is_mha(self):
        """kv_ratio=1 should give n_kv_head == n_head (MHA)."""
        config = TrainConfig(n_layer=4, aspect_ratio=64, head_dim=64, kv_ratio=1)
        assert config.n_kv_head == config.n_head


class TestParamGroups:
    """Test parameter group construction."""

    def test_has_block_groups(self, monitor):
        """Should have block_0 and block_1 for a 2-layer model."""
        assert "block_0" in monitor.param_groups
        assert "block_1" in monitor.param_groups

    def test_has_embedding_group(self, monitor):
        """Should have an embedding group."""
        assert "embedding" in monitor.param_groups

    def test_no_ln_f_group(self, monitor):
        """ln_f uses F.rms_norm with no learnable params, so no ln_f group."""
        assert "ln_f" not in monitor.param_groups

    def test_all_params_assigned(self, small_model, monitor):
        """Every trainable param should be in exactly one group."""
        grouped_names = set()
        for params in monitor.param_groups.values():
            for name, _ in params:
                grouped_names.add(name)
        model_names = {n for n, p in small_model.named_parameters() if p.requires_grad}
        assert grouped_names == model_names


class TestNaNDetection:
    """Test NaN/Inf detection."""

    def test_nan_loss(self, monitor):
        assert monitor.check_nan(float("nan"), 1.0, 0) is True

    def test_inf_loss(self, monitor):
        assert monitor.check_nan(float("inf"), 1.0, 0) is True

    def test_nan_grad_norm(self, monitor):
        assert monitor.check_nan(1.0, float("nan"), 0) is True

    def test_inf_grad_norm(self, monitor):
        assert monitor.check_nan(1.0, float("inf"), 0) is True

    def test_normal_values(self, monitor):
        assert monitor.check_nan(2.5, 0.8, 0) is False

    def test_tensor_grad_norm(self, monitor):
        """Should handle torch.Tensor grad_norm values."""
        assert monitor.check_nan(1.0, torch.tensor(0.5), 0) is False
        assert monitor.check_nan(1.0, torch.tensor(float("nan")), 0) is True


class TestLossSpikeDetection:
    """Test loss spike detection."""

    def test_spike_above_threshold(self, monitor):
        # loss=6.0, avg=2.0 -> ratio=3.0 > threshold=2.0
        assert monitor.check_loss_spike(6.0, 2.0, 100) is True

    def test_no_spike_below_threshold(self, monitor):
        # loss=3.0, avg=2.0 -> ratio=1.5 < threshold=2.0
        assert monitor.check_loss_spike(3.0, 2.0, 100) is False

    def test_no_spike_at_threshold(self, monitor):
        # loss=4.0, avg=2.0 -> ratio=2.0 == threshold=2.0, not strictly above
        assert monitor.check_loss_spike(4.0, 2.0, 100) is False

    def test_zero_avg_no_spike(self, monitor):
        # Should handle zero average gracefully
        assert monitor.check_loss_spike(5.0, 0.0, 100) is False

    def test_custom_threshold(self, small_model):
        config = TrainConfig(loss_spike_threshold=3.0)
        logger = logging.getLogger("test")
        mon = StabilityMonitor(small_model, config, logger)
        # ratio=2.5 < threshold=3.0
        assert mon.check_loss_spike(5.0, 2.0, 0) is False
        # ratio=3.5 > threshold=3.0
        assert mon.check_loss_spike(7.0, 2.0, 0) is True


class TestComputeMetrics:
    """Test per-layer metric computation."""

    def test_returns_expected_structure(self, small_model, monitor):
        """compute_metrics should return dict with grad_norm, weight_norm, update_ratio per group."""
        # Do a forward+backward to populate gradients
        x = torch.randint(0, 280, (2, BLOCK_SIZE))
        y = torch.randint(0, 280, (2, BLOCK_SIZE))
        _, loss = small_model(x, y)
        loss.backward()

        metrics = monitor.compute_metrics(lr=1e-3)

        for group in monitor.param_groups:
            assert group in metrics
            assert "grad_norm" in metrics[group]
            assert "weight_norm" in metrics[group]
            assert "update_ratio" in metrics[group]

    def test_grad_norms_positive_after_backward(self, small_model, monitor):
        """After backward, grad norms should be positive."""
        x = torch.randint(0, 280, (2, BLOCK_SIZE))
        y = torch.randint(0, 280, (2, BLOCK_SIZE))
        _, loss = small_model(x, y)
        loss.backward()

        metrics = monitor.compute_metrics(lr=1e-3)

        for group, vals in metrics.items():
            assert vals["grad_norm"] > 0, f"{group} grad_norm should be > 0"
            assert vals["weight_norm"] > 0, f"{group} weight_norm should be > 0"
            assert vals["update_ratio"] > 0, f"{group} update_ratio should be > 0"

    def test_update_ratio_scales_with_lr(self, small_model, monitor):
        """Update ratio should scale linearly with lr."""
        x = torch.randint(0, 280, (2, BLOCK_SIZE))
        y = torch.randint(0, 280, (2, BLOCK_SIZE))
        _, loss = small_model(x, y)
        loss.backward()

        m1 = monitor.compute_metrics(lr=1e-3)
        m2 = monitor.compute_metrics(lr=2e-3)

        for group in monitor.param_groups:
            ratio = m2[group]["update_ratio"] / m1[group]["update_ratio"]
            assert abs(ratio - 2.0) < 0.01, f"{group}: expected ratio ~2.0, got {ratio}"


class TestFormatSummary:
    """Test format_summary output."""

    def test_format_contains_grad_norm(self, small_model, monitor):
        x = torch.randint(0, 280, (2, BLOCK_SIZE))
        y = torch.randint(0, 280, (2, BLOCK_SIZE))
        _, loss = small_model(x, y)
        loss.backward()

        metrics = monitor.compute_metrics(lr=1e-3)
        summary = monitor.format_summary(metrics)

        assert "grad_norm" in summary
        assert "update_ratio" in summary


class TestWandbMetrics:
    """Test W&B metric key format."""

    def test_key_format(self, small_model, monitor):
        x = torch.randint(0, 280, (2, BLOCK_SIZE))
        y = torch.randint(0, 280, (2, BLOCK_SIZE))
        _, loss = small_model(x, y)
        loss.backward()

        metrics = monitor.compute_metrics(lr=1e-3)
        wb = monitor.get_wandb_metrics(metrics)

        # Should have keys like stability/grad_norm/block_0
        assert "stability/grad_norm/block_0" in wb
        assert "stability/weight_norm/block_0" in wb
        assert "stability/update_ratio/block_0" in wb
        assert "stability/grad_norm/block_1" in wb

    def test_values_are_floats(self, small_model, monitor):
        x = torch.randint(0, 280, (2, BLOCK_SIZE))
        y = torch.randint(0, 280, (2, BLOCK_SIZE))
        _, loss = small_model(x, y)
        loss.backward()

        metrics = monitor.compute_metrics(lr=1e-3)
        wb = monitor.get_wandb_metrics(metrics)

        for key, val in wb.items():
            assert isinstance(val, float), f"{key} should be float, got {type(val)}"
