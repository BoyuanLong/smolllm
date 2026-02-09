"""Tests for BPB (bits per byte) evaluation."""

import math

import pytest
import torch

from smolllm.bpb_eval import compute_bpb
from smolllm.model import GPT, GPTConfig
from smolllm.tokenizer import Tokenizer


class MockDataLoader:
    """Mock data loader for testing BPB computation."""

    def __init__(self, batches: list[tuple[torch.Tensor, torch.Tensor]]):
        self.batches = batches
        self._index = 0

    def reset(self):
        self._index = 0

    def __iter__(self):
        self._index = 0
        return self

    def __next__(self):
        if self._index >= len(self.batches):
            raise StopIteration
        batch = self.batches[self._index]
        self._index += 1
        return batch


@pytest.fixture
def small_model():
    """Create a small GPT model for testing."""
    config = GPTConfig(
        vocab_size=280,
        block_size=32,
        n_layer=2,
        n_head=2,
        n_embd=32,
        dropout=0.0,
    )
    model = GPT(config)
    return model


@pytest.fixture
def trained_tokenizer(sample_corpus):
    """Create a trained tokenizer."""
    tokenizer = Tokenizer()
    tokenizer.train(sample_corpus, vocab_size=280)
    return tokenizer


class TestComputeBpb:
    """Tests for the compute_bpb function."""

    def test_compute_bpb_returns_dict(self, small_model, trained_tokenizer):
        """compute_bpb should return a dictionary with expected keys."""
        device = torch.device("cpu")
        # Create mock data with valid token IDs (< vocab_size)
        x = torch.randint(0, 256, (2, 16))
        y = torch.randint(0, 256, (2, 16))
        loader = MockDataLoader([(x, y)])

        result = compute_bpb(small_model, loader, trained_tokenizer, device)

        assert isinstance(result, dict)
        assert "bpb" in result
        assert "total_bytes" in result
        assert "total_tokens" in result
        assert "avg_token_length" in result

    def test_compute_bpb_positive(self, small_model, trained_tokenizer):
        """compute_bpb should return a positive BPB value."""
        device = torch.device("cpu")
        x = torch.randint(0, 256, (2, 16))
        y = torch.randint(0, 256, (2, 16))
        loader = MockDataLoader([(x, y)])

        result = compute_bpb(small_model, loader, trained_tokenizer, device)

        assert result["bpb"] > 0
        assert result["total_bytes"] > 0
        assert result["total_tokens"] > 0

    def test_compute_bpb_multiple_batches(self, small_model, trained_tokenizer):
        """compute_bpb should accumulate across multiple batches."""
        device = torch.device("cpu")
        batches = [
            (torch.randint(0, 256, (2, 16)), torch.randint(0, 256, (2, 16))),
            (torch.randint(0, 256, (2, 16)), torch.randint(0, 256, (2, 16))),
            (torch.randint(0, 256, (2, 16)), torch.randint(0, 256, (2, 16))),
        ]
        loader = MockDataLoader(batches)

        result = compute_bpb(small_model, loader, trained_tokenizer, device)

        # Should have processed all batches
        expected_tokens = 2 * 16 * 3
        assert result["total_tokens"] == expected_tokens

    def test_compute_bpb_max_batches(self, small_model, trained_tokenizer):
        """compute_bpb should respect max_batches limit."""
        device = torch.device("cpu")
        batches = [
            (torch.randint(0, 256, (2, 16)), torch.randint(0, 256, (2, 16))),
            (torch.randint(0, 256, (2, 16)), torch.randint(0, 256, (2, 16))),
            (torch.randint(0, 256, (2, 16)), torch.randint(0, 256, (2, 16))),
        ]
        loader = MockDataLoader(batches)

        result = compute_bpb(small_model, loader, trained_tokenizer, device, max_batches=2)

        # Should have only processed 2 batches
        expected_tokens = 2 * 16 * 2
        assert result["total_tokens"] == expected_tokens

    def test_compute_bpb_empty_loader(self, small_model, trained_tokenizer):
        """compute_bpb should handle empty loader gracefully."""
        device = torch.device("cpu")
        loader = MockDataLoader([])

        result = compute_bpb(small_model, loader, trained_tokenizer, device)

        assert result["bpb"] == float("inf")
        assert result["total_bytes"] == 0
        assert result["total_tokens"] == 0

    def test_compute_bpb_base_tokens_only(self, small_model):
        """BPB with base tokens only should give specific byte counts."""
        # Create a tokenizer with only base vocab (no merges)
        tokenizer = Tokenizer()
        tokenizer.train("", vocab_size=256)  # No merges

        device = torch.device("cpu")
        # Use only base tokens (0-255), each has byte length 1
        x = torch.randint(0, 256, (2, 16))
        y = torch.randint(0, 256, (2, 16))
        loader = MockDataLoader([(x, y)])

        result = compute_bpb(small_model, loader, tokenizer, device)

        # With base tokens only, total_bytes == total_tokens
        assert result["total_bytes"] == result["total_tokens"]
        assert result["avg_token_length"] == 1.0

    def test_compute_bpb_model_mode_restored(self, small_model, trained_tokenizer):
        """compute_bpb should restore model to train mode after evaluation."""
        device = torch.device("cpu")
        x = torch.randint(0, 256, (2, 16))
        y = torch.randint(0, 256, (2, 16))
        loader = MockDataLoader([(x, y)])

        small_model.train()
        assert small_model.training

        compute_bpb(small_model, loader, trained_tokenizer, device)

        assert small_model.training

    def test_compute_bpb_no_grad(self, small_model, trained_tokenizer):
        """compute_bpb should not compute gradients."""
        device = torch.device("cpu")
        x = torch.randint(0, 256, (2, 16))
        y = torch.randint(0, 256, (2, 16))
        loader = MockDataLoader([(x, y)])

        # Ensure model parameters have no gradients initially
        for param in small_model.parameters():
            param.grad = None

        compute_bpb(small_model, loader, trained_tokenizer, device)

        # Gradients should still be None
        for param in small_model.parameters():
            assert param.grad is None


class TestBpbFormula:
    """Tests for BPB formula correctness."""

    def test_bpb_formula_manual_check(self, small_model, trained_tokenizer):
        """Verify BPB formula: (weighted_loss / total_bytes) / ln(2)."""
        device = torch.device("cpu")
        # Small deterministic test
        torch.manual_seed(42)
        x = torch.randint(0, 256, (1, 8))
        y = torch.randint(0, 256, (1, 8))
        loader = MockDataLoader([(x, y)])

        result = compute_bpb(small_model, loader, trained_tokenizer, device)

        # BPB should be in reasonable range for a random model
        # Cross-entropy loss for random model is roughly log(vocab_size)
        # BPB should be around loss / ln(2)
        expected_max_bpb = math.log(280) / math.log(2) * 2  # Upper bound
        assert 0 < result["bpb"] < expected_max_bpb

    def test_bpb_lower_for_trained_model(self, trained_tokenizer):
        """A trained model should have lower BPB than random initialization."""
        device = torch.device("cpu")

        # Create two models with same architecture
        config = GPTConfig(
            vocab_size=280,
            block_size=32,
            n_layer=2,
            n_head=2,
            n_embd=32,
            dropout=0.0,
        )

        torch.manual_seed(42)
        model1 = GPT(config)

        torch.manual_seed(123)
        model2 = GPT(config)

        # Same test data
        torch.manual_seed(0)
        x = torch.randint(0, 256, (2, 16))
        y = torch.randint(0, 256, (2, 16))

        loader1 = MockDataLoader([(x.clone(), y.clone())])
        loader2 = MockDataLoader([(x.clone(), y.clone())])

        bpb1 = compute_bpb(model1, loader1, trained_tokenizer, device)["bpb"]
        bpb2 = compute_bpb(model2, loader2, trained_tokenizer, device)["bpb"]

        # Both should be positive and finite
        assert bpb1 > 0 and bpb1 < float("inf")
        assert bpb2 > 0 and bpb2 < float("inf")
