"""Shared fixtures for tokenizer tests."""

import pytest


@pytest.fixture
def sample_corpus() -> str:
    """A sample corpus for testing tokenizer training."""
    return "hello world hello world hello"


@pytest.fixture
def unicode_corpus() -> str:
    """A corpus with Unicode characters."""
    return "café naïve résumé café naïve"


@pytest.fixture
def mixed_corpus() -> str:
    """A corpus with mixed content: words, numbers, punctuation."""
    return "The quick brown fox jumps over 123 lazy dogs! Hello, world."
