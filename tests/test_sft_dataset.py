"""Tests for SFT dataset implementations."""

import json
import tempfile
from pathlib import Path

import pytest
import torch

from smolllm.sft_dataset import (
    CustomJSON,
    SimpleSpelling,
    SpellingBee,
    TaskMixture,
    format_conversation,
)
from smolllm.tokenizer import TiktokenTokenizer


def test_simple_spelling():
    """Test SimpleSpelling dataset."""
    dataset = SimpleSpelling(size=100, split="train", seed=42)

    # Check length
    assert len(dataset) == 100

    # Check examples
    examples = list(dataset)
    assert len(examples) == 100

    # Check format
    for example in examples[:5]:
        assert "messages" in example
        assert len(example["messages"]) == 2
        assert example["messages"][0]["role"] == "user"
        assert example["messages"][1]["role"] == "assistant"
        assert "Spell the word" in example["messages"][0]["content"]

    # Check deterministic with same seed
    dataset2 = SimpleSpelling(size=100, split="train", seed=42)
    examples2 = list(dataset2)
    assert examples[0] == examples2[0]


def test_spelling_bee():
    """Test SpellingBee dataset."""
    dataset = SpellingBee(size=50, split="train", seed=43)

    assert len(dataset) == 50

    examples = list(dataset)
    for example in examples[:5]:
        assert "messages" in example
        user_msg = example["messages"][0]["content"]
        assistant_msg = example["messages"][1]["content"]

        # Extract character and word from question
        assert "How many" in user_msg
        assert "are in" in user_msg

        # Check answer is a number
        assert assistant_msg.isdigit()


def test_custom_json():
    """Test CustomJSON dataset."""
    # Create a temporary JSONL file
    with tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False) as f:
        data = [
            {"messages": [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello"}]},
            {"messages": [{"role": "user", "content": "Bye"}, {"role": "assistant", "content": "Goodbye"}]},
        ]
        for item in data:
            f.write(json.dumps(item) + "\n")
        temp_path = f.name

    try:
        dataset = CustomJSON(filepath=temp_path)
        assert len(dataset) == 2

        examples = list(dataset)
        assert examples[0]["messages"][0]["content"] == "Hi"
        assert examples[1]["messages"][0]["content"] == "Bye"
    finally:
        Path(temp_path).unlink()


def test_task_mixture():
    """Test TaskMixture combining multiple datasets."""
    dataset1 = SimpleSpelling(size=10, seed=1)
    dataset2 = SpellingBee(size=5, seed=2)

    mixture = TaskMixture([dataset1, dataset2], shuffle=False, seed=42)

    # Should combine both datasets
    assert len(mixture) == 15

    examples = list(mixture)
    assert len(examples) == 15


def test_format_conversation():
    """Test conversation formatting with special tokens."""
    # Create a minimal tokenizer for testing
    class MockTokenizer:
        special_tokens = {
            "<|bos|>": 0,
            "<|user_start|>": 1,
            "<|user_end|>": 2,
            "<|assistant_start|>": 3,
            "<|assistant_end|>": 4,
        }

        def encode(self, text: str) -> list[int]:
            # Simple mock: return character codes
            return [ord(c) for c in text[:10]]  # Limit length for testing

    tokenizer = MockTokenizer()

    messages = [
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": "Hi there"},
    ]

    tokens = format_conversation(messages, tokenizer)

    # Check starts with BOS
    assert tokens[0] == 0  # <|bos|>

    # Check contains role-specific start/end tokens
    assert 1 in tokens  # <|user_start|>
    assert 2 in tokens  # <|user_end|>
    assert 3 in tokens  # <|assistant_start|>
    assert 4 in tokens  # <|assistant_end|>


def test_task_mixture_iteration():
    """Test that TaskMixture iterates through all datasets sequentially."""
    dataset1 = SimpleSpelling(size=10, seed=1)
    dataset2 = SpellingBee(size=5, seed=2)

    mixture = TaskMixture([dataset1, dataset2], shuffle=False)
    examples = list(mixture)

    # Should contain all examples from both datasets
    assert len(examples) == 15

    # First 10 should be spelling, last 5 should be spelling bee
    assert "Spell the word" in examples[0]["messages"][0]["content"]
    assert "How many" in examples[10]["messages"][0]["content"]


def test_simple_spelling_deterministic():
    """Test that same seed produces same examples."""
    ds1 = SimpleSpelling(size=10, split="train", seed=42)
    ds2 = SimpleSpelling(size=10, split="train", seed=42)

    examples1 = list(ds1)
    examples2 = list(ds2)

    assert examples1 == examples2


def test_spelling_bee_valid_counts():
    """Test that SpellingBee produces correct character counts."""
    dataset = SpellingBee(size=20, seed=100)

    for example in list(dataset)[:10]:
        user_msg = example["messages"][0]["content"]
        answer = example["messages"][1]["content"]

        # Parse the question: "How many 'X' are in 'word'?"
        import re
        match = re.search(r"How many '(.)' are in '(\w+)'", user_msg)
        if match:
            char, word = match.groups()
            expected_count = word.lower().count(char.lower())
            actual_count = int(answer)
            assert actual_count == expected_count, f"Count mismatch for '{char}' in '{word}'"
