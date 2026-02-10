"""Tests for CORE metric batched evaluation correctness.

Verifies that the batched evaluation path produces identical results
to the per-example path (evaluate_example).
"""

import pytest
import torch

from smolllm.core_eval import (
    create_batches,
    evaluate_example,
    evaluate_task,
    preprocess_task,
)
from smolllm.model import GPT, GPTConfig
from smolllm.tokenizer import Tokenizer


BLOCK_SIZE = 64


@pytest.fixture
def small_model():
    """Create a small GPT model for testing."""
    config = GPTConfig(
        vocab_size=280,
        block_size=BLOCK_SIZE,
        n_layer=2,
        n_head=2,
        n_embd=32,
        dropout=0.0,
    )
    torch.manual_seed(42)
    model = GPT(config)
    model.eval()
    return model


@pytest.fixture
def tokenizer(sample_corpus):
    """Create a trained tokenizer."""
    tok = Tokenizer()
    tok.train(sample_corpus, vocab_size=280)
    return tok


def make_mc_data(num_examples=5, num_choices=4):
    """Create synthetic multiple choice examples."""
    data = []
    for i in range(num_examples):
        data.append({
            'query': f'Question {i}: What is {i}+1?',
            'choices': [f'Answer {j}' for j in range(num_choices)],
            'gold': i % num_choices,
        })
    return data


def make_schema_data(num_examples=5, num_options=3):
    """Create synthetic schema examples."""
    data = []
    for i in range(num_examples):
        data.append({
            'context_options': [f'Context option {j} for item {i}' for j in range(num_options)],
            'continuation': f'The continuation text for item {i}.',
            'gold': i % num_options,
        })
    return data


def make_lm_data(num_examples=5):
    """Create synthetic language modeling examples."""
    data = []
    for i in range(num_examples):
        data.append({
            'context': f'The quick brown fox number {i}',
            'continuation': f' jumped over the lazy dog.',
        })
    return data


class TestBatchedVsPerExample:
    """Test that batched evaluation matches per-example evaluation exactly."""

    def _run_per_example(self, model, tokenizer, data, device, task_meta, max_seq_len):
        """Run the original per-example evaluation and return list of correctness bools."""
        results = []
        for idx in range(len(data)):
            is_correct = evaluate_example(
                idx, model, tokenizer, data, device, task_meta, max_seq_len
            )
            results.append(is_correct)
        return results

    def _run_batched(self, model, tokenizer, data, device, task_meta, max_seq_len):
        """Run the batched evaluation and return accuracy."""
        return evaluate_task(
            model, tokenizer, data, device, task_meta, max_seq_len,
            eval_batch_size=4,  # Small batch size for testing
        )

    def test_mc_results_match(self, small_model, tokenizer):
        """Multiple choice: batched and per-example should give identical accuracy."""
        device = torch.device("cpu")
        data = make_mc_data(num_examples=8, num_choices=4)
        task_meta = {
            'task_type': 'multiple_choice',
            'num_fewshot': 2,
            'continuation_delimiter': ' ',
        }

        per_example = self._run_per_example(
            small_model, tokenizer, data, device, task_meta, BLOCK_SIZE
        )
        batched_acc = self._run_batched(
            small_model, tokenizer, data, device, task_meta, BLOCK_SIZE
        )

        expected_acc = sum(per_example) / len(per_example)
        assert batched_acc == expected_acc, (
            f"MC accuracy mismatch: batched={batched_acc}, per_example={expected_acc}"
        )

    def test_schema_results_match(self, small_model, tokenizer):
        """Schema: batched and per-example should give identical accuracy."""
        device = torch.device("cpu")
        data = make_schema_data(num_examples=8, num_options=3)
        task_meta = {
            'task_type': 'schema',
            'num_fewshot': 2,
            'continuation_delimiter': ' ',
        }

        per_example = self._run_per_example(
            small_model, tokenizer, data, device, task_meta, BLOCK_SIZE
        )
        batched_acc = self._run_batched(
            small_model, tokenizer, data, device, task_meta, BLOCK_SIZE
        )

        expected_acc = sum(per_example) / len(per_example)
        assert batched_acc == expected_acc, (
            f"Schema accuracy mismatch: batched={batched_acc}, per_example={expected_acc}"
        )

    def test_lm_results_match(self, small_model, tokenizer):
        """Language modeling: batched and per-example should give identical accuracy."""
        device = torch.device("cpu")
        data = make_lm_data(num_examples=8)
        task_meta = {
            'task_type': 'language_modeling',
            'num_fewshot': 2,
            'continuation_delimiter': ' ',
        }

        per_example = self._run_per_example(
            small_model, tokenizer, data, device, task_meta, BLOCK_SIZE
        )
        batched_acc = self._run_batched(
            small_model, tokenizer, data, device, task_meta, BLOCK_SIZE
        )

        expected_acc = sum(per_example) / len(per_example)
        assert batched_acc == expected_acc, (
            f"LM accuracy mismatch: batched={batched_acc}, per_example={expected_acc}"
        )

    def test_mc_zero_fewshot(self, small_model, tokenizer):
        """MC with zero few-shot should also match."""
        device = torch.device("cpu")
        data = make_mc_data(num_examples=6, num_choices=3)
        task_meta = {
            'task_type': 'multiple_choice',
            'num_fewshot': 0,
            'continuation_delimiter': ' ',
        }

        per_example = self._run_per_example(
            small_model, tokenizer, data, device, task_meta, BLOCK_SIZE
        )
        batched_acc = self._run_batched(
            small_model, tokenizer, data, device, task_meta, BLOCK_SIZE
        )

        expected_acc = sum(per_example) / len(per_example)
        assert batched_acc == expected_acc


class TestPreprocessTask:
    """Test the preprocessing step."""

    def test_flat_tokens_count_mc(self, tokenizer):
        """MC preprocessing should produce num_examples * num_choices sequences."""
        data = make_mc_data(num_examples=3, num_choices=4)
        task_meta = {
            'task_type': 'multiple_choice',
            'num_fewshot': 0,
            'continuation_delimiter': ' ',
        }
        meta, flat_tokens, flat_si, flat_ei = preprocess_task(
            tokenizer, data, task_meta, BLOCK_SIZE
        )

        assert len(meta) == 3
        assert len(flat_tokens) == 3 * 4  # 3 examples * 4 choices
        assert len(flat_si) == len(flat_tokens)
        assert len(flat_ei) == len(flat_tokens)

    def test_flat_tokens_count_lm(self, tokenizer):
        """LM preprocessing should produce 1 sequence per example."""
        data = make_lm_data(num_examples=5)
        task_meta = {
            'task_type': 'language_modeling',
            'num_fewshot': 0,
            'continuation_delimiter': ' ',
        }
        meta, flat_tokens, flat_si, flat_ei = preprocess_task(
            tokenizer, data, task_meta, BLOCK_SIZE
        )

        assert len(meta) == 5
        assert len(flat_tokens) == 5  # 1 sequence per LM example

    def test_truncation(self, tokenizer):
        """Sequences longer than max_seq_len should be truncated."""
        data = make_mc_data(num_examples=1, num_choices=2)
        task_meta = {
            'task_type': 'multiple_choice',
            'num_fewshot': 0,
            'continuation_delimiter': ' ',
        }
        max_seq_len = 10  # Very short

        meta, flat_tokens, flat_si, flat_ei = preprocess_task(
            tokenizer, data, task_meta, max_seq_len
        )

        for seq in flat_tokens:
            assert len(seq) <= max_seq_len


class TestCreateBatches:
    """Test batch creation."""

    def test_fixed_batch_shape(self):
        """All batches should have shape (eval_batch_size, block_size)."""
        flat_tokens = [[1, 2, 3], [4, 5], [6, 7, 8, 9], [10]]
        batches, sort_order = create_batches(flat_tokens, block_size=16, eval_batch_size=2)

        for batch in batches:
            assert batch.shape == (2, 16)

    def test_sort_order_mapping(self):
        """sort_order should map back to original indices."""
        flat_tokens = [[1, 2, 3], [4, 5], [6, 7, 8, 9], [10]]
        batches, sort_order = create_batches(flat_tokens, block_size=16, eval_batch_size=2)

        assert set(sort_order) == {0, 1, 2, 3}
        assert len(sort_order) == 4

    def test_empty_input(self):
        """Empty input should return empty batches."""
        batches, sort_order = create_batches([], block_size=16, eval_batch_size=4)
        assert batches == []
        assert sort_order == []

    def test_padding_content(self):
        """Sequences should be right-padded with 0s."""
        flat_tokens = [[1, 2, 3]]
        batches, sort_order = create_batches(flat_tokens, block_size=8, eval_batch_size=1)

        assert batches[0][0, 0] == 1
        assert batches[0][0, 1] == 2
        assert batches[0][0, 2] == 3
        assert batches[0][0, 3] == 0  # padding
