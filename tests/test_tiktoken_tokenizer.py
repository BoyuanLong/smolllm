"""Tests for the TiktokenTokenizer wrapper class."""

import json

import pytest

from smolllm.tokenizer import SPECIAL_TOKENS, TiktokenTokenizer


# Use a corpus with enough repetition for BPE to learn meaningful merges
CORPUS = "hello world " * 200 + "the quick brown fox jumps over the lazy dog " * 100


class TestTiktokenTokenizerTraining:
    """Tests for TiktokenTokenizer training."""

    def test_train_and_encode_decode_roundtrip(self):
        """Train on corpus, encode text, decode back, verify match."""
        tok = TiktokenTokenizer()
        tok.train(CORPUS, vocab_size=300)

        text = "hello world"
        assert tok.decode(tok.encode(text)) == text

    def test_train_with_iterator(self):
        """Train should accept an iterator of strings."""
        tok = TiktokenTokenizer()
        texts = ["hello world hello world"] * 100
        tok.train(iter(texts), vocab_size=300)

        assert tok.decode(tok.encode("hello world")) == "hello world"

    def test_vocab_size_inclusive(self):
        """vocab_size should include special tokens (total = requested)."""
        tok = TiktokenTokenizer()
        tok.train(CORPUS, vocab_size=300)

        assert tok.vocab_size == 300

        # Base vocab (256 bytes + merges) + specials = 300
        num_special = len(SPECIAL_TOKENS)
        base_vocab_size = 300 - num_special
        assert len(tok._base.vocab) <= base_vocab_size


class TestTiktokenTokenizerSpecialTokens:
    """Tests for special token handling."""

    def test_special_tokens_encode_decode(self):
        """Each special token should encode to a single ID and decode back."""
        tok = TiktokenTokenizer()
        tok.train(CORPUS, vocab_size=300)

        for token_str in SPECIAL_TOKENS:
            ids = tok.encode(token_str)
            assert len(ids) == 1, f"{token_str} encoded to {len(ids)} tokens, expected 1"
            assert tok.decode(ids) == token_str

    def test_special_token_ids_at_top(self):
        """Special token IDs should be at the top of the vocab range."""
        tok = TiktokenTokenizer()
        tok.train(CORPUS, vocab_size=300)

        num_special = len(SPECIAL_TOKENS)
        expected_start = 300 - num_special

        for i, token_str in enumerate(SPECIAL_TOKENS):
            assert tok.special_tokens[token_str] == expected_start + i

    def test_encode_ordinary_ignores_specials(self):
        """encode_ordinary should treat special token strings as regular text."""
        tok = TiktokenTokenizer()
        tok.train(CORPUS, vocab_size=300)

        # encode_ordinary should NOT produce a single special token ID
        ids = tok.encode_ordinary("<|bos|>")
        # It should be multiple tokens (the bytes of the literal string)
        assert len(ids) > 1

    def test_special_tokens_in_context(self):
        """Special tokens embedded in text should encode correctly."""
        tok = TiktokenTokenizer()
        tok.train(CORPUS, vocab_size=300)

        text = "<|bos|>hello world<|user_end|>"
        ids = tok.encode(text)
        assert tok.decode(ids) == text

        # First and last tokens should be the special token IDs
        assert ids[0] == tok.special_tokens["<|bos|>"]
        assert ids[-1] == tok.special_tokens["<|user_end|>"]

    def test_eos_token_exists(self):
        """EOS token should exist in special tokens."""
        tok = TiktokenTokenizer()
        tok.train(CORPUS, vocab_size=300)

        # Verify EOS token is defined
        assert "<|eos|>" in tok.special_tokens
        assert "<|eos|>" in SPECIAL_TOKENS

        # Verify EOS token encodes/decodes correctly
        eos_id = tok.special_tokens["<|eos|>"]
        assert tok.encode("<|eos|>") == [eos_id]
        assert tok.decode([eos_id]) == "<|eos|>"


class TestTiktokenTokenizerEncode:
    """Tests for encoding methods."""

    def test_encode_batch(self):
        """Batch encoding should match individual encode_ordinary calls."""
        tok = TiktokenTokenizer()
        tok.train(CORPUS, vocab_size=300)

        texts = ["hello world", "the quick brown fox", "hello"]
        batch_result = tok.encode_batch(texts)
        individual_results = [tok.encode_ordinary(t) for t in texts]

        assert batch_result == individual_results

    def test_encode_ordinary_batch(self):
        """encode_ordinary_batch should match individual encode_ordinary calls."""
        tok = TiktokenTokenizer()
        tok.train(CORPUS, vocab_size=300)

        texts = ["hello world", "the quick brown fox", "hello", "café naïve"]
        batch_result = tok.encode_ordinary_batch(texts)
        individual_results = [tok.encode_ordinary(t) for t in texts]

        assert batch_result == individual_results

    def test_encode_empty_string(self):
        """Encoding empty string should return empty list."""
        tok = TiktokenTokenizer()
        tok.train(CORPUS, vocab_size=300)

        assert tok.encode("") == []

    def test_encode_unicode(self):
        """Encoding Unicode text should roundtrip correctly."""
        tok = TiktokenTokenizer()
        tok.train(CORPUS, vocab_size=300)

        text = "café naïve"
        assert tok.decode(tok.encode(text)) == text


class TestTiktokenTokenizerSaveLoad:
    """Tests for save/load functionality."""

    def test_save_load_roundtrip(self, tmp_path):
        """Saved and loaded tokenizer should produce identical results."""
        tok = TiktokenTokenizer()
        tok.train(CORPUS, vocab_size=300)

        path = str(tmp_path / "tokenizer.json")
        tok.save(path)

        tok2 = TiktokenTokenizer.load(path)

        # Same vocab size and special tokens
        assert tok2.vocab_size == tok.vocab_size
        assert tok2.special_tokens == tok.special_tokens

        # Same encode/decode behavior
        texts = ["hello world", "<|bos|>test<|user_end|>", "the quick brown fox"]
        for text in texts:
            assert tok2.encode(text) == tok.encode(text)
            assert tok2.decode(tok.encode(text)) == text

    def test_save_format(self, tmp_path):
        """Saved JSON should contain expected keys."""
        tok = TiktokenTokenizer()
        tok.train(CORPUS, vocab_size=300)

        path = str(tmp_path / "tokenizer.json")
        tok.save(path)

        with open(path) as f:
            data = json.load(f)

        assert "merges" in data
        assert "vocab_size" in data
        assert "special_tokens" in data
        assert "token_lengths" in data
        assert data["vocab_size"] == 300

    def test_load_preserves_special_tokens(self, tmp_path):
        """Loaded tokenizer should handle special tokens correctly."""
        tok = TiktokenTokenizer()
        tok.train(CORPUS, vocab_size=300)

        path = str(tmp_path / "tokenizer.json")
        tok.save(path)

        tok2 = TiktokenTokenizer.load(path)

        for token_str in SPECIAL_TOKENS:
            ids = tok2.encode(token_str)
            assert len(ids) == 1
            assert tok2.decode(ids) == token_str


class TestTiktokenTokenizerTokenLengths:
    """Tests for token length computation."""

    def test_get_token_lengths(self):
        """Token lengths should be correct for base, merged, and special tokens."""
        tok = TiktokenTokenizer()
        tok.train(CORPUS, vocab_size=300)

        lengths = tok.get_token_lengths()

        assert len(lengths) == 300

        # Base byte tokens have length 1
        for i in range(256):
            assert lengths[i] == 1

        # Merged tokens have length >= 2
        for token_id in range(256, len(tok._base.vocab)):
            assert lengths[token_id] >= 2

        # Special tokens have the byte length of their string representation
        for token_str, token_id in tok.special_tokens.items():
            assert lengths[token_id] == len(token_str.encode("utf-8"))

    def test_get_token_lengths_tensor(self):
        """get_token_lengths_tensor should return a properly shaped tensor."""
        import torch

        tok = TiktokenTokenizer()
        tok.train(CORPUS, vocab_size=300)

        tensor = tok.get_token_lengths_tensor()

        assert isinstance(tensor, torch.Tensor)
        assert tensor.shape == (300,)
        assert tensor.dtype == torch.float32

    def test_get_token_lengths_tensor_device(self):
        """get_token_lengths_tensor should respect device argument."""
        import torch

        tok = TiktokenTokenizer()
        tok.train(CORPUS, vocab_size=300)

        tensor = tok.get_token_lengths_tensor(device="cpu")
        assert tensor.device == torch.device("cpu")
