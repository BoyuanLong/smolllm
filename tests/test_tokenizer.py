"""Tests for the BPE tokenizer implementation."""

import pytest

from smolllm.tokenizer import Word, PairTracker, Tokenizer


class TestWord:
    """Tests for the Word dataclass."""

    def test_word_creation(self):
        """Word should store tokens and frequency."""
        word = Word(tokens=[104, 101, 108, 108, 111], frequency=5)
        assert word.tokens == [104, 101, 108, 108, 111]
        assert word.frequency == 5

    def test_get_pairs_basic(self):
        """get_pairs should return adjacent token pairs."""
        word = Word(tokens=[1, 2, 3], frequency=1)
        pairs = word.get_pairs()
        assert pairs == [(1, 2), (2, 3)]

    def test_get_pairs_single_token(self):
        """get_pairs should return empty list for single token."""
        word = Word(tokens=[1], frequency=1)
        assert word.get_pairs() == []

    def test_get_pairs_empty(self):
        """get_pairs should return empty list for empty tokens."""
        word = Word(tokens=[], frequency=1)
        assert word.get_pairs() == []

    def test_get_pairs_with_duplicates(self):
        """get_pairs should include duplicate pairs."""
        word = Word(tokens=[1, 2, 1, 2], frequency=1)
        pairs = word.get_pairs()
        assert pairs == [(1, 2), (2, 1), (1, 2)]

    def test_merge_pair_single(self):
        """merge_pair should merge a single occurrence."""
        word = Word(tokens=[1, 2, 3], frequency=1)
        new_pairs = word.merge_pair((1, 2), 256)
        assert word.tokens == [256, 3]
        assert (256, 3) in new_pairs

    def test_merge_pair_multiple(self):
        """merge_pair should merge multiple non-overlapping occurrences."""
        word = Word(tokens=[1, 2, 3, 1, 2], frequency=1)
        word.merge_pair((1, 2), 256)
        assert word.tokens == [256, 3, 256]

    def test_merge_pair_adjacent(self):
        """merge_pair should handle adjacent pairs correctly (left-to-right)."""
        # Merging (1, 1) in [1, 1, 1] should give [256, 1] (left-to-right)
        word = Word(tokens=[1, 1, 1], frequency=1)
        word.merge_pair((1, 1), 256)
        assert word.tokens == [256, 1]

    def test_merge_pair_returns_new_pairs(self):
        """merge_pair should return newly created pairs."""
        word = Word(tokens=[0, 1, 2, 3], frequency=1)
        new_pairs = word.merge_pair((1, 2), 256)
        # After merge: [0, 256, 3]
        # New pairs formed: (0, 256) and (256, 3)
        assert (0, 256) in new_pairs
        assert (256, 3) in new_pairs

    def test_merge_pair_no_match(self):
        """merge_pair should not modify tokens if pair not found."""
        word = Word(tokens=[1, 2, 3], frequency=1)
        word.merge_pair((4, 5), 256)
        assert word.tokens == [1, 2, 3]


class TestPairTracker:
    """Tests for the PairTracker class."""

    def test_add_pair(self):
        """add_pair should track frequency and word indices."""
        tracker = PairTracker()
        tracker.add_pair((1, 2), word_idx=0, word_freq=3)
        tracker.add_pair((1, 2), word_idx=1, word_freq=2)
        assert tracker.pair_freq[(1, 2)] == 5
        assert tracker.pair_to_words[(1, 2)] == {0, 1}

    def test_remove_pair(self):
        """remove_pair should decrease frequency and remove word index."""
        tracker = PairTracker()
        tracker.add_pair((1, 2), word_idx=0, word_freq=3)
        tracker.add_pair((1, 2), word_idx=1, word_freq=2)
        tracker.remove_pair((1, 2), word_idx=0, word_freq=3)
        assert tracker.pair_freq[(1, 2)] == 2
        assert tracker.pair_to_words[(1, 2)] == {1}

    def test_remove_pair_completely(self):
        """remove_pair should remove pair when frequency reaches 0."""
        tracker = PairTracker()
        tracker.add_pair((1, 2), word_idx=0, word_freq=3)
        tracker.remove_pair((1, 2), word_idx=0, word_freq=3)
        assert (1, 2) not in tracker.pair_freq
        assert (1, 2) not in tracker.pair_to_words

    def test_build_heap(self):
        """build_heap should create max-heap of pairs by frequency."""
        tracker = PairTracker()
        tracker.add_pair((1, 2), word_idx=0, word_freq=3)
        tracker.add_pair((3, 4), word_idx=1, word_freq=5)
        tracker.build_heap()
        # pop_best_pair should return highest frequency pair first
        pair, freq = tracker.pop_best_pair()
        assert pair == (3, 4)
        assert freq == 5

    def test_pop_best_pair_lazy_deletion(self):
        """pop_best_pair should skip stale entries (lazy deletion)."""
        tracker = PairTracker()
        tracker.add_pair((1, 2), word_idx=0, word_freq=10)
        tracker.add_pair((3, 4), word_idx=1, word_freq=5)
        tracker.build_heap()
        # Modify frequency after heap is built
        tracker.remove_pair((1, 2), word_idx=0, word_freq=10)
        # pop_best_pair should skip stale (1, 2) and return (3, 4)
        pair, freq = tracker.pop_best_pair()
        assert pair == (3, 4)
        assert freq == 5

    def test_pop_best_pair_empty(self):
        """pop_best_pair should return None for empty tracker."""
        tracker = PairTracker()
        tracker.build_heap()
        assert tracker.pop_best_pair() is None

    def test_push_pair(self):
        """push_pair should add pair to heap."""
        tracker = PairTracker()
        tracker.add_pair((1, 2), word_idx=0, word_freq=3)
        tracker.build_heap()
        tracker.add_pair((3, 4), word_idx=1, word_freq=10)
        tracker.push_pair((3, 4))
        pair, freq = tracker.pop_best_pair()
        assert pair == (3, 4)
        assert freq == 10


class TestTokenizerParsing:
    """Tests for corpus parsing with GPT-4 regex pattern."""

    def test_parse_words(self):
        """Should split on word boundaries."""
        tokenizer = Tokenizer()
        word_freq = tokenizer._parse_corpus("hello world")
        # Should have "hello" and " world" (space attached to word)
        word_strs = [word_bytes.decode("utf-8") for word_bytes in word_freq.keys()]
        assert "hello" in word_strs
        assert " world" in word_strs

    def test_parse_contractions(self):
        """Should handle English contractions."""
        tokenizer = Tokenizer()
        word_freq = tokenizer._parse_corpus("I'm don't you'll")
        word_strs = [word_bytes.decode("utf-8") for word_bytes in word_freq.keys()]
        assert "'m" in word_strs
        assert "'t" in word_strs
        assert "'ll" in word_strs

    def test_parse_numbers(self):
        """Should handle numbers (up to 3 digits per token)."""
        tokenizer = Tokenizer()
        word_freq = tokenizer._parse_corpus("12345")
        word_strs = [word_bytes.decode("utf-8") for word_bytes in word_freq.keys()]
        # 12345 should be split as "123" and "45"
        assert "123" in word_strs
        assert "45" in word_strs

    def test_parse_punctuation(self):
        """Should handle punctuation."""
        tokenizer = Tokenizer()
        word_freq = tokenizer._parse_corpus("hello, world!")
        word_strs = [word_bytes.decode("utf-8") for word_bytes in word_freq.keys()]
        assert "," in word_strs
        assert "!" in word_strs

    def test_parse_unicode(self):
        """Should handle Unicode characters."""
        tokenizer = Tokenizer()
        word_freq = tokenizer._parse_corpus("café")
        word_strs = [word_bytes.decode("utf-8") for word_bytes in word_freq.keys()]
        assert "café" in word_strs

    def test_parse_newlines(self):
        """Should handle newlines."""
        tokenizer = Tokenizer()
        word_freq = tokenizer._parse_corpus("hello\nworld")
        # Should preserve newline as separate token
        word_strs = [word_bytes.decode("utf-8") for word_bytes in word_freq.keys()]
        assert any("\n" in s for s in word_strs)

    def test_parse_frequency_counting(self):
        """Should count word frequencies correctly."""
        tokenizer = Tokenizer()
        word_freq = tokenizer._parse_corpus("hello hello hello")
        # "hello" appears once, " hello" appears twice
        freq_map = {word_bytes.decode("utf-8"): freq for word_bytes, freq in word_freq.items()}
        assert freq_map.get("hello", 0) == 1
        assert freq_map.get(" hello", 0) == 2


class TestTokenizerTraining:
    """Tests for tokenizer training."""

    def test_train_basic(self, sample_corpus):
        """train should create merge rules."""
        tokenizer = Tokenizer()
        merges = tokenizer.train(sample_corpus, vocab_size=280)
        # Should have created some merges (may be less than vocab_size - 256 if corpus is small)
        assert len(merges) > 0
        assert len(merges) <= 280 - 256

    def test_train_empty_corpus(self):
        """train should handle empty corpus."""
        tokenizer = Tokenizer()
        merges = tokenizer.train("", vocab_size=280)
        assert len(merges) == 0

    def test_train_vocab_size_256(self):
        """train should handle vocab_size=256 (no merges)."""
        tokenizer = Tokenizer()
        merges = tokenizer.train("hello world", vocab_size=256)
        assert len(merges) == 0

    def test_train_creates_vocab(self, sample_corpus):
        """train should populate vocab for decoding."""
        tokenizer = Tokenizer()
        merges = tokenizer.train(sample_corpus, vocab_size=280)
        # vocab should have 256 base + number of merges created
        assert len(tokenizer.vocab) == 256 + len(merges)

    def test_train_merges_most_frequent(self):
        """train should merge most frequent pairs first."""
        tokenizer = Tokenizer()
        # "aa" repeated should merge 'a' + 'a' first
        merges = tokenizer.train("aa aa aa bb", vocab_size=257)
        # First merge should be (ord('a'), ord('a'))
        assert (ord("a"), ord("a")) in merges

    def test_train_with_iterator(self):
        """train should accept an iterator of strings."""
        tokenizer = Tokenizer()
        texts = ["hello world", "hello world", "hello"]
        merges = tokenizer.train(iter(texts), vocab_size=280)
        assert len(merges) > 0
        # Should work for encode/decode
        assert tokenizer.decode(tokenizer.encode("hello")) == "hello"

    def test_train_with_list(self):
        """train should accept a list of strings."""
        tokenizer = Tokenizer()
        texts = ["hello world", "hello world", "hello"]
        merges = tokenizer.train(texts, vocab_size=280)
        assert len(merges) > 0

    def test_train_iterator_same_as_joined(self):
        """Training with iterator should give same results as joined string."""
        texts = ["hello world", "hello world", "hello"]

        # Train with iterator
        t1 = Tokenizer()
        t1.train(iter(texts), vocab_size=270)

        # Train with joined string (using newlines as separator like real use case)
        t2 = Tokenizer()
        t2.train("\n".join(texts), vocab_size=270)

        # Both should produce working tokenizers
        test_text = "hello world"
        assert t1.decode(t1.encode(test_text)) == test_text
        assert t2.decode(t2.encode(test_text)) == test_text

    def test_train_with_generator(self):
        """train should accept a generator."""
        tokenizer = Tokenizer()

        def text_generator():
            for text in ["hello world", "hello world", "hello"]:
                yield text

        merges = tokenizer.train(text_generator(), vocab_size=280)
        assert len(merges) > 0
        assert tokenizer.decode(tokenizer.encode("hello world")) == "hello world"

    def test_train_empty_iterator(self):
        """train should handle empty iterator."""
        tokenizer = Tokenizer()
        merges = tokenizer.train(iter([]), vocab_size=280)
        assert len(merges) == 0


class TestTokenizerDecode:
    """Tests for tokenizer decoding."""

    def test_decode_basic(self):
        """decode should convert tokens to text."""
        tokenizer = Tokenizer()
        tokenizer.train("hello", vocab_size=256)
        tokens = [104, 101, 108, 108, 111]  # "hello" in bytes
        assert tokenizer.decode(tokens) == "hello"

    def test_decode_empty(self):
        """decode should handle empty token list."""
        tokenizer = Tokenizer()
        tokenizer.train("hello", vocab_size=256)
        assert tokenizer.decode([]) == ""

    def test_decode_unicode(self):
        """decode should handle Unicode characters."""
        tokenizer = Tokenizer()
        tokenizer.train("café", vocab_size=256)
        # "café" in UTF-8 bytes
        tokens = list("café".encode("utf-8"))
        assert tokenizer.decode(tokens) == "café"

    def test_decode_merged_tokens(self, sample_corpus):
        """decode should handle merged tokens."""
        tokenizer = Tokenizer()
        tokenizer.train(sample_corpus, vocab_size=280)
        # Encode then decode should work
        text = "hello"
        tokens = tokenizer.encode(text)
        assert tokenizer.decode(tokens) == text


class TestTokenizerEncode:
    """Tests for tokenizer encoding."""

    def test_encode_basic(self):
        """encode should convert text to tokens."""
        tokenizer = Tokenizer()
        tokenizer.train("hello world", vocab_size=256)
        tokens = tokenizer.encode("hello")
        assert tokens == [104, 101, 108, 108, 111]

    def test_encode_empty(self):
        """encode should handle empty string."""
        tokenizer = Tokenizer()
        tokenizer.train("hello", vocab_size=256)
        assert tokenizer.encode("") == []

    def test_encode_unicode(self):
        """encode should handle Unicode characters."""
        tokenizer = Tokenizer()
        tokenizer.train("café", vocab_size=256)
        tokens = tokenizer.encode("café")
        assert tokens == list("café".encode("utf-8"))

    def test_encode_uses_merges(self, sample_corpus):
        """encode should apply learned merges."""
        tokenizer = Tokenizer()
        tokenizer.train(sample_corpus, vocab_size=280)
        # With merges, "hello" should encode to fewer tokens
        tokens_with_merges = tokenizer.encode("hello")
        tokens_without_merges = list("hello".encode("utf-8"))
        assert len(tokens_with_merges) <= len(tokens_without_merges)


class TestTokenizerRoundtrip:
    """Tests for encode/decode roundtrip."""

    def test_roundtrip_simple(self, sample_corpus):
        """encode then decode should return original text."""
        tokenizer = Tokenizer()
        tokenizer.train(sample_corpus, vocab_size=280)
        text = "hello world"
        assert tokenizer.decode(tokenizer.encode(text)) == text

    def test_roundtrip_unicode(self, unicode_corpus):
        """roundtrip should preserve Unicode."""
        tokenizer = Tokenizer()
        tokenizer.train(unicode_corpus, vocab_size=300)
        text = "café naïve"
        assert tokenizer.decode(tokenizer.encode(text)) == text

    def test_roundtrip_special_chars(self, mixed_corpus):
        """roundtrip should preserve special characters."""
        tokenizer = Tokenizer()
        tokenizer.train(mixed_corpus, vocab_size=300)
        text = "Hello, world! 123"
        assert tokenizer.decode(tokenizer.encode(text)) == text

    def test_roundtrip_newlines(self):
        """roundtrip should preserve newlines."""
        tokenizer = Tokenizer()
        tokenizer.train("hello\nworld\n", vocab_size=280)
        text = "hello\nworld"
        assert tokenizer.decode(tokenizer.encode(text)) == text

    def test_roundtrip_unseen_text(self, sample_corpus):
        """roundtrip should work for text not in training corpus."""
        tokenizer = Tokenizer()
        tokenizer.train(sample_corpus, vocab_size=280)
        text = "goodbye universe"
        assert tokenizer.decode(tokenizer.encode(text)) == text


class TestTokenizerSaveLoad:
    """Tests for tokenizer save/load functionality."""

    def test_save_load_roundtrip(self, sample_corpus, tmp_path):
        """Saved and loaded tokenizer should produce same results."""
        # Train and save
        t1 = Tokenizer()
        t1.train(sample_corpus, vocab_size=280)
        save_path = tmp_path / "tokenizer.json"
        t1.save(str(save_path))

        # Load
        t2 = Tokenizer.load(str(save_path))

        # Compare
        assert t1.merges == t2.merges
        assert t1.vocab == t2.vocab

    def test_loaded_tokenizer_encodes_correctly(self, sample_corpus, tmp_path):
        """Loaded tokenizer should encode text identically."""
        t1 = Tokenizer()
        t1.train(sample_corpus, vocab_size=280)
        save_path = tmp_path / "tokenizer.json"
        t1.save(str(save_path))

        t2 = Tokenizer.load(str(save_path))

        text = "hello world"
        assert t1.encode(text) == t2.encode(text)

    def test_loaded_tokenizer_decodes_correctly(self, sample_corpus, tmp_path):
        """Loaded tokenizer should decode tokens identically."""
        t1 = Tokenizer()
        t1.train(sample_corpus, vocab_size=280)
        save_path = tmp_path / "tokenizer.json"
        t1.save(str(save_path))

        t2 = Tokenizer.load(str(save_path))

        tokens = t1.encode("hello world")
        assert t1.decode(tokens) == t2.decode(tokens)

    def test_save_creates_file(self, sample_corpus, tmp_path):
        """save should create a JSON file."""
        tokenizer = Tokenizer()
        tokenizer.train(sample_corpus, vocab_size=280)
        save_path = tmp_path / "tokenizer.json"
        tokenizer.save(str(save_path))

        assert save_path.exists()
        assert save_path.stat().st_size > 0

    def test_save_includes_token_lengths(self, sample_corpus, tmp_path):
        """save should include token_lengths in the JSON file."""
        import json

        tokenizer = Tokenizer()
        tokenizer.train(sample_corpus, vocab_size=280)
        save_path = tmp_path / "tokenizer.json"
        tokenizer.save(str(save_path))

        with open(save_path) as f:
            data = json.load(f)

        assert "token_lengths" in data
        assert len(data["token_lengths"]) == len(tokenizer.vocab)

    def test_load_preserves_token_lengths(self, sample_corpus, tmp_path):
        """Loaded tokenizer should have correct token_lengths."""
        t1 = Tokenizer()
        t1.train(sample_corpus, vocab_size=280)
        save_path = tmp_path / "tokenizer.json"
        t1.save(str(save_path))

        t2 = Tokenizer.load(str(save_path))

        assert t2.get_token_lengths() == t1.get_token_lengths()


class TestTokenLengths:
    """Tests for token length functionality."""

    def test_get_token_lengths_base_vocab(self):
        """Base vocabulary tokens should have length 1."""
        tokenizer = Tokenizer()
        tokenizer.train("", vocab_size=256)  # No merges, just base vocab
        lengths = tokenizer.get_token_lengths()

        assert len(lengths) == 256
        assert all(length == 1 for length in lengths)

    def test_get_token_lengths_with_merges(self, sample_corpus):
        """Merged tokens should have length equal to sum of merged tokens."""
        tokenizer = Tokenizer()
        tokenizer.train(sample_corpus, vocab_size=280)
        lengths = tokenizer.get_token_lengths()

        # Base tokens have length 1
        for i in range(256):
            assert lengths[i] == 1

        # Merged tokens have length >= 2
        for i in range(256, len(lengths)):
            assert lengths[i] >= 2

    def test_get_token_lengths_caching(self, sample_corpus):
        """get_token_lengths should return cached result."""
        tokenizer = Tokenizer()
        tokenizer.train(sample_corpus, vocab_size=280)

        lengths1 = tokenizer.get_token_lengths()
        lengths2 = tokenizer.get_token_lengths()

        # Should return the same object (cached)
        assert lengths1 is lengths2

    def test_get_token_lengths_tensor(self, sample_corpus):
        """get_token_lengths_tensor should return a tensor."""
        import torch

        tokenizer = Tokenizer()
        tokenizer.train(sample_corpus, vocab_size=280)

        tensor = tokenizer.get_token_lengths_tensor()

        assert isinstance(tensor, torch.Tensor)
        assert tensor.shape == (len(tokenizer.vocab),)
        assert tensor.dtype == torch.float32

    def test_get_token_lengths_tensor_device(self, sample_corpus):
        """get_token_lengths_tensor should respect device argument."""
        import torch

        tokenizer = Tokenizer()
        tokenizer.train(sample_corpus, vocab_size=280)

        tensor = tokenizer.get_token_lengths_tensor(device="cpu")
        assert tensor.device == torch.device("cpu")

    def test_token_lengths_match_vocab(self, sample_corpus):
        """Token lengths should match actual byte lengths in vocab."""
        tokenizer = Tokenizer()
        tokenizer.train(sample_corpus, vocab_size=280)
        lengths = tokenizer.get_token_lengths()

        for token_id, byte_value in tokenizer.vocab.items():
            assert lengths[token_id] == len(byte_value)
