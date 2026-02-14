"""BPE Tokenizer implementation with GPT-4 regex pattern."""

from __future__ import annotations

import heapq
from collections import defaultdict
from collections.abc import Iterable, Iterator
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from typing import Union

import regex

# GPT-4 regex pattern for pre-tokenization
GPT4_SPLIT_PATTERN = r"'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+"

SPECIAL_TOKENS = [
    "<|bos|>",
    "<|eos|>",
    "<|user_start|>",
    "<|user_end|>",
    "<|assistant_start|>",
    "<|assistant_end|>",
    "<|python_start|>",
    "<|python_end|>",
    "<|output_start|>",
    "<|output_end|>",
]


@dataclass(slots=True)
class Word:
    """Represents a word as a mutable sequence of tokens with frequency."""

    tokens: list[int]
    frequency: int

    def get_pairs(self) -> list[tuple[int, int]]:
        """Return all adjacent token pairs in this word."""
        if len(self.tokens) < 2:
            return []
        return [(self.tokens[i], self.tokens[i + 1]) for i in range(len(self.tokens) - 1)]

    def merge_pair(self, pair: tuple[int, int], new_token: int) -> list[tuple[int, int]]:
        """Merge all occurrences of pair into new_token. Returns newly created pairs."""
        new_pairs = []
        i = 0
        new_tokens = []

        while i < len(self.tokens):
            if i < len(self.tokens) - 1 and (self.tokens[i], self.tokens[i + 1]) == pair:
                # Record new pair with previous token
                if new_tokens:
                    new_pairs.append((new_tokens[-1], new_token))
                new_tokens.append(new_token)
                i += 2
            else:
                # Record new pair if we just added a merged token
                if new_tokens and i > 0 and new_tokens[-1] == new_token:
                    new_pairs.append((new_token, self.tokens[i]))
                new_tokens.append(self.tokens[i])
                i += 1

        self.tokens = new_tokens
        return new_pairs


@dataclass
class PairTracker:
    """Tracks pair frequencies and word associations with heap-based selection."""

    pair_freq: dict[tuple[int, int], int] = field(default_factory=lambda: defaultdict(int))
    pair_to_words: dict[tuple[int, int], set[int]] = field(default_factory=lambda: defaultdict(set))
    heap: list[tuple[int, tuple[int, int]]] = field(default_factory=list)

    def add_pair(self, pair: tuple[int, int], word_idx: int, word_freq: int) -> None:
        """Add a pair occurrence from a word."""
        self.pair_freq[pair] += word_freq
        self.pair_to_words[pair].add(word_idx)

    def remove_pair(self, pair: tuple[int, int], word_idx: int, word_freq: int) -> None:
        """Remove a pair occurrence from a word."""
        self.pair_freq[pair] -= word_freq
        self.pair_to_words[pair].discard(word_idx)
        if self.pair_freq[pair] <= 0:
            del self.pair_freq[pair]
            del self.pair_to_words[pair]

    def build_heap(self) -> None:
        """Build max-heap from current pair frequencies."""
        self.heap = [(-freq, pair) for pair, freq in self.pair_freq.items()]
        heapq.heapify(self.heap)

    def push_pair(self, pair: tuple[int, int]) -> None:
        """Push a pair onto the heap with its current frequency."""
        if pair in self.pair_freq:
            heapq.heappush(self.heap, (-self.pair_freq[pair], pair))

    def pop_best_pair(self) -> tuple[tuple[int, int], int] | None:
        """Pop the highest frequency pair, using lazy deletion for stale entries."""
        while self.heap:
            neg_freq, pair = heapq.heappop(self.heap)
            freq = -neg_freq
            # Check if this entry is stale (frequency changed or pair removed)
            if pair in self.pair_freq and self.pair_freq[pair] == freq:
                return pair, freq
        return None


class Tokenizer:
    """BPE Tokenizer with GPT-4 regex pattern and parallel training."""

    def __init__(self):
        self.merges: dict[tuple[int, int], int] = {}
        self.vocab: dict[int, bytes] = {}
        self._pattern = regex.compile(GPT4_SPLIT_PATTERN)
        self._token_lengths: list[int] | None = None  # Cached token lengths

    def _parse_corpus(self, corpus: str) -> dict[bytes, int]:
        """Parse a single corpus string into word frequencies."""
        if not corpus:
            return {}

        # Use process pool for CPU-bound regex matching on large corpora
        chunk_size = 100000
        if len(corpus) > chunk_size:
            chunks = [corpus[i : i + chunk_size] for i in range(0, len(corpus), chunk_size)]
            with ProcessPoolExecutor() as executor:
                chunk_results = list(executor.map(_parse_chunk, chunks))
            # Merge frequency counts from all chunks
            word_freq: dict[bytes, int] = defaultdict(int)
            for chunk_freq in chunk_results:
                for word_bytes, freq in chunk_freq.items():
                    word_freq[word_bytes] += freq
            return dict(word_freq)
        else:
            return _parse_chunk(corpus)

    def _parse_texts(self, texts: Iterable[str], batch_size: int = 1000) -> dict[bytes, int]:
        """Parse texts into word frequencies using parallel batch processing."""
        word_freq: dict[bytes, int] = defaultdict(int)
        batch: list[str] = []
        pending = []

        with ProcessPoolExecutor() as executor:
            for text in texts:
                batch.append(text)
                if len(batch) >= batch_size:
                    pending.append(executor.submit(_parse_chunk_batch, batch))
                    batch = []
                    # Collect results periodically to bound memory
                    if len(pending) >= 16:
                        for future in pending:
                            for wb, freq in future.result().items():
                                word_freq[wb] += freq
                        pending = []

            if batch:
                pending.append(executor.submit(_parse_chunk_batch, batch))

            for future in pending:
                for wb, freq in future.result().items():
                    word_freq[wb] += freq

        return dict(word_freq)

    def train(
        self, corpus: Union[str, Iterable[str]], vocab_size: int, batch_size: int = 1000
    ) -> dict[tuple[int, int], int]:
        """Train the tokenizer on a corpus to learn merge rules.

        Args:
            corpus: Either a single string or an iterable of strings (e.g., file iterator).
            vocab_size: Target vocabulary size (256 base bytes + merges).
            batch_size: Number of texts to process in parallel when corpus is an iterator.

        Returns:
            Dictionary mapping byte pairs to merged token IDs.
        """
        # Phase 1: Count word frequencies across corpus
        print("Counting word frequencies across corpus...")
        if isinstance(corpus, str):
            word_freq = self._parse_corpus(corpus)
        else:
            word_freq = self._parse_texts(corpus, batch_size=batch_size)

        return self.train_from_frequencies(word_freq, vocab_size)

    def train_from_frequencies(
        self, word_freq: dict[bytes, int], vocab_size: int
    ) -> dict[tuple[int, int], int]:
        """Train from pre-computed word frequencies (skips corpus parsing).

        Args:
            word_freq: Dictionary mapping word bytes to their frequency counts.
            vocab_size: Target vocabulary size (256 base bytes + merges).

        Returns:
            Dictionary mapping byte pairs to merged token IDs.
        """
        # Initialize vocab with byte values
        self.vocab = {i: bytes([i]) for i in range(256)}
        self.merges = {}

        if vocab_size <= 256:
            return self.merges

        if not word_freq:
            return self.merges

        total_occurrences = sum(word_freq.values())
        print(f"  Found {len(word_freq):,} unique words ({total_occurrences:,} total occurrences)")

        # Convert word frequencies to Word objects
        words = [
            Word(tokens=list(word_bytes), frequency=freq)
            for word_bytes, freq in word_freq.items()
        ]

        # Build initial pair tracking structures
        tracker = PairTracker()
        self._build_pair_tracker(words, tracker)
        tracker.build_heap()

        # Phase 2: Iterative pair merging with batched diff updates
        num_merges = vocab_size - 256
        pair_freq = tracker.pair_freq
        pair_to_words = tracker.pair_to_words
        print(f"Learning {num_merges:,} merges...")
        for merge_idx in range(num_merges):
            result = tracker.pop_best_pair()
            if result is None:
                break

            pair, freq = result
            if (merge_idx + 1) % 1000 == 0 or merge_idx == 0:
                print(f"  Merge {merge_idx + 1:,}/{num_merges:,} (freq={freq:,})")
            new_token = 256 + merge_idx
            self.merges[pair] = new_token
            self.vocab[new_token] = self.vocab[pair[0]] + self.vocab[pair[1]]

            # Pre-pop the merged pair from tracker (all occurrences become new_token)
            word_indices = pair_to_words.pop(pair, set())
            del pair_freq[pair]

            a, b = pair
            # Accumulators for batched tracker update
            freq_delta: dict[tuple[int, int], int] = defaultdict(int)
            words_to_add: dict[tuple[int, int], list[int]] = defaultdict(list)
            words_to_remove: dict[tuple[int, int], list[int]] = defaultdict(list)

            for word_idx in word_indices:
                word = words[word_idx]
                tokens = word.tokens
                wf = word.frequency

                # Count old pairs (excluding the merged pair itself, already removed)
                old_counts: dict[tuple[int, int], int] = defaultdict(int)
                for i in range(len(tokens) - 1):
                    p = (tokens[i], tokens[i + 1])
                    if p != pair:
                        old_counts[p] += 1

                # Inline merge: scan left-to-right, replace (a, b) -> new_token
                new_tokens = []
                i = 0
                n = len(tokens)
                while i < n:
                    if i < n - 1 and tokens[i] == a and tokens[i + 1] == b:
                        new_tokens.append(new_token)
                        i += 2
                    else:
                        new_tokens.append(tokens[i])
                        i += 1
                word.tokens = new_tokens

                # Count new pairs
                new_counts: dict[tuple[int, int], int] = defaultdict(int)
                for i in range(len(new_tokens) - 1):
                    p = (new_tokens[i], new_tokens[i + 1])
                    new_counts[p] += 1

                # Compute diffs and accumulate
                all_pairs = set(old_counts) | set(new_counts)
                for p in all_pairs:
                    oc = old_counts.get(p, 0)
                    nc = new_counts.get(p, 0)
                    if oc != nc:
                        freq_delta[p] += (nc - oc) * wf
                        if oc == 0 and nc > 0:
                            words_to_add[p].append(word_idx)
                        elif oc > 0 and nc == 0:
                            words_to_remove[p].append(word_idx)

            # Apply batched updates to tracker
            affected_pairs: list[tuple[int, int]] = []
            for p, delta in freq_delta.items():
                if p in pair_freq:
                    pair_freq[p] += delta
                    if pair_freq[p] <= 0:
                        del pair_freq[p]
                        del pair_to_words[p]
                        continue
                else:
                    if delta > 0:
                        pair_freq[p] = delta
                    else:
                        continue

                # Update word sets
                if p in words_to_remove:
                    word_set = pair_to_words[p]
                    for wi in words_to_remove[p]:
                        word_set.discard(wi)
                if p in words_to_add:
                    word_set = pair_to_words[p]
                    for wi in words_to_add[p]:
                        word_set.add(wi)

                affected_pairs.append(p)

            # Push affected pairs onto heap
            for p in affected_pairs:
                tracker.push_pair(p)

        return self.merges

    def _build_pair_tracker(self, words: list[Word], tracker: PairTracker) -> None:
        """Build pair tracking structures from words."""
        pair_freq = tracker.pair_freq
        pair_to_words = tracker.pair_to_words
        for word_idx, word in enumerate(words):
            tokens = word.tokens
            freq = word.frequency
            for i in range(len(tokens) - 1):
                pair = (tokens[i], tokens[i + 1])
                pair_freq[pair] += freq
                pair_to_words[pair].add(word_idx)

    def _encode_word(self, word_bytes: bytes) -> list[int]:
        """Encode a single word using BPE with min-rank merging."""
        if not word_bytes:
            return []

        tokens = list(word_bytes)

        while len(tokens) >= 2:
            # Find the pair with minimum rank (earliest merge)
            min_rank = float("inf")
            min_idx = -1

            for i in range(len(tokens) - 1):
                pair = (tokens[i], tokens[i + 1])
                if pair in self.merges:
                    rank = self.merges[pair]
                    if rank < min_rank:
                        min_rank = rank
                        min_idx = i

            # No more merges possible
            if min_idx == -1:
                break

            # Merge the pair with minimum rank
            pair = (tokens[min_idx], tokens[min_idx + 1])
            new_token = self.merges[pair]
            tokens = tokens[:min_idx] + [new_token] + tokens[min_idx + 2:]

        return tokens

    def encode(self, text: str) -> list[int]:
        """Encode text into token IDs."""
        if not text:
            return []

        # Split text using regex pattern (preserve order, don't deduplicate)
        tokens = []
        for match in self._pattern.finditer(text):
            word_bytes = match.group().encode("utf-8")
            word_tokens = self._encode_word(word_bytes)
            tokens.extend(word_tokens)

        return tokens

    def encode_batch(self, texts: list[str]) -> list[list[int]]:
        """Encode multiple texts.

        Args:
            texts: List of texts to encode.

        Returns:
            List of token ID lists.
        """
        return [self.encode(text) for text in texts]

    def get_token_lengths(self) -> list[int]:
        """Return the byte length of each token in the vocabulary.

        Returns:
            List of byte lengths, indexed by token ID.
        """
        if self._token_lengths is not None:
            return self._token_lengths

        # Compute token lengths from vocab
        self._token_lengths = [len(self.vocab[i]) for i in range(len(self.vocab))]
        return self._token_lengths

    def get_token_lengths_tensor(self, device: str = "cpu") -> "torch.Tensor":
        """Return token lengths as a tensor for BPB computation.

        Args:
            device: Device to place the tensor on.

        Returns:
            Tensor of shape (vocab_size,) with byte lengths.
        """
        import torch

        lengths = self.get_token_lengths()
        return torch.tensor(lengths, dtype=torch.float32, device=device)

    def save(self, path: str) -> None:
        """Save the tokenizer to a JSON file.

        Args:
            path: Path to save the tokenizer (e.g., 'tokenizer.json').
        """
        import json

        # Compute token lengths for saving
        token_lengths = self.get_token_lengths()

        data = {
            "merges": [[list(pair), token_id] for pair, token_id in self.merges.items()],
            "vocab_size": len(self.vocab),
            "token_lengths": token_lengths,
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)

    @classmethod
    def load(cls, path: str) -> "Tokenizer":
        """Load a tokenizer from a JSON file.

        Args:
            path: Path to the saved tokenizer file.

        Returns:
            A Tokenizer instance with loaded merges and vocab.
        """
        import json

        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        tokenizer = cls()
        # Initialize base vocab
        tokenizer.vocab = {i: bytes([i]) for i in range(256)}
        tokenizer.merges = {}

        # Reconstruct merges and vocab
        for pair_list, token_id in data["merges"]:
            pair = (pair_list[0], pair_list[1])
            tokenizer.merges[pair] = token_id
            tokenizer.vocab[token_id] = tokenizer.vocab[pair[0]] + tokenizer.vocab[pair[1]]

        # Load token lengths if present, otherwise compute from vocab
        if "token_lengths" in data:
            tokenizer._token_lengths = data["token_lengths"]
        else:
            # Backward compatibility: compute from vocab
            tokenizer._token_lengths = None  # Will be computed on first access

        return tokenizer

    def decode(self, tokens: list[int]) -> str:
        """Decode token IDs back to text."""
        if not tokens:
            return ""

        def get_bytes(t: int) -> bytes:
            if t in self.vocab:
                return self.vocab[t]
            return bytes([t])

        byte_sequence = b"".join(get_bytes(t) for t in tokens)
        return byte_sequence.decode("utf-8", errors="replace")


class TiktokenTokenizer:
    """BPE Tokenizer that trains with the Tokenizer class but encodes/decodes via tiktoken."""

    def __init__(self):
        self._base = Tokenizer()
        self._encoding: "tiktoken.Encoding | None" = None
        self.special_tokens: dict[str, int] = {}
        self.vocab_size: int = 0

    def train(
        self, corpus: Union[str, Iterable[str]], vocab_size: int, batch_size: int = 1000
    ) -> dict[tuple[int, int], int]:
        """Train the tokenizer, reserving the top IDs for special tokens.

        Args:
            corpus: Either a single string or an iterable of strings.
            vocab_size: Total vocabulary size including special tokens.
            batch_size: Number of texts to process in parallel when corpus is an iterator.

        Returns:
            Dictionary mapping byte pairs to merged token IDs.
        """
        self.vocab_size = vocab_size
        num_special = len(SPECIAL_TOKENS)
        base_vocab_size = vocab_size - num_special

        merges = self._base.train(corpus, base_vocab_size, batch_size=batch_size)

        # Assign special token IDs at the top of the vocab range
        special_start = vocab_size - num_special
        self.special_tokens = {
            token: special_start + i for i, token in enumerate(SPECIAL_TOKENS)
        }

        self._build_encoding()
        return merges

    def train_parallel(
        self, shard_paths: list[str], vocab_size: int
    ) -> dict[tuple[int, int], int]:
        """Train on parquet shards with parallel word-frequency counting.

        Args:
            shard_paths: List of paths to parquet shard files.
            vocab_size: Total vocabulary size including special tokens.

        Returns:
            Dictionary mapping byte pairs to merged token IDs.
        """
        self.vocab_size = vocab_size
        num_special = len(SPECIAL_TOKENS)
        base_vocab_size = vocab_size - num_special

        # Parallel shard processing
        print(f"Counting word frequencies across {len(shard_paths)} shard(s) in parallel...")
        with ProcessPoolExecutor() as executor:
            shard_freqs = list(executor.map(_parse_shard, shard_paths))

        # Merge per-shard frequencies
        word_freq: dict[bytes, int] = defaultdict(int)
        for sf in shard_freqs:
            for wb, freq in sf.items():
                word_freq[wb] += freq

        # Train BPE from merged frequencies
        merges = self._base.train_from_frequencies(dict(word_freq), base_vocab_size)

        # Assign special tokens and build tiktoken encoding
        special_start = vocab_size - num_special
        self.special_tokens = {
            token: special_start + i for i, token in enumerate(SPECIAL_TOKENS)
        }
        self._build_encoding()
        return merges

    def _build_encoding(self) -> None:
        """Build a tiktoken.Encoding from the trained BPE merges."""
        import tiktoken

        # Build mergeable_ranks: dict[bytes, int] mapping each token's bytes to its ID
        mergeable_ranks: dict[bytes, int] = {}
        for token_id, token_bytes in self._base.vocab.items():
            mergeable_ranks[token_bytes] = token_id

        self._encoding = tiktoken.Encoding(
            name="smolllm",
            pat_str=GPT4_SPLIT_PATTERN,
            mergeable_ranks=mergeable_ranks,
            special_tokens=self.special_tokens,
        )

    def encode(self, text: str) -> list[int]:
        """Encode text into token IDs, recognizing special tokens."""
        assert self._encoding is not None, "Tokenizer not trained or loaded"
        return self._encoding.encode(text, allowed_special="all")

    def encode_ordinary(self, text: str) -> list[int]:
        """Encode text into token IDs, treating special tokens as regular text."""
        assert self._encoding is not None, "Tokenizer not trained or loaded"
        return self._encoding.encode_ordinary(text)

    def encode_batch(self, texts: list[str]) -> list[list[int]]:
        """Encode multiple texts into token IDs (multi-threaded via tiktoken)."""
        assert self._encoding is not None, "Tokenizer not trained or loaded"
        return self._encoding.encode_ordinary_batch(texts)

    def encode_ordinary_batch(self, texts: list[str]) -> list[list[int]]:
        """Encode multiple texts, treating special tokens as regular text (multi-threaded)."""
        assert self._encoding is not None, "Tokenizer not trained or loaded"
        return self._encoding.encode_ordinary_batch(texts)

    def decode(self, tokens: list[int]) -> str:
        """Decode token IDs back to text."""
        assert self._encoding is not None, "Tokenizer not trained or loaded"
        return self._encoding.decode(tokens)

    def get_token_lengths(self) -> list[int]:
        """Return the byte length of each token in the vocabulary.

        Returns:
            List of byte lengths, indexed by token ID (length = vocab_size).
        """
        lengths = [0] * self.vocab_size

        # Base vocab + merged tokens from the underlying tokenizer
        for token_id, token_bytes in self._base.vocab.items():
            lengths[token_id] = len(token_bytes)

        # Special tokens: byte length of the literal string
        for token_str, token_id in self.special_tokens.items():
            lengths[token_id] = len(token_str.encode("utf-8"))

        return lengths

    def get_token_lengths_tensor(self, device: str = "cpu") -> "torch.Tensor":
        """Return token lengths as a tensor for BPB computation."""
        import torch

        lengths = self.get_token_lengths()
        return torch.tensor(lengths, dtype=torch.float32, device=device)

    def save(self, path: str) -> None:
        """Save the tokenizer to a JSON file."""
        import json

        token_lengths = self.get_token_lengths()

        data = {
            "merges": [[list(pair), token_id] for pair, token_id in self._base.merges.items()],
            "vocab_size": self.vocab_size,
            "special_tokens": self.special_tokens,
            "token_lengths": token_lengths,
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)

    @classmethod
    def load(cls, path: str) -> "TiktokenTokenizer":
        """Load a tokenizer from a JSON file.

        Args:
            path: Path to the saved tokenizer file.

        Returns:
            A TiktokenTokenizer instance ready for encoding/decoding.
        """
        import json

        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        tokenizer = cls()
        tokenizer.vocab_size = data["vocab_size"]
        tokenizer.special_tokens = data["special_tokens"]

        # Reconstruct the base tokenizer from merges
        tokenizer._base.vocab = {i: bytes([i]) for i in range(256)}
        tokenizer._base.merges = {}
        for pair_list, token_id in data["merges"]:
            pair = (pair_list[0], pair_list[1])
            tokenizer._base.merges[pair] = token_id
            tokenizer._base.vocab[token_id] = (
                tokenizer._base.vocab[pair[0]] + tokenizer._base.vocab[pair[1]]
            )

        tokenizer._build_encoding()
        return tokenizer


def _encode_word_standalone(word_bytes: bytes, merges: dict[tuple[int, int], int]) -> list[int]:
    """Encode a single word using BPE with min-rank merging (standalone function for multiprocessing)."""
    if not word_bytes:
        return []

    tokens = list(word_bytes)

    while len(tokens) >= 2:
        # Find the pair with minimum rank (earliest merge)
        min_rank = float("inf")
        min_idx = -1

        for i in range(len(tokens) - 1):
            pair = (tokens[i], tokens[i + 1])
            if pair in merges:
                rank = merges[pair]
                if rank < min_rank:
                    min_rank = rank
                    min_idx = i

        # No more merges possible
        if min_idx == -1:
            break

        # Merge the pair with minimum rank
        pair = (tokens[min_idx], tokens[min_idx + 1])
        new_token = merges[pair]
        tokens = tokens[:min_idx] + [new_token] + tokens[min_idx + 2:]

    return tokens


def _encode_single(args: tuple[str, dict[tuple[int, int], int]]) -> list[int]:
    """Encode a single text (for multiprocessing)."""
    text, merges = args
    if not text:
        return []

    pattern = regex.compile(GPT4_SPLIT_PATTERN)
    tokens = []
    for match in pattern.finditer(text):
        word_bytes = match.group().encode("utf-8")
        word_tokens = _encode_word_standalone(word_bytes, merges)
        tokens.extend(word_tokens)

    return tokens


def _parse_chunk(corpus: str) -> dict[bytes, int]:
    """Parse a chunk of corpus and return word frequency counts."""
    pattern = regex.compile(GPT4_SPLIT_PATTERN)
    word_freq: dict[bytes, int] = defaultdict(int)
    for match in pattern.finditer(corpus):
        word_bytes = match.group().encode("utf-8")
        word_freq[word_bytes] += 1
    return word_freq


def _parse_chunk_batch(texts: list[str]) -> dict[bytes, int]:
    """Parse a batch of texts and return combined word frequency counts."""
    pattern = regex.compile(GPT4_SPLIT_PATTERN)
    word_freq: dict[bytes, int] = defaultdict(int)
    for text in texts:
        for match in pattern.finditer(text):
            word_bytes = match.group().encode("utf-8")
            word_freq[word_bytes] += 1
    return word_freq


def _parse_shard(shard_path: str) -> dict[bytes, int]:
    """Read a parquet shard and return word frequency counts."""
    import pyarrow.parquet as pq

    pattern = regex.compile(GPT4_SPLIT_PATTERN)
    word_freq: dict[bytes, int] = defaultdict(int)
    pf = pq.ParquetFile(shard_path)
    for batch in pf.iter_batches(batch_size=1000, columns=["text"]):
        for text in batch["text"].to_pylist():
            if text:
                for match in pattern.finditer(text):
                    word_freq[match.group().encode("utf-8")] += 1
    return word_freq
