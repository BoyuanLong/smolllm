#!/usr/bin/env python3
"""Supervised fine-tuning (SFT) dataset implementations.

Datasets for instruction tuning and conversational fine-tuning following
the task mixture specification from nanochat.
"""

from __future__ import annotations

import json
import random
from abc import ABC, abstractmethod
from array import array
from pathlib import Path
from typing import Iterator

import torch
from datasets import load_dataset

from smolllm.tokenizer import TiktokenTokenizer


class SFTDataset(ABC):
    """Base class for SFT datasets that yield conversational examples."""

    @abstractmethod
    def __iter__(self) -> Iterator[dict]:
        """Yield examples as dicts with 'messages' key.

        Each message is a list of {"role": str, "content": str} dicts.
        """
        pass

    @abstractmethod
    def __len__(self) -> int:
        """Return the number of examples in the dataset."""
        pass


class SmolTalk(SFTDataset):
    """General conversational dataset from HuggingFaceTB/smoltalk.

    460K training examples, 24K test examples of general conversations.
    """

    def __init__(self, split: str = "train"):
        """
        Args:
            split: "train" or "test"
        """
        self.split = split
        # Load the dataset lazily
        self._dataset = None
        self._length = None

    def _load(self):
        if self._dataset is None:
            self._dataset = load_dataset(
                "HuggingFaceTB/smoltalk",
                "all",
                split=self.split,
                streaming=False,
            )
            self._length = len(self._dataset)

    def __iter__(self) -> Iterator[dict]:
        self._load()
        for example in self._dataset:
            yield {"messages": example["messages"]}

    def __len__(self) -> int:
        self._load()
        return self._length


class MMLU(SFTDataset):
    """MMLU multiple choice dataset.

    Uses auxiliary_train (100K examples from ARC, MC_TEST, OBQA, RACE)
    or full test set (14K examples, optionally limited).
    """

    def __init__(self, subset: str = "auxiliary_train", split: str = "train", stop: int | None = None):
        """
        Args:
            subset: "auxiliary_train" or "all"
            split: "train" or "test"
            stop: Optional limit on number of examples (e.g., 5200 for test)
        """
        self.subset = subset
        self.split = split
        self.stop = stop
        self._dataset = None
        self._length = None

    def _load(self):
        if self._dataset is None:
            # Use the cais/mmlu dataset
            dataset_name = "cais/mmlu"
            if self.subset == "auxiliary_train":
                dataset_name = "cais/mmlu"
                self._dataset = load_dataset(dataset_name, "auxiliary_train", split=self.split)
            else:
                # Load all subjects and concatenate
                self._dataset = load_dataset(dataset_name, "all", split=self.split)

            if self.stop is not None:
                self._dataset = self._dataset.select(range(min(self.stop, len(self._dataset))))

            self._length = len(self._dataset)

    def _format_example(self, example: dict) -> dict:
        """Format MMLU example as a conversation."""
        # auxiliary_train nests fields under a "train" key
        if "train" in example and isinstance(example["train"], dict):
            example = example["train"]

        # MMLU format: question, choices (A/B/C/D), answer
        question = example["question"]
        choices = example["choices"]
        answer_idx = example["answer"]

        # Format as multiple choice
        choices_text = "\n".join([f"{chr(65+i)}. {choice}" for i, choice in enumerate(choices)])
        user_message = f"{question}\n\n{choices_text}"
        assistant_message = chr(65 + answer_idx)  # Convert 0-3 to A-D

        return {
            "messages": [
                {"role": "user", "content": user_message},
                {"role": "assistant", "content": assistant_message},
            ]
        }

    def __iter__(self) -> Iterator[dict]:
        self._load()
        for example in self._dataset:
            yield self._format_example(example)

    def __len__(self) -> int:
        self._load()
        return self._length


class GSM8K(SFTDataset):
    """GSM8K math reasoning dataset with calculator tool use.

    8K training examples, 1.3K test examples (optionally limited to 420).
    """

    def __init__(self, subset: str = "main", split: str = "train", stop: int | None = None):
        """
        Args:
            subset: "main" (standard GSM8K)
            split: "train" or "test"
            stop: Optional limit (e.g., 420 for test to match train ratio)
        """
        self.subset = subset
        self.split = split
        self.stop = stop
        self._dataset = None
        self._length = None

    def _load(self):
        if self._dataset is None:
            self._dataset = load_dataset("openai/gsm8k", self.subset, split=self.split)

            if self.stop is not None:
                self._dataset = self._dataset.select(range(min(self.stop, len(self._dataset))))

            self._length = len(self._dataset)

    def _format_example(self, example: dict) -> dict:
        """Format GSM8K example as a conversation."""
        return {
            "messages": [
                {"role": "user", "content": example["question"]},
                {"role": "assistant", "content": example["answer"]},
            ]
        }

    def __iter__(self) -> Iterator[dict]:
        self._load()
        for example in self._dataset:
            yield self._format_example(example)

    def __len__(self) -> int:
        self._load()
        return self._length


class CustomJSON(SFTDataset):
    """Load custom JSONL file with conversational data.

    Expected format: one JSON object per line with a "messages" field.
    """

    def __init__(self, filepath: str | Path):
        """
        Args:
            filepath: Path to JSONL file
        """
        self.filepath = Path(filepath)
        self._examples = None
        self._length = None

    def _load(self):
        if self._examples is None:
            self._examples = []
            with open(self.filepath, "r") as f:
                for line in f:
                    if line.strip():
                        example = json.loads(line)
                        # Support both {"messages": [...]} and bare [...] formats
                        if isinstance(example, list):
                            example = {"messages": example}
                        self._examples.append(example)
            self._length = len(self._examples)

    def __iter__(self) -> Iterator[dict]:
        self._load()
        for example in self._examples:
            yield example

    def __len__(self) -> int:
        self._load()
        return self._length


class SimpleSpelling(SFTDataset):
    """Synthetic spelling task: 'spell the word X' -> 'X'.

    Generates examples on the fly from a word list.
    """

    def __init__(self, size: int = 200000, split: str = "train", seed: int = 42):
        """
        Args:
            size: Number of examples to generate
            split: "train" or "test" (affects random seed)
            seed: Random seed
        """
        self.size = size
        self.split = split
        self.seed = seed + (1 if split == "test" else 0)

        # Common English words for spelling practice
        self.words = [
            "apple", "banana", "orange", "grape", "strawberry", "watermelon",
            "computer", "keyboard", "mouse", "monitor", "printer", "scanner",
            "bicycle", "motorcycle", "automobile", "helicopter", "airplane",
            "mountain", "valley", "ocean", "river", "forest", "desert",
            "happiness", "sadness", "excitement", "curiosity", "intelligence",
            "beautiful", "wonderful", "fantastic", "incredible", "amazing",
            "restaurant", "library", "hospital", "university", "museum",
            "tomorrow", "yesterday", "calendar", "schedule", "appointment",
        ]

    def __iter__(self) -> Iterator[dict]:
        rng = random.Random(self.seed)
        for _ in range(self.size):
            word = rng.choice(self.words)
            yield {
                "messages": [
                    {"role": "user", "content": f"Spell the word '{word}'."},
                    {"role": "assistant", "content": word},
                ]
            }

    def __len__(self) -> int:
        return self.size


class SpellingBee(SFTDataset):
    """Synthetic character counting task: 'how many X are in Y' -> count.

    Example: "How many 'r' are in 'strawberry'?" -> "3"
    """

    def __init__(self, size: int = 80000, split: str = "train", seed: int = 43):
        """
        Args:
            size: Number of examples to generate
            split: "train" or "test"
            seed: Random seed
        """
        self.size = size
        self.split = split
        self.seed = seed + (1 if split == "test" else 0)

        self.words = [
            "strawberry", "raspberry", "blueberry", "blackberry",
            "mississippi", "massachusetts", "pennsylvania", "tennessee",
            "committee", "occurrence", "occurrence", "definitely",
            "accommodate", "necessary", "separate", "privilege",
            "restaurant", "beautiful", "excellent", "tomorrow",
        ]

    def __iter__(self) -> Iterator[dict]:
        rng = random.Random(self.seed)
        for _ in range(self.size):
            word = rng.choice(self.words)
            # Pick a character that appears in the word
            char = rng.choice(list(set(word.lower())))
            count = word.lower().count(char)

            yield {
                "messages": [
                    {"role": "user", "content": f"How many '{char}' are in '{word}'?"},
                    {"role": "assistant", "content": str(count)},
                ]
            }

    def __len__(self) -> int:
        return self.size


class TaskMixture(SFTDataset):
    """Mixture of multiple SFT datasets.

    Iterates through datasets sequentially. Shuffling is handled
    at the DataLoader level to avoid materializing all examples.
    """

    def __init__(self, datasets: list[SFTDataset], shuffle: bool = True, seed: int = 42):
        """
        Args:
            datasets: List of SFTDataset instances
            shuffle: Whether to shuffle (used by DataLoader)
            seed: Random seed for shuffling
        """
        self.datasets = datasets
        self.shuffle = shuffle
        self.seed = seed

    def __iter__(self) -> Iterator[dict]:
        for dataset in self.datasets:
            yield from dataset

    def __len__(self) -> int:
        return sum(len(d) for d in self.datasets)


def format_conversation(
    messages: list[dict],
    tokenizer: TiktokenTokenizer,
) -> list[int]:
    """Format a conversation as tokens with special tokens.

    Format:
        <|bos|><|user_start|>{user message}<|user_end|>
        <|assistant_start|>{assistant message}<|assistant_end|>

    Args:
        messages: List of {"role": str, "content": str} dicts
        tokenizer: Tokenizer with special tokens

    Returns:
        List of token IDs
    """
    special = tokenizer.special_tokens
    bos_id = special["<|bos|>"]

    # Role-specific start/end tokens
    role_start = {
        "user": special["<|user_start|>"],
        "assistant": special["<|assistant_start|>"],
    }
    role_end = {
        "user": special["<|user_end|>"],
        "assistant": special["<|assistant_end|>"],
    }

    # Start with BOS
    tokens = [bos_id]

    for message in messages:
        role = message["role"]
        content = message["content"]

        # Skip system messages (prepend content to next user message instead)
        if role == "system":
            # Treat system message as user context
            role = "user"

        # <|role_start|>content<|role_end|>
        tokens.append(role_start[role])
        tokens.extend(tokenizer.encode(content))
        tokens.append(role_end[role])

    return tokens


class SFTDataLoader:
    """DataLoader for SFT datasets.

    Uses a streaming approach: tokenizes examples on-the-fly into a
    rolling buffer to avoid materializing all tokens in memory at once.
    This is critical for large datasets (1M+ examples) on memory-limited
    machines.
    """

    def __init__(
        self,
        dataset: SFTDataset,
        tokenizer: TiktokenTokenizer,
        block_size: int,
        batch_size: int,
        device: torch.device,
        shuffle: bool = True,
        infinite: bool = True,
        seed: int = 42,
    ):
        self.dataset = dataset
        self.tokenizer = tokenizer
        self.block_size = block_size
        self.batch_size = batch_size
        self.device = device
        self.shuffle = shuffle
        self.infinite = infinite
        self.seed = seed

        # Tokens needed per get_batch call
        self._batch_tokens = batch_size * block_size + 1

        # Rolling token buffer and streaming iterator
        self._buffer = array("q")  # compact int storage
        self._iterator: Iterator[dict] | None = None
        self._exhausted = False
        self._start_iterator()

    def _start_iterator(self):
        """Start (or restart) the dataset iterator with optional shuffling."""
        self._exhausted = False
        if self.shuffle:
            self._iterator = self._shuffled_iter()
        else:
            self._iterator = iter(self.dataset)

    def _shuffled_iter(self) -> Iterator[dict]:
        """Yield examples from the dataset in shuffled order.

        For HuggingFace-backed datasets (SmolTalk, MMLU, GSM8K), the
        underlying arrow table stays in memory and we only shuffle indices.
        For synthetic datasets (SimpleSpelling, SpellingBee), examples are
        generated on the fly.
        """
        rng = random.Random(self.seed)
        # Build shuffled index list for random access datasets,
        # or collect and shuffle for generator-based datasets
        indices = list(range(len(self.dataset)))
        rng.shuffle(indices)

        # Try indexed access first (works for TaskMixture with sub-datasets)
        # Fall back to materializing if needed
        try:
            # For TaskMixture, we need to iterate and collect
            # but we do it in chunks to limit peak memory
            yield from self._chunked_shuffle(indices, rng)
        except Exception:
            # Fallback: just iterate in order
            yield from self.dataset

    def _chunked_shuffle(self, indices: list[int], rng: random.Random) -> Iterator[dict]:
        """Iterate through dataset, yielding in shuffled order using chunks.

        Collects examples in chunks, maps them by their sequential index,
        then yields in the order specified by `indices`.
        """
        # Collect all examples sequentially, then yield in shuffled order.
        # To avoid OOM, we DON'T store all examples - instead we iterate
        # and tokenize directly. We sacrifice perfect global shuffle for
        # chunked shuffle which is good enough for training.
        chunk_size = 50000
        all_examples = []
        for example in self.dataset:
            all_examples.append(example)
            if len(all_examples) >= chunk_size:
                rng.shuffle(all_examples)
                yield from all_examples
                all_examples = []
        if all_examples:
            rng.shuffle(all_examples)
            yield from all_examples

    def _fill_buffer(self):
        """Tokenize examples from the iterator until buffer is large enough."""
        while len(self._buffer) < self._batch_tokens:
            if self._exhausted:
                return

            try:
                example = next(self._iterator)
                tokens = format_conversation(example["messages"], self.tokenizer)
                self._buffer.extend(tokens)
            except StopIteration:
                self._exhausted = True
                return

    def get_batch(self) -> tuple[torch.Tensor, torch.Tensor] | None:
        """Get next batch.

        Returns:
            (x, y) tensors of shape (batch_size, block_size), or None if exhausted
        """
        self._fill_buffer()

        n = self._batch_tokens

        # Check if we have enough tokens
        if len(self._buffer) < n:
            if self.infinite:
                # Restart the iterator for next epoch
                self.seed += 1
                self._start_iterator()
                self._fill_buffer()
                if len(self._buffer) < n:
                    return None  # Dataset too small even for one batch
            else:
                return None

        # Extract tokens for this batch
        chunk_array = self._buffer[:n]
        # Remove consumed tokens from buffer
        self._buffer = self._buffer[n:]

        # Convert to tensor
        chunk = torch.frombuffer(chunk_array, dtype=torch.long).clone()

        # Split into x and y
        x = chunk[:-1].reshape(self.batch_size, self.block_size)
        y = chunk[1:].reshape(self.batch_size, self.block_size)

        # Move to device
        x = x.to(self.device)
        y = y.to(self.device)

        return x, y

    def reset(self):
        """Reset to beginning of dataset."""
        self._buffer = array("q")
        self._start_iterator()

    def __iter__(self):
        return self

    def __next__(self) -> tuple[torch.Tensor, torch.Tensor]:
        result = self.get_batch()
        if result is None:
            raise StopIteration
        return result
