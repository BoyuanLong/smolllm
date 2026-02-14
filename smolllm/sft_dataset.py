#!/usr/bin/env python3
"""Supervised fine-tuning (SFT) dataset implementations.

Datasets for instruction tuning and conversational fine-tuning following
the task mixture specification from nanochat.
"""

from __future__ import annotations

import json
import random
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Iterator

import pyarrow.parquet as pq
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

    Concatenates datasets and optionally shuffles them.
    """

    def __init__(self, datasets: list[SFTDataset], shuffle: bool = True, seed: int = 42):
        """
        Args:
            datasets: List of SFTDataset instances
            shuffle: Whether to shuffle the combined dataset
            seed: Random seed for shuffling
        """
        self.datasets = datasets
        self.shuffle = shuffle
        self.seed = seed
        self._examples = None
        self._length = None

    def _load(self):
        if self._examples is None:
            self._examples = []
            for dataset in self.datasets:
                self._examples.extend(list(dataset))

            if self.shuffle:
                rng = random.Random(self.seed)
                rng.shuffle(self._examples)

            self._length = len(self._examples)

    def __iter__(self) -> Iterator[dict]:
        self._load()
        for example in self._examples:
            yield example

    def __len__(self) -> int:
        self._load()
        return self._length


def format_conversation(
    messages: list[dict],
    tokenizer: TiktokenTokenizer,
) -> list[int]:
    """Format a conversation as tokens with special tokens.

    Format:
        <|bos|><|im_start|>user
        {user message}<|im_end|>
        <|im_start|>assistant
        {assistant message}<|im_end|>

    Args:
        messages: List of {"role": str, "content": str} dicts
        tokenizer: Tokenizer with special tokens

    Returns:
        List of token IDs
    """
    special = tokenizer.special_tokens
    bos_id = special["<|bos|>"]
    im_start_id = special.get("<|im_start|>", bos_id)  # fallback if not present
    im_end_id = special.get("<|im_end|>", special["<|eos|>"])

    # Start with BOS
    tokens = [bos_id]

    for message in messages:
        role = message["role"]
        content = message["content"]

        # <|im_start|>role\n
        tokens.append(im_start_id)
        tokens.extend(tokenizer.encode(role + "\n"))

        # content<|im_end|>
        tokens.extend(tokenizer.encode(content))
        tokens.append(im_end_id)

    return tokens


class SFTDataLoader:
    """DataLoader for SFT datasets.

    Formats conversations and yields (x, y) batches where loss is only
    computed on assistant responses (user messages are masked).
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

        # Build token buffer from all examples
        self._build_buffer()

    def _build_buffer(self):
        """Build a flat token buffer from all examples."""
        # Collect all examples
        examples = list(self.dataset)

        if self.shuffle:
            rng = random.Random(self.seed)
            rng.shuffle(examples)

        # Tokenize all conversations
        all_tokens = []
        for example in examples:
            tokens = format_conversation(example["messages"], self.tokenizer)
            all_tokens.extend(tokens)

        # Convert to tensor
        self._buffer = torch.tensor(all_tokens, dtype=torch.long)
        self._position = 0

    def get_batch(self) -> tuple[torch.Tensor, torch.Tensor] | None:
        """Get next batch.

        Returns:
            (x, y) tensors of shape (batch_size, block_size), or None if exhausted
        """
        n = self.batch_size * self.block_size + 1

        # Check if we have enough tokens
        if self._position + n > len(self._buffer):
            if self.infinite:
                # Reset to beginning
                self._position = 0
                if self.shuffle:
                    # Re-shuffle for next epoch
                    self.seed += 1
                    self._build_buffer()
            else:
                return None

        # Get chunk
        chunk = self._buffer[self._position:self._position + n]
        self._position += n

        # Split into x and y
        x = chunk[:-1].reshape(self.batch_size, self.block_size)
        y = chunk[1:].reshape(self.batch_size, self.block_size)

        # Move to device
        x = x.to(self.device)
        y = y.to(self.device)

        return x, y

    def reset(self):
        """Reset to beginning of dataset."""
        self._position = 0

    def __iter__(self):
        return self

    def __next__(self) -> tuple[torch.Tensor, torch.Tensor]:
        result = self.get_batch()
        if result is None:
            raise StopIteration
        return result
