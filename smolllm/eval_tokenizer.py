#!/usr/bin/env python3
"""Evaluate a trained tokenizer on roundtrip accuracy and compression."""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import pyarrow.parquet as pq

from smolllm.tokenizer import Tokenizer


class TokenizerProtocol(Protocol):
    """Protocol for tokenizer-like objects."""

    def encode(self, text: str) -> list[int]: ...
    def decode(self, tokens: list[int]) -> str: ...


@dataclass
class EvalResult:
    """Results from tokenizer evaluation."""

    total_texts: int
    total_bytes: int
    total_tokens: int
    bytes_per_token: float
    roundtrip_success: int
    roundtrip_failures: int
    accuracy: float

    def to_dict(self) -> dict:
        return {
            "total_texts": self.total_texts,
            "total_bytes": self.total_bytes,
            "total_tokens": self.total_tokens,
            "bytes_per_token": round(self.bytes_per_token, 3),
            "roundtrip_success": self.roundtrip_success,
            "roundtrip_failures": self.roundtrip_failures,
            "accuracy": round(self.accuracy, 6),
        }


# Prewritten test cases covering various scenarios
BUILTIN_TESTS = [
    # Basic text
    "Hello, world!",
    "The quick brown fox jumps over the lazy dog.",
    # Numbers
    "In 2024, there were 1,234,567 visitors.",
    "Pi is approximately 3.14159265359.",
    # Punctuation
    "Wait... what?! Are you sure? Yes! 100% sure.",
    "Email: test@example.com, website: https://example.com/path?query=1",
    # Contractions
    "I'm don't won't can't shouldn't wouldn't couldn't",
    "It's been a long day, hasn't it? They're coming, aren't they?",
    # Unicode
    "Café résumé naïve coöperate",
    "日本語テスト Chinese: 中文测试 Korean: 한국어",
    "Émojis: 🎉 🚀 🌍 ❤️ 🎸",
    "Greek: αβγδ Math: ∑∏∫∞ Arrows: →←↑↓",
    # Whitespace
    "Multiple   spaces   between   words",
    "Tabs\there\tand\tthere",
    "Line 1\nLine 2\nLine 3",
    "Mixed\n\n  whitespace\t\there",
    # Code-like
    "def hello_world(): print('Hello, World!')",
    "const x = { foo: 'bar', baz: 42 };",
    "SELECT * FROM users WHERE id = 1;",
    # Long words
    "Supercalifragilisticexpialidocious",
    "Pneumonoultramicroscopicsilicovolcanoconiosis",
    # Mixed content
    """This is a longer paragraph with multiple sentences. It contains numbers like 42 and 3.14.
It also has some "quoted text" and special characters: @#$%^&*()!
The purpose is to test tokenization quality.""",
]


def evaluate_texts(
    tokenizer: TokenizerProtocol,
    texts: list[str],
    verbose: bool = False,
) -> EvalResult:
    """Evaluate tokenizer on a list of texts.

    Args:
        tokenizer: The tokenizer to evaluate.
        texts: List of text strings to evaluate.
        verbose: If True, print details for each failure.

    Returns:
        EvalResult with aggregated statistics.
    """
    total_bytes = 0
    total_tokens = 0
    roundtrip_success = 0
    roundtrip_failures = 0
    failures = []

    for text in texts:
        if not text:
            continue

        text_bytes = len(text.encode("utf-8"))
        tokens = tokenizer.encode(text)
        decoded = tokenizer.decode(tokens)

        total_bytes += text_bytes
        total_tokens += len(tokens)

        if decoded == text:
            roundtrip_success += 1
        else:
            roundtrip_failures += 1
            if verbose:
                failures.append((text, decoded))

    if verbose and failures:
        print("\n=== Roundtrip Failures ===")
        for original, decoded in failures[:10]:  # Show first 10
            print(f"\nOriginal: {original[:100]!r}...")
            print(f"Decoded:  {decoded[:100]!r}...")

    total_texts = roundtrip_success + roundtrip_failures
    return EvalResult(
        total_texts=total_texts,
        total_bytes=total_bytes,
        total_tokens=total_tokens,
        bytes_per_token=total_bytes / total_tokens if total_tokens > 0 else 0,
        roundtrip_success=roundtrip_success,
        roundtrip_failures=roundtrip_failures,
        accuracy=roundtrip_success / total_texts if total_texts > 0 else 0,
    )


def evaluate_dataset(
    tokenizer: Tokenizer,
    data_path: Path,
    max_samples: int | None = None,
    verbose: bool = False,
) -> EvalResult:
    """Evaluate tokenizer on a parquet dataset.

    Args:
        tokenizer: The tokenizer to evaluate.
        data_path: Path to a parquet file.
        max_samples: Maximum number of samples to evaluate (None for all).
        verbose: If True, print details for failures.

    Returns:
        EvalResult with aggregated statistics.
    """
    table = pq.read_table(data_path, columns=["text"])
    texts = table["text"].to_pylist()

    if max_samples is not None:
        texts = texts[:max_samples]

    return evaluate_texts(tokenizer, texts, verbose=verbose)


def print_result(name: str, result: EvalResult) -> None:
    """Print evaluation results in a formatted way."""
    print(f"\n{'=' * 60}")
    print(f"  {name}")
    print("=" * 60)
    print(f"  Texts evaluated:    {result.total_texts:,}")
    print(f"  Total bytes:        {result.total_bytes:,}")
    print(f"  Total tokens:       {result.total_tokens:,}")
    print(f"  Bytes/token:        {result.bytes_per_token:.3f}")
    print(f"  Roundtrip success:  {result.roundtrip_success:,}")
    print(f"  Roundtrip failures: {result.roundtrip_failures:,}")
    print(f"  Accuracy:           {result.accuracy:.4%}")


def print_comparison_table(results: dict[str, EvalResult]) -> None:
    """Print a comparison table of multiple tokenizers."""
    print("\n" + "=" * 80)
    print("  COMPARISON TABLE")
    print("=" * 80)
    print(f"  {'Tokenizer':<20} {'Vocab':>10} {'Tokens':>12} {'Bytes/Tok':>12} {'Accuracy':>12}")
    print("-" * 80)

    for name, (result, vocab_size) in results.items():
        print(
            f"  {name:<20} {vocab_size:>10,} {result.total_tokens:>12,} "
            f"{result.bytes_per_token:>12.3f} {result.accuracy:>11.2%}"
        )
    print("=" * 80)


def get_gpt_tokenizers() -> dict[str, tuple]:
    """Get available GPT tokenizers from tiktoken."""
    import tiktoken

    tokenizers = {}

    # GPT-2
    try:
        enc = tiktoken.get_encoding("gpt2")
        tokenizers["GPT-2"] = (enc, enc.n_vocab)
    except Exception:
        pass

    # GPT-3.5 / GPT-4 (cl100k_base)
    try:
        enc = tiktoken.get_encoding("cl100k_base")
        tokenizers["GPT-4 (cl100k)"] = (enc, enc.n_vocab)
    except Exception:
        pass

    # GPT-4o (o200k_base)
    try:
        enc = tiktoken.get_encoding("o200k_base")
        tokenizers["GPT-4o (o200k)"] = (enc, enc.n_vocab)
    except Exception:
        pass

    return tokenizers


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate a trained tokenizer on roundtrip accuracy and compression"
    )
    parser.add_argument(
        "tokenizer_path",
        type=Path,
        help="Path to the trained tokenizer JSON file",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=None,
        help="Path to a parquet file for dataset evaluation",
    )
    parser.add_argument(
        "--max_samples",
        type=int,
        default=1000,
        help="Maximum samples to evaluate from dataset (default: 1000)",
    )
    parser.add_argument(
        "--skip_builtin",
        action="store_true",
        help="Skip built-in test cases",
    )
    parser.add_argument(
        "--compare",
        action="store_true",
        help="Compare with GPT tokenizers (GPT-2, GPT-4, GPT-4o)",
    )
    parser.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="Print details for roundtrip failures",
    )
    parser.add_argument(
        "--json",
        type=Path,
        default=None,
        help="Output results to JSON file",
    )
    args = parser.parse_args()

    # Load tokenizer
    print(f"Loading tokenizer from {args.tokenizer_path}...")
    tokenizer = Tokenizer.load(str(args.tokenizer_path))
    print(f"  Vocab size: {len(tokenizer.vocab):,}")
    print(f"  Merges: {len(tokenizer.merges):,}")

    results = {}

    # Determine which texts to evaluate
    if args.dataset is not None:
        if not args.dataset.exists():
            print(f"\nError: Dataset not found: {args.dataset}")
            return
        print(f"\nLoading dataset: {args.dataset}")
        table = pq.read_table(args.dataset, columns=["text"])
        eval_texts = table["text"].to_pylist()
        if args.max_samples is not None:
            eval_texts = eval_texts[: args.max_samples]
        eval_name = f"Dataset: {args.dataset.name} ({len(eval_texts):,} samples)"
    else:
        eval_texts = BUILTIN_TESTS
        eval_name = "Built-in Test Cases"

    # Evaluate our tokenizer
    result = evaluate_texts(tokenizer, eval_texts, verbose=args.verbose)
    print_result(f"smolllm ({eval_name})", result)
    results["smolllm"] = result.to_dict()

    comparison_results = {"smolllm": (result, len(tokenizer.vocab))}

    # Compare with GPT tokenizers
    if args.compare:
        print("\n" + "-" * 60)
        print("  Comparing with GPT tokenizers...")
        print("-" * 60)

        gpt_tokenizers = get_gpt_tokenizers()
        for name, (enc, vocab_size) in gpt_tokenizers.items():
            gpt_result = evaluate_texts(enc, eval_texts, verbose=False)
            print_result(f"{name} ({eval_name})", gpt_result)
            results[name.lower().replace(" ", "_")] = gpt_result.to_dict()
            comparison_results[name] = (gpt_result, vocab_size)

        # Print comparison table
        print_comparison_table(comparison_results)

    # Save JSON output
    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        with open(args.json, "w") as f:
            json.dump(results, f, indent=2)
        print(f"\nResults saved to {args.json}")


if __name__ == "__main__":
    main()
