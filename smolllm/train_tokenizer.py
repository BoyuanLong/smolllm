#!/usr/bin/env python3
"""Train a BPE tokenizer on the fineweb-edu dataset."""

import argparse
import glob
import time
from collections import Counter
from collections.abc import Iterator
from pathlib import Path

import pyarrow.parquet as pq

from smolllm.tokenizer import TiktokenTokenizer

DATA_DIR = Path("data")
OUTPUT_DIR = Path("checkpoints")


def iter_texts(data_dir: Path, num_shards: int | None = None) -> Iterator[str]:
    """Iterate over text documents from parquet shards.

    Args:
        data_dir: Directory containing parquet shard files.
        num_shards: Number of shards to use (None for all).

    Yields:
        Text documents from the dataset.
    """
    shard_files = sorted(glob.glob(str(data_dir / "*.parquet")))

    if not shard_files:
        raise FileNotFoundError(f"No parquet files found in {data_dir}")

    if num_shards is not None:
        shard_files = shard_files[:num_shards]

    print(f"Reading from {len(shard_files)} shard(s)...")

    for shard_path in shard_files:
        print(f"  Processing {Path(shard_path).name}...")
        table = pq.read_table(shard_path, columns=["text"])
        for text in table["text"].to_pylist():
            if text:
                yield text


def print_tokenizer_stats(tokenizer: TiktokenTokenizer) -> None:
    """Print stats about the trained tokenizer."""
    token_lengths = tokenizer.get_token_lengths()
    avg_bytes = sum(token_lengths) / len(token_lengths)
    print(f"\nTokenizer stats:")
    print(f"  Compression ratio: {avg_bytes:.2f} bytes/token")

    # Token length distribution
    length_counts = Counter(token_lengths)
    max_len = max(length_counts)
    print(f"  Token length distribution:")
    for length in range(1, max_len + 1):
        count = length_counts.get(length, 0)
        if count > 0:
            print(f"    {length:2d}-byte: {count:5d}")

    # Longest tokens
    vocab = tokenizer._base.vocab
    tokens_by_length = sorted(vocab.items(), key=lambda x: len(x[1]), reverse=True)
    print(f"  Longest tokens (top 10):")
    for token_id, token_bytes in tokens_by_length[:10]:
        decoded = token_bytes.decode("utf-8", errors="replace")
        print(f"    [{token_id:5d}] ({len(token_bytes):2d}B): {decoded!r}")


def train_tokenizer(
    vocab_size: int,
    data_dir: Path,
    output_path: Path,
    num_shards: int | None = None,
    batch_size: int = 1000,
) -> TiktokenTokenizer:
    """Train a BPE tokenizer on the dataset.

    Args:
        vocab_size: Target vocabulary size.
        data_dir: Directory containing parquet shard files.
        output_path: Path to save the trained tokenizer.
        num_shards: Number of shards to use (None for all).
        batch_size: Batch size for parallel processing.

    Returns:
        The trained tokenizer.
    """
    print(f"Training tokenizer with vocab_size={vocab_size}")
    print(f"Data directory: {data_dir}")
    print(f"Output path: {output_path}")

    # Collect shard paths
    shard_files = sorted(glob.glob(str(data_dir / "*.parquet")))
    if not shard_files:
        raise FileNotFoundError(f"No parquet files found in {data_dir}")
    if num_shards is not None:
        shard_files = shard_files[:num_shards]
    print(f"Using {len(shard_files)} shard(s)...")

    tokenizer = TiktokenTokenizer()

    start_time = time.time()
    merges = tokenizer.train_parallel(shard_files, vocab_size=vocab_size)
    elapsed = time.time() - start_time

    print(f"\nTraining complete in {elapsed:.1f}s")
    print(f"  Merges learned: {len(merges)}")
    print(f"  Vocab size: {tokenizer.vocab_size}")

    print_tokenizer_stats(tokenizer)

    # Save tokenizer
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tokenizer.save(str(output_path))
    print(f"  Saved to: {output_path}")

    return tokenizer


def main():
    parser = argparse.ArgumentParser(
        description="Train a BPE tokenizer on the fineweb-edu dataset"
    )
    parser.add_argument(
        "--vocab_size",
        type=int,
        default=8192,
        help="Target vocabulary size (default: 8192)",
    )
    parser.add_argument(
        "--data_dir",
        type=Path,
        default=DATA_DIR,
        help=f"Directory containing parquet shard files (default: {DATA_DIR})",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=OUTPUT_DIR / "tokenizer.json",
        help=f"Output path for trained tokenizer (default: {OUTPUT_DIR}/tokenizer.json)",
    )
    parser.add_argument(
        "--num_shards",
        type=int,
        default=None,
        help="Number of shards to use (default: all available)",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=1000,
        help="Batch size for parallel processing (default: 1000)",
    )
    args = parser.parse_args()

    tokenizer = train_tokenizer(
        vocab_size=args.vocab_size,
        data_dir=args.data_dir,
        output_path=args.output,
        num_shards=args.num_shards,
        batch_size=args.batch_size,
    )

    # Quick verification
    print("\nVerification:")
    test_text = "Hello, world! This is a test."
    encoded = tokenizer.encode(test_text)
    decoded = tokenizer.decode(encoded)
    print(f"  Input:   {test_text!r}")
    print(f"  Encoded: {encoded}")
    print(f"  Decoded: {decoded!r}")
    print(f"  Roundtrip OK: {decoded == test_text}")


if __name__ == "__main__":
    main()
