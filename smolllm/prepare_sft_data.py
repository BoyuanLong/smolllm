#!/usr/bin/env python3
"""Prepare supervised fine-tuning datasets.

Downloads and prepares the identity conversations dataset and sets up
the full task mixture for mid-training.
"""

import argparse
import os
import subprocess
from pathlib import Path


def download_identity_conversations(output_dir: str = "data/sft"):
    """Download identity_conversations.jsonl from Karpathy's S3.

    Args:
        output_dir: Directory to save the file
    """
    os.makedirs(output_dir, exist_ok=True)
    output_path = Path(output_dir) / "identity_conversations.jsonl"

    if output_path.exists():
        print(f"File already exists: {output_path}")
        return str(output_path)

    url = "https://karpathy-public.s3.us-west-2.amazonaws.com/identity_conversations.jsonl"
    print(f"Downloading identity_conversations.jsonl from {url}...")

    # Use curl to download
    cmd = ["curl", "-L", "-o", str(output_path), url]
    result = subprocess.run(cmd, capture_output=True, text=True)

    if result.returncode != 0:
        raise RuntimeError(f"Download failed: {result.stderr}")

    print(f"Downloaded to {output_path}")

    # Verify the file
    if not output_path.exists():
        raise RuntimeError(f"Download failed: file not found at {output_path}")

    # Count lines
    with open(output_path, "r") as f:
        num_lines = sum(1 for _ in f)
    print(f"Verified: {num_lines} examples in identity_conversations.jsonl")

    return str(output_path)


def verify_datasets():
    """Verify that required datasets are accessible via HuggingFace."""
    try:
        from datasets import load_dataset

        datasets_to_check = [
            ("HuggingFaceTB/smoltalk", "train"),
            ("cais/mmlu", "auxiliary_train"),
            ("openai/gsm8k", "main"),
        ]

        print("\nVerifying HuggingFace datasets...")
        for dataset_name, config in datasets_to_check:
            try:
                print(f"  Checking {dataset_name} ({config})...", end=" ")
                ds = load_dataset(dataset_name, config, split="train", streaming=True)
                # Just check we can get one example
                next(iter(ds))
                print("✓")
            except Exception as e:
                print(f"✗ ({e})")
                raise

        print("All datasets accessible!")

    except ImportError:
        print("Warning: datasets library not installed, skipping verification")


def main():
    parser = argparse.ArgumentParser(
        description="Prepare SFT datasets for mid-training"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="data/sft",
        help="Directory to save downloaded data (default: data/sft)",
    )
    parser.add_argument(
        "--skip_verify",
        action="store_true",
        help="Skip verification of HuggingFace datasets",
    )

    args = parser.parse_args()

    # Download identity conversations
    identity_path = download_identity_conversations(args.output_dir)
    print(f"\nIdentity conversations saved to: {identity_path}")

    # Verify other datasets
    if not args.skip_verify:
        verify_datasets()

    print("\n" + "=" * 70)
    print("SFT data preparation complete!")
    print("=" * 70)
    print("\nYou can now run mid-training with:")
    print(f"  uv run python -m smolllm.mid_train --identity_conversations {identity_path}")


if __name__ == "__main__":
    main()
