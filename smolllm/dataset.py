#!/usr/bin/env python3
"""Download pretraining data shards from fineweb-edu-100b-shuffle dataset."""

import argparse
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from huggingface_hub import hf_hub_download, list_repo_files

REPO_ID = "karpathy/fineweb-edu-100b-shuffle"
DATA_DIR = "data"


def get_shard_files():
    """Get list of parquet shard files from the dataset."""
    files = list_repo_files(REPO_ID, repo_type="dataset")
    shard_files = sorted([f for f in files if f.endswith(".parquet")])
    return shard_files


def download_shard(shard_file: str) -> str:
    """Download a single shard file."""
    hf_hub_download(
        repo_id=REPO_ID,
        filename=shard_file,
        repo_type="dataset",
        local_dir=DATA_DIR,
    )
    return shard_file


def download_shards(num_shards: int, num_workers: int):
    """Download the specified number of shards using parallel workers."""
    os.makedirs(DATA_DIR, exist_ok=True)

    shard_files = get_shard_files()
    total_available = len(shard_files)

    if num_shards > total_available:
        print(f"Warning: Requested {num_shards} shards but only {total_available} available.")
        num_shards = total_available

    files_to_download = shard_files[:num_shards]
    print(f"Downloading {num_shards} shard(s) with {num_workers} workers...")

    completed = 0
    with ThreadPoolExecutor(max_workers=num_workers) as executor:
        futures = {executor.submit(download_shard, f): f for f in files_to_download}
        for future in as_completed(futures):
            completed += 1
            shard_file = future.result()
            print(f"[{completed}/{num_shards}] Downloaded {shard_file}")

    print(f"Done. Downloaded {num_shards} shard(s) to {DATA_DIR}/")


def main():
    parser = argparse.ArgumentParser(
        description="Download pretraining data shards from fineweb-edu-100b-shuffle"
    )
    parser.add_argument(
        "--num_shards",
        type=int,
        default=1,
        help="Number of shards to download (default: 1)",
    )
    parser.add_argument(
        "--num_workers",
        type=int,
        default=4,
        help="Number of parallel download workers (default: 4)",
    )
    args = parser.parse_args()

    download_shards(args.num_shards, args.num_workers)


if __name__ == "__main__":
    main()
