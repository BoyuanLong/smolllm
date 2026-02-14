"""Efficient data loading pipeline with train/eval split and prefetching."""

from __future__ import annotations

import logging
import queue
import random
import threading
import time
from collections import deque
from pathlib import Path

import pyarrow.parquet as pq
import torch

from smolllm.tokenizer import TiktokenTokenizer

logger = logging.getLogger("train")


def split_shards(
    data_dir: str, num_shards: int | None = None
) -> tuple[list[Path], list[Path]]:
    """Split parquet shards into train and eval sets.

    All files except the last go to train, the last file goes to eval.
    If only 1 file is available, it is used for both (with a warning).

    Returns:
        (train_files, eval_files)
    """
    data_path = Path(data_dir)
    files = sorted(data_path.glob("*.parquet"))

    if not files:
        raise ValueError(f"No parquet files found in {data_dir}")

    if num_shards is not None:
        files = files[:num_shards]

    if len(files) == 1:
        logger.warning(
            "Only 1 shard available — using it for both train and eval. "
            "Use --num_shards >= 2 for a proper split."
        )
        return files, files

    return files[:-1], files[-1:]


class TokenBuffer:
    """Reads parquet files and serves contiguous token chunks.

    Batch-tokenizes documents via encode_batch() and flattens into a single
    1-D tensor. Serves chunks via get_contiguous(n) with zero per-sample
    allocation.
    """

    def __init__(
        self,
        files: list[Path],
        tokenizer: TiktokenTokenizer,
        shuffle: bool = False,
    ):
        self.files = list(files)
        self.tokenizer = tokenizer
        self.shuffle = shuffle
        self._bos_id: int = tokenizer.special_tokens["<|bos|>"]
        self._eos_id: int = tokenizer.special_tokens["<|eos|>"]

        self._buffer = torch.tensor([], dtype=torch.long)
        self._file_iter: iter | None = None
        self._batch_iter: iter | None = None
        self._exhausted = False

        # Timing stats (accumulated seconds)
        self.timing = {
            "parquet_read": 0.0,
            "tokenize": 0.0,
            "buffer_build": 0.0,
        }

        self._start_file_iter()

    def _start_file_iter(self) -> None:
        """Initialize or restart iteration over files."""
        files = list(self.files)
        if self.shuffle:
            random.shuffle(files)
        self._file_iter = iter(files)
        self._batch_iter = None
        self._exhausted = False

    def _next_parquet_batch(self) -> list[str] | None:
        """Get the next batch of texts from parquet files.

        Returns None when all files are exhausted.
        """
        while True:
            # Try current batch iterator
            if self._batch_iter is not None:
                try:
                    t0 = time.perf_counter()
                    batch = next(self._batch_iter)
                    texts = batch["text"].to_pylist()
                    self.timing["parquet_read"] += time.perf_counter() - t0
                    if self.shuffle:
                        random.shuffle(texts)
                    return [t for t in texts if t]
                except StopIteration:
                    self._batch_iter = None

            # Try next file
            if self._file_iter is not None:
                try:
                    f = next(self._file_iter)
                    pf = pq.ParquetFile(f)
                    self._batch_iter = iter(
                        pf.iter_batches(batch_size=1000, columns=["text"])
                    )
                    continue
                except StopIteration:
                    self._file_iter = None

            # All files exhausted
            return None

    def _refill(self) -> bool:
        """Refill the buffer from the next parquet batch.

        Returns True if new tokens were added, False if exhausted.
        """
        texts = self._next_parquet_batch()
        if texts is None:
            self._exhausted = True
            return False

        t0 = time.perf_counter()
        token_lists = self.tokenizer.encode_batch(texts)
        self.timing["tokenize"] += time.perf_counter() - t0

        t0 = time.perf_counter()
        # Flatten all token lists into a single 1-D tensor, prepending <|bos|> and appending <|eos|> per document
        bos = self._bos_id
        eos = self._eos_id
        flat: list[int] = []
        for tl in token_lists:
            flat.append(bos)
            flat.extend(tl)
            flat.append(eos)
        new_tokens = torch.tensor(flat, dtype=torch.long)
        # Concatenate with leftover buffer
        if len(self._buffer) > 0:
            self._buffer = torch.cat([self._buffer, new_tokens])
        else:
            self._buffer = new_tokens
        self.timing["buffer_build"] += time.perf_counter() - t0

        return True

    def get_contiguous(self, n: int) -> torch.Tensor | None:
        """Get a contiguous chunk of n tokens.

        Returns a 1-D tensor of length n, or None if not enough tokens
        remain (only when all files are exhausted).
        """
        while len(self._buffer) < n:
            if not self._refill():
                return None  # exhausted

        chunk = self._buffer[:n]
        self._buffer = self._buffer[n:]
        return chunk

    def reset(self) -> None:
        """Reset to iterate from the beginning."""
        self._buffer = torch.tensor([], dtype=torch.long)
        self._start_file_iter()

    @property
    def exhausted(self) -> bool:
        return self._exhausted and len(self._buffer) == 0


class DataLoader:
    """Produces (x, y) batches from a TokenBuffer.

    Each batch is formed by slicing a contiguous chunk of B*T+1 tokens
    and reshaping — zero-copy, no torch.stack().
    """

    def __init__(
        self,
        files: list[Path],
        tokenizer: TiktokenTokenizer,
        block_size: int,
        batch_size: int,
        device: torch.device,
        shuffle: bool = False,
        infinite: bool = False,
    ):
        self.block_size = block_size
        self.batch_size = batch_size
        self.device = device
        self.infinite = infinite
        self.use_pin_memory = device.type == "cuda"

        self.buffer = TokenBuffer(files, tokenizer, shuffle=shuffle)

        # Per-batch timing
        self._timing = {
            "get_contiguous": deque(maxlen=100),
            "to_device": deque(maxlen=100),
            "total": deque(maxlen=100),
        }

    def _mask_special_tokens(self, y: torch.Tensor) -> torch.Tensor:
        """Mask BOS tokens in targets by setting them to -1.

        Args:
            y: Target tensor of shape (B, T)

        Returns:
            Masked tensor where BOS positions are set to -1 (ignored by cross_entropy)
        """
        bos_id = self.buffer._bos_id
        y_masked = y.clone()
        y_masked[y == bos_id] = -1
        return y_masked

    def get_batch(self) -> tuple[torch.Tensor, torch.Tensor] | None:
        """Get a single (x, y) batch.

        Returns None if data is exhausted (only when infinite=False).
        """
        t_total = time.perf_counter()
        n = self.batch_size * self.block_size + 1

        t0 = time.perf_counter()
        chunk = self.buffer.get_contiguous(n)
        self._timing["get_contiguous"].append(time.perf_counter() - t0)

        if chunk is None:
            if self.infinite:
                self.buffer.reset()
                t0 = time.perf_counter()
                chunk = self.buffer.get_contiguous(n)
                self._timing["get_contiguous"].append(time.perf_counter() - t0)
                if chunk is None:
                    raise RuntimeError("Cannot produce a batch even after reset")
            else:
                return None

        B, T = self.batch_size, self.block_size
        x = chunk[:-1].reshape(B, T)
        y = chunk[1:].reshape(B, T)
        y = self._mask_special_tokens(y)

        t0 = time.perf_counter()
        if self.use_pin_memory:
            x = x.pin_memory()
            y = y.pin_memory()
        x = x.to(self.device, non_blocking=True)
        y = y.to(self.device, non_blocking=True)
        self._timing["to_device"].append(time.perf_counter() - t0)

        self._timing["total"].append(time.perf_counter() - t_total)
        return x, y

    def reset(self) -> None:
        """Reset the loader to start from the beginning."""
        self.buffer.reset()

    def __iter__(self):
        return self

    def __next__(self) -> tuple[torch.Tensor, torch.Tensor]:
        result = self.get_batch()
        if result is None:
            raise StopIteration
        return result

    def get_timing_summary(self) -> str:
        """Format timing summary as a string."""
        def _avg(d: deque) -> float:
            return (sum(d) / len(d) * 1000) if d else 0.0

        gc_ms = _avg(self._timing["get_contiguous"])
        dev_ms = _avg(self._timing["to_device"])
        total_ms = _avg(self._timing["total"])

        buf = self.buffer.timing
        pq_s = buf["parquet_read"]
        tok_s = buf["tokenize"]
        build_s = buf["buffer_build"]

        return (
            f"get_batch {total_ms:.1f}ms = "
            f"get_contiguous {gc_ms:.1f} + to_device {dev_ms:.1f} | "
            f"cumulative: parquet {pq_s*1000:.1f}ms, "
            f"tokenize {tok_s*1000:.1f}ms, "
            f"buffer_build {build_s*1000:.1f}ms"
        )


class PrefetchDataLoader:
    """Wraps a DataLoader with background prefetching via a daemon thread.

    A single thread calls loader.get_batch() and puts results on a queue,
    overlapping data loading with GPU compute. Threading works well here
    because parquet I/O releases the GIL.
    """

    def __init__(self, loader: DataLoader, queue_size: int = 2):
        self.loader = loader
        self._queue: queue.Queue = queue.Queue(maxsize=queue_size)
        self._stop_event = threading.Event()
        self._thread = threading.Thread(target=self._prefetch_loop, daemon=True)
        self._thread.start()

    def _prefetch_loop(self) -> None:
        """Background loop that fills the queue with batches."""
        while not self._stop_event.is_set():
            try:
                batch = self.loader.get_batch()
                if batch is None:
                    # Signal exhaustion
                    self._queue.put(None, timeout=1.0)
                    break
                self._queue.put(batch, timeout=1.0)
            except queue.Full:
                if self._stop_event.is_set():
                    break
                continue

    def get_batch(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Get the next prefetched batch."""
        result = self._queue.get()
        if result is None:
            raise StopIteration("Data exhausted")
        return result

    def reset(self) -> None:
        """Reset the loader and restart prefetching."""
        self.stop()
        self.loader.reset()
        self._stop_event = threading.Event()
        self._queue = queue.Queue(maxsize=self._queue.maxsize)
        self._thread = threading.Thread(target=self._prefetch_loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        """Stop the prefetch thread."""
        self._stop_event.set()
        # Drain the queue so the thread doesn't block on put()
        while not self._queue.empty():
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break
        self._thread.join(timeout=5.0)

    def get_timing_summary(self) -> str:
        """Delegate to underlying loader."""
        return self.loader.get_timing_summary()


def create_train_loader(
    config,
    tokenizer: TiktokenTokenizer,
    device: torch.device,
    train_files: list[Path],
) -> PrefetchDataLoader:
    """Create a prefetching training data loader."""
    loader = DataLoader(
        files=train_files,
        tokenizer=tokenizer,
        block_size=config.block_size,
        batch_size=config.batch_size,
        device=device,
        shuffle=True,
        infinite=True,
    )
    return PrefetchDataLoader(loader)


def create_eval_loader(
    config,
    tokenizer: TiktokenTokenizer,
    device: torch.device,
    eval_files: list[Path],
) -> DataLoader:
    """Create an eval data loader (single pass, no prefetch)."""
    return DataLoader(
        files=eval_files,
        tokenizer=tokenizer,
        block_size=config.block_size,
        batch_size=config.batch_size,
        device=device,
        shuffle=False,
        infinite=False,
    )
