#!/usr/bin/env python3
"""Training script for GPT pretraining on fineweb-edu dataset."""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from collections import deque
from collections.abc import Iterator
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import random

import pyarrow.parquet as pq
import torch
from torch.utils.data import DataLoader, IterableDataset

from smolllm.model import GPT, GPTConfig
from smolllm.profiler import ProfileConfig, ProfilerManager
from smolllm.tokenizer import Tokenizer


def setup_logging(checkpoint_dir: Path, log_file: str = "train.log") -> logging.Logger:
    """Setup logging to both console and file."""
    logger = logging.getLogger("train")
    logger.setLevel(logging.INFO)
    logger.handlers = []  # Clear existing handlers

    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.INFO)
    console_format = logging.Formatter("%(message)s")
    console_handler.setFormatter(console_format)
    logger.addHandler(console_handler)

    # File handler
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    file_handler = logging.FileHandler(checkpoint_dir / log_file)
    file_handler.setLevel(logging.INFO)
    file_format = logging.Formatter("%(asctime)s | %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    file_handler.setFormatter(file_format)
    logger.addHandler(file_handler)

    return logger


class RunningAverage:
    """Track running average of a value."""

    def __init__(self, window_size: int = 100):
        self.window_size = window_size
        self.values: deque[float] = deque(maxlen=window_size)

    def update(self, value: float) -> None:
        self.values.append(value)

    def average(self) -> float:
        if not self.values:
            return 0.0
        return sum(self.values) / len(self.values)


class Timer:
    """Context manager for timing code blocks."""

    def __init__(self, sync_gpu: bool = False, device: torch.device | None = None):
        self.sync_gpu = sync_gpu
        self.device = device
        self.elapsed: float = 0.0

    def _sync(self) -> None:
        if not self.sync_gpu:
            return
        if self.device is not None:
            if self.device.type == "cuda":
                torch.cuda.synchronize()
            elif self.device.type == "mps":
                torch.mps.synchronize()
        elif torch.cuda.is_available():
            torch.cuda.synchronize()
        elif torch.backends.mps.is_available():
            torch.mps.synchronize()

    def __enter__(self) -> "Timer":
        self._sync()
        self.start = time.perf_counter()
        return self

    def __exit__(self, *args) -> None:
        self._sync()
        self.elapsed = time.perf_counter() - self.start


class LatencyTracker:
    """Track latencies for different parts of training."""

    def __init__(self, window_size: int = 100, device: torch.device | None = None):
        self.device = device
        self.sync_gpu = device is not None and device.type in ("cuda", "mps")
        self.timings: dict[str, RunningAverage] = {
            "data": RunningAverage(window_size),
            "forward": RunningAverage(window_size),
            "backward": RunningAverage(window_size),
            "clip_grad": RunningAverage(window_size),
            "optimizer": RunningAverage(window_size),
            "loss_item": RunningAverage(window_size),  # time to sync loss value
            "total": RunningAverage(window_size),
        }

    def timer(self) -> Timer:
        return Timer(sync_gpu=self.sync_gpu, device=self.device)

    def update(self, name: str, elapsed: float) -> None:
        if name in self.timings:
            self.timings[name].update(elapsed * 1000)  # Convert to ms

    def get_summary(self) -> dict[str, float]:
        """Get average timings in milliseconds."""
        return {name: avg.average() for name, avg in self.timings.items()}

    def format_summary(self) -> str:
        """Format timing summary as a string."""
        summary = self.get_summary()
        total = summary.get("total", 1.0)
        parts = []
        for name in ["data", "forward", "backward", "loss_item", "clip_grad", "optimizer"]:
            ms = summary.get(name, 0.0)
            pct = (ms / total * 100) if total > 0 else 0
            parts.append(f"{name}: {ms:.1f}ms ({pct:.0f}%)")
        return " | ".join(parts)


@dataclass
class TrainConfig:
    """Training configuration."""

    # data
    data_dir: str = "data"
    tokenizer_path: str = "checkpoints/tokenizer.json"
    num_shards: int | None = None  # None = use all available

    # model
    block_size: int = 512  # max sequence length
    n_layer: int = 6  # depth
    n_head: int = 6
    n_embd: int = 384  # head_dim (64) * n_head (6)
    dropout: float = 0.0  # no dropout for pretraining

    # training
    batch_size: int = 32  # device batch size
    total_batch_size: int = 16384  # total batch size in tokens (for gradient accumulation)
    learning_rate: float = 3e-4
    weight_decay: float = 0.1
    max_iters: int = 5000
    warmup_iters: int = 100
    lr_decay_iters: int | None = None  # None = max_iters
    min_lr: float = 3e-5

    # logging
    log_interval: int = 10
    eval_interval: int = 100
    eval_tokens: int = 524288  # tokens to use for evaluation
    checkpoint_dir: str = "checkpoints"
    sample_interval: int = 100  # generate samples every N iters
    sample_tokens: int = 100  # tokens to generate for samples

    # device
    device: str = "auto"

    # wandb
    wandb_project: str = "smolllm"
    wandb_run_name: str | None = None
    no_wandb: bool = False

    # profiling
    profile: bool = False
    profile_wait_steps: int = 5
    profile_warmup_steps: int = 3
    profile_active_steps: int = 5
    profile_output_dir: str = "profile_logs"

    @property
    def tokens_per_batch(self) -> int:
        """Tokens per micro batch."""
        return self.batch_size * self.block_size

    @property
    def gradient_accumulation_steps(self) -> int:
        """Number of gradient accumulation steps."""
        return max(1, self.total_batch_size // self.tokens_per_batch)

    @property
    def eval_iters(self) -> int:
        """Number of evaluation iterations."""
        return max(1, self.eval_tokens // self.tokens_per_batch)

    def get_profile_config(self) -> ProfileConfig:
        """Create ProfileConfig from training config."""
        return ProfileConfig(
            enabled=self.profile,
            wait_steps=self.profile_wait_steps,
            warmup_steps=self.profile_warmup_steps,
            active_steps=self.profile_active_steps,
            output_dir=self.profile_output_dir,
        )


class StreamingTextDataset(IterableDataset):
    """Streaming dataset that tokenizes and chunks text into fixed-size blocks.

    Streams data from parquet files without loading everything into memory.
    Supports document-level shuffling within a buffer.
    """

    def __init__(
        self,
        data_dir: str,
        tokenizer: Tokenizer,
        block_size: int,
        batch_size: int,
        num_shards: int | None = None,
        shuffle: bool = True,
        shuffle_buffer_size: int = 10000,
        seed: int | None = None,
    ):
        self.tokenizer = tokenizer
        self.block_size = block_size
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.shuffle_buffer_size = shuffle_buffer_size
        self.seed = seed

        # Find parquet files
        data_path = Path(data_dir)
        self.parquet_files = sorted(data_path.glob("*.parquet"))

        if not self.parquet_files:
            raise ValueError(f"No parquet files found in {data_dir}")

        if num_shards is not None:
            self.parquet_files = self.parquet_files[:num_shards]

        # Timing stats (accumulated totals for summary)
        self.timing = {
            "parquet_read": 0.0,
            "tokenize": 0.0,
            "tensor_create": 0.0,
            "n_docs": 0,
            "n_samples": 0,
        }
        # Per-batch timing (reset after each read)
        self._batch_timing = {
            "parquet_read": 0.0,
            "tokenize": 0.0,
            "tensor_create": 0.0,
        }

    def _document_iterator(self) -> Iterator[str]:
        """Iterate over documents from parquet files."""
        files = list(self.parquet_files)
        if self.shuffle:
            random.shuffle(files)

        for pf in files:
            # Read in batches to avoid loading entire file
            parquet_file = pq.ParquetFile(pf)
            for batch in parquet_file.iter_batches(batch_size=1000, columns=["text"]):
                t0 = time.perf_counter()
                texts = batch["text"].to_pylist()
                elapsed = time.perf_counter() - t0
                self.timing["parquet_read"] += elapsed
                self._batch_timing["parquet_read"] += elapsed

                if self.shuffle:
                    random.shuffle(texts)
                for text in texts:
                    if text:
                        self.timing["n_docs"] += 1
                        yield text

    def _shuffled_document_iterator(self) -> Iterator[str]:
        """Iterate over documents with shuffle buffer."""
        buffer: list[str] = []
        doc_iter = self._document_iterator()

        # Fill initial buffer
        for doc in doc_iter:
            buffer.append(doc)
            if len(buffer) >= self.shuffle_buffer_size:
                break

        # Yield from buffer while refilling
        while buffer:
            # Pick random document from buffer
            idx = random.randint(0, len(buffer) - 1)
            yield buffer[idx]

            # Try to refill
            try:
                buffer[idx] = next(doc_iter)
            except StopIteration:
                # No more documents, remove this slot
                buffer.pop(idx)

    def _token_iterator(self) -> Iterator[int]:
        """Iterate over tokens from documents."""
        if self.shuffle:
            doc_iter = self._shuffled_document_iterator()
        else:
            doc_iter = self._document_iterator()

        for doc in doc_iter:
            t0 = time.perf_counter()
            tokens = self.tokenizer.encode(doc)
            elapsed = time.perf_counter() - t0
            self.timing["tokenize"] += elapsed
            self._batch_timing["tokenize"] += elapsed
            yield from tokens

    def __iter__(self) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
        """Yield (input, target) pairs of shape (block_size,)."""
        # Set seed for reproducibility if provided
        if self.seed is not None:
            random.seed(self.seed)

        # Buffer to accumulate tokens
        token_buffer: list[int] = []

        for token in self._token_iterator():
            token_buffer.append(token)

            # When we have enough tokens for a block + 1 (for target shift)
            while len(token_buffer) >= self.block_size + 1:
                t0 = time.perf_counter()
                x = torch.tensor(token_buffer[: self.block_size], dtype=torch.long)
                y = torch.tensor(token_buffer[1 : self.block_size + 1], dtype=torch.long)
                elapsed = time.perf_counter() - t0
                self.timing["tensor_create"] += elapsed
                self._batch_timing["tensor_create"] += elapsed
                self.timing["n_samples"] += 1
                yield x, y

                # Slide by block_size (non-overlapping blocks for efficiency)
                token_buffer = token_buffer[self.block_size :]

    def get_batch_timing(self) -> dict[str, float]:
        """Get timing for current batch and reset."""
        timing = {k: v * 1000 for k, v in self._batch_timing.items()}  # to ms
        self._batch_timing = {"parquet_read": 0.0, "tokenize": 0.0, "tensor_create": 0.0}
        return timing

    def get_timing_summary(self) -> str:
        """Get cumulative timing summary."""
        return (
            f"parquet {self.timing['parquet_read']*1000:.1f}ms | "
            f"tokenize {self.timing['tokenize']*1000:.1f}ms | "
            f"tensor {self.timing['tensor_create']*1000:.1f}ms | "
            f"docs {self.timing['n_docs']} | samples {self.timing['n_samples']}"
        )


class BatchIterator:
    """Wraps a streaming dataset to yield batches."""

    def __init__(
        self,
        dataset: StreamingTextDataset,
        batch_size: int,
        device: torch.device,
    ):
        self.dataset = dataset
        self.batch_size = batch_size
        self.device = device
        self._iterator: Iterator[tuple[torch.Tensor, torch.Tensor]] | None = None

        # Detailed timing for data loading
        self.timing = {
            "iter_next": RunningAverage(100),  # Time to get next sample from iterator
            "stack": RunningAverage(100),       # Time to stack tensors
            "to_device": RunningAverage(100),   # Time to move to device
            # Breakdown of iter_next
            "parquet": RunningAverage(100),
            "tokenize": RunningAverage(100),
            "tensor_create": RunningAverage(100),
        }

    def _get_iterator(self) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
        """Get or create the dataset iterator."""
        if self._iterator is None:
            self._iterator = iter(self.dataset)
        return self._iterator

    def reset(self) -> None:
        """Reset the iterator to start from the beginning."""
        self._iterator = None

    def get_batch(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Get a batch of (input, target) tensors."""
        iterator = self._get_iterator()

        xs: list[torch.Tensor] = []
        ys: list[torch.Tensor] = []

        # Time getting samples from iterator (includes tokenization)
        t0 = time.perf_counter()
        try:
            for _ in range(self.batch_size):
                x, y = next(iterator)
                xs.append(x)
                ys.append(y)
        except StopIteration:
            # Reset and continue if we run out of data
            self.reset()
            iterator = self._get_iterator()
            while len(xs) < self.batch_size:
                x, y = next(iterator)
                xs.append(x)
                ys.append(y)
        self.timing["iter_next"].update((time.perf_counter() - t0) * 1000)

        # Get breakdown from dataset
        batch_timing = self.dataset.get_batch_timing()
        self.timing["parquet"].update(batch_timing["parquet_read"])
        self.timing["tokenize"].update(batch_timing["tokenize"])
        self.timing["tensor_create"].update(batch_timing["tensor_create"])

        # Time stacking tensors
        t0 = time.perf_counter()
        x_batch = torch.stack(xs)
        y_batch = torch.stack(ys)
        self.timing["stack"].update((time.perf_counter() - t0) * 1000)

        # Time moving to device
        t0 = time.perf_counter()
        x_batch = x_batch.to(self.device)
        y_batch = y_batch.to(self.device)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        self.timing["to_device"].update((time.perf_counter() - t0) * 1000)

        return x_batch, y_batch

    def get_timing_summary(self) -> str:
        """Get formatted timing summary."""
        iter_ms = self.timing["iter_next"].average()
        stack_ms = self.timing["stack"].average()
        device_ms = self.timing["to_device"].average()
        total_ms = iter_ms + stack_ms + device_ms

        # Breakdown of iter_next
        parquet_ms = self.timing["parquet"].average()
        tokenize_ms = self.timing["tokenize"].average()
        tensor_ms = self.timing["tensor_create"].average()

        return (
            f"get_batch {total_ms:.1f}ms = "
            f"[parquet {parquet_ms:.1f} + tokenize {tokenize_ms:.1f} + tensor {tensor_ms:.1f}] + "
            f"stack {stack_ms:.1f} + to_device {device_ms:.1f}"
        )


def get_lr(it: int, config: TrainConfig) -> float:
    """Learning rate schedule with warmup and cosine decay."""
    lr_decay_iters = config.lr_decay_iters or config.max_iters

    # warmup
    if it < config.warmup_iters:
        return config.learning_rate * it / config.warmup_iters

    # after decay, return min lr
    if it > lr_decay_iters:
        return config.min_lr

    # cosine decay
    decay_ratio = (it - config.warmup_iters) / (lr_decay_iters - config.warmup_iters)
    coeff = 0.5 * (1.0 + torch.cos(torch.tensor(torch.pi * decay_ratio)))
    return config.min_lr + coeff * (config.learning_rate - config.min_lr)


@torch.no_grad()
def estimate_loss(
    model: GPT,
    batch_iterator: BatchIterator,
    config: TrainConfig,
) -> float:
    """Estimate loss over eval_iters batches."""
    model.eval()
    losses = []

    for _ in range(config.eval_iters):
        x, y = batch_iterator.get_batch()
        _, loss = model(x, y)
        losses.append(loss.item())

    model.train()
    return sum(losses) / len(losses)


@torch.no_grad()
def generate_sample(
    model: GPT,
    tokenizer: Tokenizer,
    device: torch.device,
    prompt: str = "The",
    max_tokens: int = 100,
) -> str:
    """Generate a text sample from the model."""
    model.eval()

    # Encode prompt
    tokens = tokenizer.encode(prompt)
    x = torch.tensor([tokens], dtype=torch.long, device=device)

    # Generate
    y = model.generate(x, max_new_tokens=max_tokens, temperature=0.8, top_k=40)

    # Decode
    output = tokenizer.decode(y[0].tolist())
    model.train()
    return output


def format_time(seconds: float) -> str:
    """Format seconds into human readable string."""
    if seconds < 60:
        return f"{seconds:.0f}s"
    elif seconds < 3600:
        return f"{seconds / 60:.1f}m"
    else:
        return f"{seconds / 3600:.1f}h"


def get_gpu_memory_info() -> str | None:
    """Get GPU memory usage info if available."""
    if torch.cuda.is_available():
        allocated = torch.cuda.memory_allocated() / 1024**3
        reserved = torch.cuda.memory_reserved() / 1024**3
        return f"GPU mem: {allocated:.1f}GB used / {reserved:.1f}GB reserved"
    return None


def get_gpu_utilization() -> tuple[float, float, float, float] | None:
    """Get GPU utilization and memory info.

    Returns (gpu_util%, mem_used_gb, mem_total_gb, mem_util%) or None if unavailable.
    """
    if not torch.cuda.is_available():
        return None

    try:
        import subprocess
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=1.0
        )
        if result.returncode == 0:
            line = result.stdout.strip().split("\n")[0]  # First GPU
            parts = [p.strip() for p in line.split(",")]
            gpu_util = float(parts[0])
            mem_used = float(parts[1]) / 1024  # MB to GB
            mem_total = float(parts[2]) / 1024
            mem_util = (mem_used / mem_total) * 100 if mem_total > 0 else 0
            return gpu_util, mem_used, mem_total, mem_util
    except (subprocess.TimeoutExpired, FileNotFoundError, ValueError, IndexError):
        pass

    # Fallback to torch memory info only
    allocated = torch.cuda.memory_allocated() / 1024**3
    reserved = torch.cuda.memory_reserved() / 1024**3
    return None, allocated, reserved, 0.0


def train(config: TrainConfig) -> None:
    """Main training loop."""
    # Setup checkpoint directory and logging
    checkpoint_dir = Path(config.checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logging(checkpoint_dir)

    # Log start time
    start_time = datetime.now()
    logger.info("=" * 70)
    logger.info(f"Training started at {start_time.strftime('%Y-%m-%d %H:%M:%S')}")
    logger.info("=" * 70)

    # Device setup
    if config.device == "auto":
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")
    else:
        device = torch.device(config.device)
    logger.info(f"Device: {device}")

    # Load tokenizer
    logger.info(f"Loading tokenizer from {config.tokenizer_path}")
    tokenizer = Tokenizer.load(config.tokenizer_path)
    vocab_size = len(tokenizer.vocab)
    logger.info(f"Vocab size: {vocab_size:,}")

    # Create streaming dataset
    dataset = StreamingTextDataset(
        config.data_dir,
        tokenizer,
        config.block_size,
        config.batch_size,
        config.num_shards,
        shuffle=False,
    )
    logger.info(f"Streaming from {len(dataset.parquet_files)} shard(s)")

    # Create model
    model_config = GPTConfig(
        vocab_size=vocab_size,
        block_size=config.block_size,
        n_layer=config.n_layer,
        n_head=config.n_head,
        n_embd=config.n_embd,
        dropout=config.dropout,
    )
    model = GPT(model_config).to(device)

    # Compile model
    torch.set_float32_matmul_precision("high")
    logger.info("Compiling model with torch.compile...")
    model = torch.compile(model)

    # Log model info
    logger.info("-" * 70)
    logger.info("Model configuration:")
    logger.info(f"  Layers: {config.n_layer}, Heads: {config.n_head}, Embed dim: {config.n_embd}")
    logger.info(f"  Block size: {config.block_size}, Vocab size: {vocab_size:,}")
    logger.info(f"  Parameters: {model.get_num_params():,} ({model.get_num_params() / 1e6:.2f}M)")
    logger.info("-" * 70)

    # Initialize W&B
    use_wandb = not config.no_wandb
    if use_wandb:
        import wandb

        wandb.init(
            project=config.wandb_project,
            name=config.wandb_run_name,
            config=asdict(config),
        )
        wandb.summary["parameters"] = model.get_num_params()
        logger.info(f"W&B run: {wandb.run.url}")
    else:
        wandb = None

    # Log training config
    grad_accum_steps = config.gradient_accumulation_steps
    tokens_per_iter = config.tokens_per_batch * grad_accum_steps
    logger.info("Training configuration:")
    logger.info(f"  Device batch size: {config.batch_size}, Block size: {config.block_size}")
    logger.info(f"  Gradient accumulation steps: {grad_accum_steps}")
    logger.info(f"  Total batch size: {tokens_per_iter:,} tokens/iter")
    logger.info(f"  Max iters: {config.max_iters:,}")
    logger.info(f"  Learning rate: {config.learning_rate:.2e} -> {config.min_lr:.2e}")
    logger.info(f"  Warmup iters: {config.warmup_iters}, Weight decay: {config.weight_decay}")
    total_tokens = tokens_per_iter * config.max_iters
    logger.info(f"  Total tokens: {total_tokens:,} ({total_tokens / 1e9:.2f}B)")
    logger.info(f"  Eval every: {config.eval_interval} iters ({config.eval_iters} batches, {config.eval_tokens:,} tokens)")
    logger.info("-" * 70)

    # Optimizer
    decay_params = []
    no_decay_params = []
    for name, param in model.named_parameters():
        if param.requires_grad:
            if param.dim() >= 2:
                decay_params.append(param)
            else:
                no_decay_params.append(param)

    logger.info(f"Optimizer: AdamW with {len(decay_params)} decay params, {len(no_decay_params)} no-decay params")

    optim_groups = [
        {"params": decay_params, "weight_decay": config.weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]
    optimizer = torch.optim.AdamW(optim_groups, lr=config.learning_rate, betas=(0.9, 0.95))

    # Save config
    with open(checkpoint_dir / "train_config.json", "w") as f:
        json.dump(asdict(config), f, indent=2)
    with open(checkpoint_dir / "model_config.json", "w") as f:
        json.dump(asdict(model_config), f, indent=2)

    # Create batch iterator
    batch_iterator = BatchIterator(dataset, config.batch_size, device)

    # Setup profiler if enabled
    profile_config = config.get_profile_config()
    profiler_manager: ProfilerManager | None = None
    if profile_config.enabled:
        profiler_manager = ProfilerManager(config=profile_config, device=device)
        logger.info("-" * 70)
        logger.info("Profiling configuration:")
        logger.info(f"  Wait steps: {profile_config.wait_steps}")
        logger.info(f"  Warmup steps: {profile_config.warmup_steps}")
        logger.info(f"  Active steps: {profile_config.active_steps}")
        logger.info(f"  Total profiled steps: {profile_config.total_steps}")
        logger.info(f"  Output directory: {profile_config.output_dir}")
        logger.info("-" * 70)

    # Training state
    logger.info("")
    logger.info("Starting training...")
    logger.info("")

    model.train()
    best_loss = float("inf")
    train_start = time.time()
    iter_start = time.time()

    # Running averages
    loss_avg = RunningAverage(window_size=100)
    tokens_per_sec_avg = RunningAverage(window_size=100)

    # Latency tracking (sync GPU for accurate timing)
    latency = LatencyTracker(window_size=100, device=device)

    # Gradient accumulation setup
    grad_accum_steps = config.gradient_accumulation_steps

    # Create profiler context (use nullcontext if profiling is disabled)
    profiler_context = profiler_manager.create_profiler() if profiler_manager else nullcontext()

    with profiler_context:
        for iter_num in range(config.max_iters):
            with latency.timer() as total_timer:
                # Update learning rate
                lr = get_lr(iter_num, config)
                for param_group in optimizer.param_groups:
                    param_group["lr"] = lr

                # Gradient accumulation loop
                optimizer.zero_grad(set_to_none=True)
                accum_loss = 0.0
                data_time = 0.0
                forward_time = 0.0
                backward_time = 0.0
                loss_item_time = 0.0

                for micro_step in range(grad_accum_steps):
                    # Data loading
                    with latency.timer() as t:
                        x, y = batch_iterator.get_batch()
                    data_time += t.elapsed

                    # Forward pass
                    with latency.timer() as t:
                        _, loss = model(x, y)
                    forward_time += t.elapsed

                    # Backward pass
                    with latency.timer() as t:
                        scaled_loss = loss / grad_accum_steps
                        scaled_loss.backward()
                    backward_time += t.elapsed

                    # Loss sync (forces GPU sync)
                    with latency.timer() as t:
                        accum_loss += loss.item()
                    loss_item_time += t.elapsed

                # Update timing averages
                latency.update("data", data_time)
                latency.update("forward", forward_time)
                latency.update("backward", backward_time)
                latency.update("loss_item", loss_item_time)

                # Average loss over accumulation steps
                accum_loss = accum_loss / grad_accum_steps

                # Gradient clipping
                with latency.timer() as t:
                    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                latency.update("clip_grad", t.elapsed)

                # Optimizer step
                with latency.timer() as t:
                    optimizer.step()
                latency.update("optimizer", t.elapsed)

            latency.update("total", total_timer.elapsed)

            # Step the profiler after each training iteration
            if profiler_manager is not None:
                profiler_manager.step()
                if profiler_manager.is_complete:
                    logger.info(f"Profiling complete at iter {iter_num}, stopping early.")
                    break

            # Update running averages
            loss_avg.update(accum_loss)

            # Logging
            if iter_num % config.log_interval == 0:
                iter_end = time.time()
                dt = iter_end - iter_start
                iter_start = iter_end

                # Tokens per second includes all accumulation steps
                tokens_per_iter = config.tokens_per_batch * grad_accum_steps
                tokens_per_sec = tokens_per_iter * config.log_interval / dt if dt > 0 else 0
                tokens_per_sec_avg.update(tokens_per_sec)

                # Progress info
                progress = (iter_num + 1) / config.max_iters * 100
                elapsed = iter_end - train_start
                if iter_num > 0:
                    eta = elapsed / iter_num * (config.max_iters - iter_num)
                else:
                    eta = 0

                # Build log message
                msg = (
                    f"iter {iter_num:5d}/{config.max_iters} ({progress:5.1f}%) | "
                    f"loss {accum_loss:.4f} (avg {loss_avg.average():.4f}) | "
                    f"grad {grad_norm:.2f} | lr {lr:.2e} | "
                    f"{tokens_per_sec:,.0f} tok/s | "
                    f"elapsed {format_time(elapsed)} | ETA {format_time(eta)}"
                )
                logger.info(msg)

                # Log detailed timing breakdown
                timing = latency.get_summary()
                total_ms = timing["total"]
                accounted = timing['data'] + timing['forward'] + timing['backward'] + timing['loss_item'] + timing['clip_grad'] + timing['optimizer']
                other_ms = total_ms - accounted
                logger.info(
                    f"  time: data {timing['data']:.1f} | fwd {timing['forward']:.1f} | "
                    f"bwd {timing['backward']:.1f} | loss_sync {timing['loss_item']:.1f} | "
                    f"clip {timing['clip_grad']:.1f} | opt {timing['optimizer']:.1f} | "
                    f"other {other_ms:.1f} | total {total_ms:.1f}ms"
                )

                # Log detailed data loading breakdown
                logger.info(f"  data: {batch_iterator.get_timing_summary()}")

                # Log dataset-level timing every 100 iters
                if iter_num > 0 and iter_num % 100 == 0:
                    logger.info(f"  dataset (cumulative): {dataset.get_timing_summary()}")

                # Log GPU utilization
                gpu_info = get_gpu_utilization()
                if gpu_info:
                    gpu_util, mem_used, mem_total, mem_util = gpu_info
                    if gpu_util is not None:
                        logger.info(
                            f"  gpu: util {gpu_util:.0f}% | mem {mem_used:.1f}/{mem_total:.1f}GB ({mem_util:.0f}%)"
                        )
                    else:
                        logger.info(f"  gpu: mem {mem_used:.1f}/{mem_total:.1f}GB")

                # W&B training metrics
                if wandb is not None:
                    wb_metrics = {
                        "train/loss": accum_loss,
                        "train/loss_avg": loss_avg.average(),
                        "train/lr": lr,
                        "train/grad_norm": grad_norm.item() if torch.is_tensor(grad_norm) else grad_norm,
                        "train/tokens_per_sec": tokens_per_sec,
                        "train/tokens_per_sec_avg": tokens_per_sec_avg.average(),
                        "perf/data_ms": timing["data"],
                        "perf/forward_ms": timing["forward"],
                        "perf/backward_ms": timing["backward"],
                        "perf/total_ms": total_ms,
                    }
                    if gpu_info:
                        gpu_util, mem_used, mem_total, mem_util = gpu_info
                        if gpu_util is not None:
                            wb_metrics["gpu/utilization"] = gpu_util
                        wb_metrics["gpu/memory_used_gb"] = mem_used
                    wandb.log(wb_metrics, step=iter_num)

            # Evaluation and checkpointing
            if iter_num > 0 and iter_num % config.eval_interval == 0:
                eval_loss = estimate_loss(model, batch_iterator, config)

                # Log evaluation
                logger.info("-" * 70)
                logger.info(f"Evaluation at iter {iter_num}:")
                logger.info(f"  Train loss (avg): {loss_avg.average():.4f}")
                logger.info(f"  Eval loss:        {eval_loss:.4f}")

                # GPU memory info
                mem_info = get_gpu_memory_info()
                if mem_info:
                    logger.info(f"  {mem_info}")

                if eval_loss < best_loss:
                    improvement = (best_loss - eval_loss) / best_loss * 100 if best_loss != float("inf") else 0
                    best_loss = eval_loss
                    checkpoint = {
                        "model": model.state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "model_config": asdict(model_config),
                        "iter_num": iter_num,
                        "best_loss": best_loss,
                    }
                    torch.save(checkpoint, checkpoint_dir / "best_model.pt")
                    logger.info(f"  New best model saved! (loss: {best_loss:.4f}, improvement: {improvement:.1f}%)")
                else:
                    logger.info(f"  Best loss so far: {best_loss:.4f}")
                logger.info("-" * 70)

                # W&B eval metrics
                if wandb is not None:
                    wandb.log({
                        "eval/loss": eval_loss,
                        "eval/best_loss": best_loss,
                    }, step=iter_num)

            # Generate sample
            if iter_num > 0 and iter_num % config.sample_interval == 0:
                logger.info("")
                logger.info(f"Sample generation at iter {iter_num}:")
                sample = generate_sample(model, tokenizer, device, prompt="The", max_tokens=config.sample_tokens)
                # Truncate and clean up sample for logging
                sample_display = sample.replace("\n", " ")[:200]
                logger.info(f"  >>> {sample_display}...")
                logger.info("")

                # W&B sample table
                if wandb is not None:
                    table = wandb.Table(columns=["iter", "prompt", "generated"])
                    table.add_data(iter_num, "The", sample)
                    wandb.log({"samples": table}, step=iter_num)

    # Print profiler summary if profiling was enabled
    if profiler_manager is not None and profiler_manager.is_complete:
        logger.info("")
        logger.info(profiler_manager.get_summary())

        # Upload profiler trace to W&B
        if wandb is not None and profiler_manager.trace_path is not None:
            artifact = wandb.Artifact("profiler-trace", type="profile")
            artifact.add_file(str(profiler_manager.trace_path))
            wandb.log_artifact(artifact)
            logger.info(f"Profiler trace uploaded to W&B as artifact")

    # Training complete
    train_end = time.time()
    total_time = train_end - train_start

    # Save final checkpoint
    checkpoint = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "model_config": asdict(model_config),
        "iter_num": config.max_iters,
        "best_loss": best_loss,
    }
    torch.save(checkpoint, checkpoint_dir / "final_model.pt")

    # Final summary
    logger.info("")
    logger.info("=" * 70)
    logger.info("Training complete!")
    logger.info("=" * 70)
    logger.info(f"  Total time:       {format_time(total_time)}")
    logger.info(f"  Final train loss: {loss_avg.average():.4f}")
    logger.info(f"  Best eval loss:   {best_loss:.4f}")
    logger.info(f"  Avg throughput:   {tokens_per_sec_avg.average():,.0f} tokens/sec")
    total_tokens_processed = config.tokens_per_batch * grad_accum_steps * config.max_iters
    logger.info(f"  Tokens processed: {total_tokens_processed:,}")
    logger.info("")
    logger.info("  Latency breakdown (avg per iter):")
    timing_summary = latency.get_summary()
    total_ms = timing_summary.get("total", 1.0)
    for name in ["data", "forward", "backward", "clip_grad", "optimizer"]:
        ms = timing_summary.get(name, 0.0)
        pct = (ms / total_ms * 100) if total_ms > 0 else 0
        logger.info(f"    {name:12s}: {ms:6.1f}ms ({pct:4.1f}%)")
    logger.info(f"    {'total':12s}: {total_ms:6.1f}ms")
    logger.info("")
    logger.info(f"  Checkpoints:      {checkpoint_dir}")
    logger.info(f"    - best_model.pt")
    logger.info(f"    - final_model.pt")
    logger.info(f"    - train.log")
    logger.info("=" * 70)

    # Finish W&B run
    if wandb is not None:
        wandb.finish()


def main():
    parser = argparse.ArgumentParser(description="Train GPT model on fineweb-edu dataset")

    # Data args
    parser.add_argument("--data_dir", type=str, default="data", help="Directory with parquet files")
    parser.add_argument(
        "--tokenizer_path",
        type=str,
        default="checkpoints/tokenizer.json",
        help="Path to tokenizer file",
    )
    parser.add_argument("--num_shards", type=int, default=None, help="Number of shards to use")

    # Model args
    parser.add_argument("--block_size", type=int, default=512, help="Context length (max sequence length)")
    parser.add_argument("--n_layer", type=int, default=6, help="Number of transformer layers (depth)")
    parser.add_argument("--n_head", type=int, default=6, help="Number of attention heads")
    parser.add_argument("--n_embd", type=int, default=384, help="Embedding dimension (head_dim * n_head)")
    parser.add_argument("--dropout", type=float, default=0.0, help="Dropout rate (0 for pretraining)")

    # Training args
    parser.add_argument("--batch_size", type=int, default=32, help="Device batch size")
    parser.add_argument("--total_batch_size", type=int, default=16384, help="Total batch size in tokens (for gradient accumulation)")
    parser.add_argument("--learning_rate", type=float, default=3e-4, help="Max learning rate")
    parser.add_argument("--weight_decay", type=float, default=0.1, help="Weight decay")
    parser.add_argument("--max_iters", type=int, default=5000, help="Total training iterations")
    parser.add_argument("--warmup_iters", type=int, default=100, help="Warmup iterations")

    # Logging args
    parser.add_argument("--log_interval", type=int, default=10, help="Log every N iterations")
    parser.add_argument("--eval_interval", type=int, default=100, help="Eval every N iterations")
    parser.add_argument("--eval_tokens", type=int, default=524288, help="Tokens to use for evaluation")
    parser.add_argument("--sample_interval", type=int, default=100, help="Generate samples every N iterations")
    parser.add_argument("--checkpoint_dir", type=str, default="checkpoints", help="Checkpoint directory")

    # Device
    parser.add_argument("--device", type=str, default="auto", help="Device (auto, cpu, cuda, mps)")
    # Profiling args
    parser.add_argument("--profile", action="store_true", help="Enable PyTorch profiler")
    parser.add_argument("--profile_wait_steps", type=int, default=5, help="Steps to wait before profiling starts")
    parser.add_argument("--profile_warmup_steps", type=int, default=3, help="Warmup steps for profiler")
    parser.add_argument("--profile_active_steps", type=int, default=5, help="Steps to actively profile")
    parser.add_argument("--profile_output_dir", type=str, default="profile_logs", help="Directory for profiler output")

    # W&B args
    parser.add_argument("--wandb_project", type=str, default="smolllm", help="W&B project name")
    parser.add_argument("--wandb_run_name", type=str, default=None, help="W&B run name (auto-generated if not set)")
    parser.add_argument("--no_wandb", action="store_true", help="Disable W&B logging")

    args = parser.parse_args()

    config = TrainConfig(
        data_dir=args.data_dir,
        tokenizer_path=args.tokenizer_path,
        num_shards=args.num_shards,
        block_size=args.block_size,
        n_layer=args.n_layer,
        n_head=args.n_head,
        n_embd=args.n_embd,
        dropout=args.dropout,
        batch_size=args.batch_size,
        total_batch_size=args.total_batch_size,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        max_iters=args.max_iters,
        warmup_iters=args.warmup_iters,
        log_interval=args.log_interval,
        eval_interval=args.eval_interval,
        eval_tokens=args.eval_tokens,
        sample_interval=args.sample_interval,
        checkpoint_dir=args.checkpoint_dir,
        device=args.device,
        profile=args.profile,
        profile_wait_steps=args.profile_wait_steps,
        profile_warmup_steps=args.profile_warmup_steps,
        profile_active_steps=args.profile_active_steps,
        profile_output_dir=args.profile_output_dir,
        wandb_project=args.wandb_project,
        wandb_run_name=args.wandb_run_name,
        no_wandb=args.no_wandb,
    )

    train(config)


if __name__ == "__main__":
    main()
