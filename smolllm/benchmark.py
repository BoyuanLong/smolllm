#!/usr/bin/env python3
"""Benchmark script for rapid training performance measurement.

This tool provides reproducible, quick performance measurements to enable
systematic optimization. It's designed for fast iteration during optimization
experiments, not for production training.

Usage:
    # Run baseline benchmark
    uv run python -m smolllm.benchmark --output baseline.json

    # Run optimized benchmark
    uv run python -m smolllm.benchmark --output optimized.json

    # Compare results
    uv run python -m smolllm.benchmark --compare baseline.json optimized.json
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch

from smolllm.dataloader import create_train_loader, split_shards
from smolllm.model import GPT, GPTConfig
from smolllm.tokenizer import TiktokenTokenizer
from smolllm.train import LatencyTracker, Timer, get_autocast_config, get_gpu_peak_flops, get_gpu_utilization


@dataclass
class BenchmarkConfig:
    """Configuration for benchmarking."""

    # Benchmark settings
    num_iters: int = 100  # Benchmark iterations (after warmup)
    warmup_iters: int = 10  # Warmup for torch.compile
    seed: int = 42  # Reproducibility
    device_batch_size: int = 16  # Batch size (smaller for faster iteration)
    block_size: int = 256  # Sequence length
    num_shards: int = 1  # Dataset shards to use
    gradient_accumulation_steps: int = 1  # Gradient accumulation

    # Model config (small model for fast benchmarking)
    depth: int = 4
    aspect_ratio: int = 64
    head_dim: int = 64
    kv_ratio: int = 2

    # Data/tokenizer
    data_dir: str = "data"
    tokenizer_path: str = "checkpoints/tokenizer.json"

    # Device
    device: str = "auto"

    # Optimization flags (for testing optimizations)
    cudnn_benchmark: bool = False
    tf32_matmul: bool = False
    use_fused_adamw: bool = False
    torch_compile_mode: str = "default"  # "default", "reduce-overhead", "max-autotune"
    activation_checkpointing: bool = False
    use_8bit_adamw: bool = False
    use_flex_attention: bool = False
    use_triton_kernels: bool = False

    @property
    def n_embd(self) -> int:
        """Embedding dimension, derived from depth * aspect_ratio rounded up to head_dim."""
        base_dim = self.depth * self.aspect_ratio
        return ((base_dim + self.head_dim - 1) // self.head_dim) * self.head_dim

    @property
    def n_head(self) -> int:
        """Number of query heads, derived from n_embd // head_dim."""
        return self.n_embd // self.head_dim

    @property
    def n_kv_head(self) -> int:
        """Number of KV heads, derived from n_head // kv_ratio."""
        return self.n_head // self.kv_ratio

    @property
    def tokens_per_batch(self) -> int:
        """Tokens per batch."""
        return self.device_batch_size * self.block_size


@dataclass
class BenchmarkMetrics:
    """Metrics collected during benchmarking."""

    throughput_tokens_per_sec: float
    time_per_iter_ms: float
    timing_breakdown: dict[str, float]
    memory: dict[str, float]
    gpu_utilization_pct: float
    final_loss: float
    loss_stddev: float
    grad_norm_avg: float
    flops_per_token: int = 0
    mfu: float | None = None


@dataclass
class BenchmarkResult:
    """Complete benchmark result."""

    config: dict[str, Any]
    system: dict[str, Any]
    metrics: dict[str, Any]
    timestamp: str


def set_seed(seed: int) -> None:
    """Set all random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    # Deterministic mode (may reduce performance)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_system_info(device: torch.device) -> dict[str, Any]:
    """Collect system information."""
    info = {
        "device": device.type,
        "pytorch_version": torch.__version__,
    }

    if device.type == "cuda":
        info["device_name"] = torch.cuda.get_device_name(device)
        info["cuda_version"] = torch.version.cuda
        info["device_count"] = torch.cuda.device_count()
    elif device.type == "mps":
        info["device_name"] = "Apple MPS"
    else:
        info["device_name"] = "CPU"

    return info


def run_benchmark(config: BenchmarkConfig) -> BenchmarkResult:
    """Run benchmark and return metrics."""
    # Setup logging
    logging.basicConfig(
        level=logging.INFO,
        format="%(message)s",
        stream=sys.stdout,
    )
    logger = logging.getLogger("benchmark")

    # Set seed for reproducibility
    set_seed(config.seed)
    logger.info(f"Set random seed to {config.seed}")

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

    # Apply optimization flags
    if config.cudnn_benchmark:
        torch.backends.cudnn.benchmark = True
        logger.info("Enabled cudnn.benchmark")

    if config.tf32_matmul:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        logger.info("Enabled TF32 matmul precision")

    # Mixed precision setup
    amp_dtype, use_scaler, device_type = get_autocast_config(device)
    scaler = torch.amp.GradScaler(device_type) if use_scaler else None
    logger.info(f"Mixed precision: {amp_dtype}, scaler: {use_scaler}")

    # Load tokenizer
    logger.info(f"Loading tokenizer from {config.tokenizer_path}")
    tokenizer = TiktokenTokenizer.load(config.tokenizer_path)
    vocab_size = tokenizer.vocab_size
    logger.info(f"Vocab size: {vocab_size:,}")

    # Create data loader
    train_files, _ = split_shards(config.data_dir, config.num_shards)

    # Create a minimal config object for dataloader
    class DataConfig:
        def __init__(self, cfg: BenchmarkConfig):
            self.batch_size = cfg.device_batch_size
            self.block_size = cfg.block_size

    data_config = DataConfig(config)
    train_loader = create_train_loader(data_config, tokenizer, device, train_files)
    logger.info(f"Train shards: {len(train_files)}")

    # Create model
    model_config = GPTConfig(
        vocab_size=vocab_size,
        block_size=config.block_size,
        n_layer=config.depth,
        n_head=config.n_head,
        n_kv_head=config.n_kv_head,
        n_embd=config.n_embd,
        activation_checkpointing=config.activation_checkpointing,
        use_flex_attention=config.use_flex_attention,
        use_triton_kernels=config.use_triton_kernels,
    )
    model = GPT(model_config).to(device)
    num_params = model.get_num_params()
    logger.info(f"Model: {num_params:,} parameters ({num_params / 1e6:.2f}M)")

    # Compile model
    torch.set_float32_matmul_precision("high")
    compile_mode = config.torch_compile_mode if config.torch_compile_mode != "default" else None
    logger.info(f"Compiling model with torch.compile (mode={compile_mode or 'default'})...")
    model = torch.compile(model, mode=compile_mode)

    # Optimizer
    decay_params = []
    no_decay_params = []
    for name, param in model.named_parameters():
        if param.requires_grad:
            if param.dim() >= 2:
                decay_params.append(param)
            else:
                no_decay_params.append(param)

    optim_groups = [
        {"params": decay_params, "weight_decay": 0.1},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]

    # Optimizer selection: 8-bit > fused > standard
    if config.use_8bit_adamw and device.type == "cuda":
        import bitsandbytes as bnb
        optimizer = bnb.optim.AdamW8bit(optim_groups, lr=3e-4, betas=(0.9, 0.95))
        logger.info("Using 8-bit AdamW optimizer")
    else:
        use_fused = config.use_fused_adamw and device.type == "cuda"
        optimizer = torch.optim.AdamW(optim_groups, lr=3e-4, betas=(0.9, 0.95), fused=use_fused)
        if use_fused:
            logger.info("Using fused AdamW optimizer")
        else:
            logger.info("Using standard AdamW optimizer")

    # Latency tracking
    latency = LatencyTracker(window_size=config.num_iters, device=device)

    # Training state
    model.train()
    grad_accum_steps = config.gradient_accumulation_steps

    # Warmup phase
    logger.info(f"Running {config.warmup_iters} warmup iterations...")
    for _ in range(config.warmup_iters):
        optimizer.zero_grad(set_to_none=True)
        for _ in range(grad_accum_steps):
            x, y = train_loader.get_batch()
            with torch.amp.autocast(device_type=device_type, dtype=amp_dtype):
                _, loss = model(x, y)
            scaled_loss = loss / grad_accum_steps
            if scaler is not None:
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()

        if scaler is not None:
            scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

        if scaler is not None:
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()

    logger.info(f"Warmup complete. Running {config.num_iters} benchmark iterations...")

    # Benchmark phase
    losses = []
    grad_norms = []
    benchmark_start = time.time()

    for iter_num in range(config.num_iters):
        with latency.timer() as total_timer:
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
                    x, y = train_loader.get_batch()
                data_time += t.elapsed

                # Forward pass
                with latency.timer() as t:
                    with torch.amp.autocast(device_type=device_type, dtype=amp_dtype):
                        _, loss = model(x, y)
                forward_time += t.elapsed

                # Backward pass
                with latency.timer() as t:
                    scaled_loss = loss / grad_accum_steps
                    if scaler is not None:
                        scaler.scale(scaled_loss).backward()
                    else:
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
                if scaler is not None:
                    scaler.unscale_(optimizer)
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            latency.update("clip_grad", t.elapsed)

            # Optimizer step
            with latency.timer() as t:
                if scaler is not None:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
            latency.update("optimizer", t.elapsed)

        latency.update("total", total_timer.elapsed)

        # Collect metrics
        losses.append(accum_loss)
        grad_norms.append(grad_norm.item() if torch.is_tensor(grad_norm) else grad_norm)

        # Progress indicator
        if (iter_num + 1) % 10 == 0:
            logger.info(f"  {iter_num + 1}/{config.num_iters} iterations complete")

    benchmark_end = time.time()
    total_time = benchmark_end - benchmark_start

    # Stop prefetch thread
    train_loader.stop()

    # Compute metrics
    tokens_per_iter = config.tokens_per_batch * grad_accum_steps
    total_tokens = tokens_per_iter * config.num_iters
    throughput = total_tokens / total_time
    time_per_iter = (total_time / config.num_iters) * 1000  # ms

    timing_breakdown = latency.get_summary()

    # Memory metrics
    if device.type == "cuda":
        memory = {
            "allocated_gb": torch.cuda.memory_allocated() / 1024**3,
            "reserved_gb": torch.cuda.memory_reserved() / 1024**3,
            "peak_gb": torch.cuda.max_memory_allocated() / 1024**3,
        }
    else:
        memory = {}

    # GPU utilization (average during benchmark)
    gpu_info = get_gpu_utilization()
    gpu_util = gpu_info[0] if gpu_info and gpu_info[0] is not None else 0.0

    # Loss statistics
    final_loss = float(np.mean(losses[-10:]))  # Average of last 10
    loss_stddev = float(np.std(losses))
    grad_norm_avg = float(np.mean(grad_norms))

    # MFU computation
    flops_per_token = model.estimate_flops_per_token()
    gpu_peak_flops = get_gpu_peak_flops()
    mfu = None
    if gpu_peak_flops is not None:
        mfu = (throughput * flops_per_token) / gpu_peak_flops

    # Build result
    metrics = BenchmarkMetrics(
        throughput_tokens_per_sec=throughput,
        time_per_iter_ms=time_per_iter,
        timing_breakdown=timing_breakdown,
        memory=memory,
        gpu_utilization_pct=gpu_util,
        final_loss=final_loss,
        loss_stddev=loss_stddev,
        grad_norm_avg=grad_norm_avg,
        flops_per_token=flops_per_token,
        mfu=mfu,
    )

    result = BenchmarkResult(
        config=asdict(config),
        system=get_system_info(device),
        metrics=asdict(metrics),
        timestamp=datetime.now(timezone.utc).isoformat(),
    )

    # Print summary
    logger.info("")
    logger.info("=" * 70)
    logger.info("BENCHMARK RESULTS")
    logger.info("=" * 70)
    logger.info(f"Throughput:     {throughput:,.0f} tokens/sec")
    logger.info(f"Time per iter:  {time_per_iter:.1f} ms")
    logger.info(f"Final loss:     {final_loss:.4f} (stddev: {loss_stddev:.4f})")
    logger.info(f"Grad norm avg:  {grad_norm_avg:.2f}")
    if memory:
        logger.info(f"Peak memory:    {memory['peak_gb']:.2f} GB")
    if gpu_util > 0:
        logger.info(f"GPU util:       {gpu_util:.0f}%")
    logger.info(f"FLOPs/token:    {flops_per_token:,}")
    if mfu is not None:
        logger.info(f"MFU:            {mfu * 100:.1f}%")
    logger.info("")
    logger.info("Timing breakdown (avg per iter):")
    total_ms = timing_breakdown["total"]
    for name in ["data", "forward", "backward", "loss_item", "clip_grad", "optimizer"]:
        ms = timing_breakdown.get(name, 0.0)
        pct = (ms / total_ms * 100) if total_ms > 0 else 0
        logger.info(f"  {name:12s}: {ms:6.1f} ms ({pct:4.1f}%)")
    logger.info(f"  {'total':12s}: {total_ms:6.1f} ms")
    logger.info("=" * 70)

    return result


def compare_benchmarks(baseline_path: Path, current_path: Path) -> None:
    """Load two benchmark JSONs and print comparison."""
    # Load results
    with open(baseline_path) as f:
        baseline = json.load(f)
    with open(current_path) as f:
        current = json.load(f)

    baseline_metrics = baseline["metrics"]
    current_metrics = current["metrics"]

    print("=" * 70)
    print("BENCHMARK COMPARISON")
    print("=" * 70)
    print(f"Baseline: {baseline_path.name}")
    print(f"Current:  {current_path.name}")
    print("=" * 70)

    # Throughput comparison
    baseline_tput = baseline_metrics["throughput_tokens_per_sec"]
    current_tput = current_metrics["throughput_tokens_per_sec"]
    tput_delta = current_tput - baseline_tput
    tput_pct = (tput_delta / baseline_tput * 100) if baseline_tput > 0 else 0
    indicator = "✓" if tput_delta > 0 else ("✗" if tput_delta < 0 else "=")
    print(f"\nThroughput (tokens/sec):")
    print(f"  Baseline: {baseline_tput:,.0f}")
    print(f"  Current:  {current_tput:,.0f}")
    print(f"  {indicator} Delta:    {tput_delta:+,.0f} ({tput_pct:+.1f}%)")

    # Time per iteration comparison
    baseline_time = baseline_metrics["time_per_iter_ms"]
    current_time = current_metrics["time_per_iter_ms"]
    time_delta = current_time - baseline_time
    time_pct = (time_delta / baseline_time * 100) if baseline_time > 0 else 0
    indicator = "✓" if time_delta < 0 else ("✗" if time_delta > 0 else "=")
    print(f"\nTime per iteration (ms):")
    print(f"  Baseline: {baseline_time:.1f}")
    print(f"  Current:  {current_time:.1f}")
    print(f"  {indicator} Delta:    {time_delta:+.1f} ({time_pct:+.1f}%)")

    # Timing breakdown comparison
    print(f"\nTiming breakdown (ms):")
    baseline_breakdown = baseline_metrics["timing_breakdown"]
    current_breakdown = current_metrics["timing_breakdown"]
    for name in ["data", "forward", "backward", "loss_item", "clip_grad", "optimizer", "total"]:
        baseline_val = baseline_breakdown.get(name, 0.0)
        current_val = current_breakdown.get(name, 0.0)
        delta = current_val - baseline_val
        pct = (delta / baseline_val * 100) if baseline_val > 0 else 0
        indicator = "✓" if delta < 0 else ("✗" if delta > 0 else "=")
        print(f"  {name:12s}: {baseline_val:6.1f} -> {current_val:6.1f}  {indicator} {delta:+6.1f} ({pct:+5.1f}%)")

    # Memory comparison
    if baseline_metrics.get("memory") and current_metrics.get("memory"):
        print(f"\nMemory (GB):")
        baseline_mem = baseline_metrics["memory"]["peak_gb"]
        current_mem = current_metrics["memory"]["peak_gb"]
        mem_delta = current_mem - baseline_mem
        mem_pct = (mem_delta / baseline_mem * 100) if baseline_mem > 0 else 0
        indicator = "✓" if mem_delta < 0 else ("✗" if mem_delta > 0 else "=")
        print(f"  Peak: {baseline_mem:.2f} -> {current_mem:.2f}  {indicator} {mem_delta:+.2f} ({mem_pct:+.1f}%)")

    # GPU utilization comparison
    baseline_gpu = baseline_metrics.get("gpu_utilization_pct", 0)
    current_gpu = current_metrics.get("gpu_utilization_pct", 0)
    if baseline_gpu > 0 or current_gpu > 0:
        gpu_delta = current_gpu - baseline_gpu
        indicator = "✓" if gpu_delta > 0 else ("✗" if gpu_delta < 0 else "=")
        print(f"\nGPU utilization (%):")
        print(f"  Baseline: {baseline_gpu:.0f}%")
        print(f"  Current:  {current_gpu:.0f}%")
        print(f"  {indicator} Delta:    {gpu_delta:+.0f}%")

    # MFU comparison
    baseline_mfu = baseline_metrics.get("mfu")
    current_mfu = current_metrics.get("mfu")
    if baseline_mfu is not None and current_mfu is not None:
        mfu_delta = current_mfu - baseline_mfu
        indicator = "✓" if mfu_delta > 0 else ("✗" if mfu_delta < 0 else "=")
        print(f"\nMFU:")
        print(f"  Baseline: {baseline_mfu * 100:.1f}%")
        print(f"  Current:  {current_mfu * 100:.1f}%")
        print(f"  {indicator} Delta:    {mfu_delta * 100:+.1f}pp")

    # Loss comparison
    baseline_loss = baseline_metrics["final_loss"]
    current_loss = current_metrics["final_loss"]
    loss_delta = current_loss - baseline_loss
    loss_pct = (loss_delta / baseline_loss * 100) if baseline_loss > 0 else 0
    print(f"\nFinal loss:")
    print(f"  Baseline: {baseline_loss:.4f}")
    print(f"  Current:  {current_loss:.4f}")
    print(f"  Delta:    {loss_delta:+.4f} ({loss_pct:+.1f}%)")

    print("=" * 70)

    # Overall assessment
    if tput_pct > 1.0:
        print(f"\n✓ IMPROVEMENT: {tput_pct:.1f}% faster throughput")
    elif tput_pct < -1.0:
        print(f"\n✗ REGRESSION: {abs(tput_pct):.1f}% slower throughput")
    else:
        print(f"\n= NO CHANGE: Throughput within 1% ({tput_pct:+.1f}%)")

    print("=" * 70)


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark training performance")

    # Benchmark mode
    parser.add_argument("--output", type=str, help="Output JSON file for results")
    parser.add_argument("--compare", nargs=2, metavar=("BASELINE", "CURRENT"),
                        help="Compare two benchmark result files")

    # Benchmark config
    parser.add_argument("--num-iters", type=int, default=100,
                        help="Number of benchmark iterations (default: 100)")
    parser.add_argument("--warmup-iters", type=int, default=10,
                        help="Number of warmup iterations (default: 10)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed (default: 42)")
    parser.add_argument("--device-batch-size", type=int, default=16,
                        help="Device batch size (default: 16)")
    parser.add_argument("--block-size", type=int, default=256,
                        help="Sequence length (default: 256)")
    parser.add_argument("--gradient-accumulation-steps", type=int, default=1,
                        help="Gradient accumulation steps (default: 1)")

    # Model config
    parser.add_argument("--depth", type=int, default=4,
                        help="Model depth (default: 4)")
    parser.add_argument("--aspect-ratio", type=int, default=64,
                        help="Aspect ratio (default: 64)")
    parser.add_argument("--head-dim", type=int, default=64,
                        help="Head dimension (default: 64)")
    parser.add_argument("--kv-ratio", type=int, default=2,
                        help="KV ratio for GQA (default: 2)")

    # Optimization flags
    parser.add_argument("--cudnn-benchmark", action="store_true",
                        help="Enable cudnn.benchmark")
    parser.add_argument("--tf32-matmul", action="store_true",
                        help="Enable TF32 matmul precision")
    parser.add_argument("--use-fused-adamw", action="store_true",
                        help="Use fused AdamW optimizer (CUDA only)")
    parser.add_argument("--torch-compile-mode", type=str, default="default",
                        choices=["default", "reduce-overhead", "max-autotune"],
                        help="torch.compile mode (default: default)")
    parser.add_argument("--activation-checkpointing", action="store_true",
                        help="Enable activation checkpointing")
    parser.add_argument("--use-8bit-adamw", action="store_true",
                        help="Use 8-bit AdamW optimizer (CUDA only)")
    parser.add_argument("--use-flex-attention", action="store_true",
                        help="Use FlexAttention instead of SDPA")
    parser.add_argument("--use-triton-kernels", action="store_true",
                        help="Use Triton fused kernels (RoPE)")

    # Paths
    parser.add_argument("--data-dir", type=str, default="data",
                        help="Data directory (default: data)")
    parser.add_argument("--tokenizer-path", type=str, default="checkpoints/tokenizer.json",
                        help="Tokenizer path (default: checkpoints/tokenizer.json)")
    parser.add_argument("--num-shards", type=int, default=1,
                        help="Number of data shards (default: 1)")

    # Device
    parser.add_argument("--device", type=str, default="auto",
                        help="Device (auto, cuda, mps, cpu)")

    args = parser.parse_args()

    # Compare mode
    if args.compare:
        baseline_path = Path(args.compare[0])
        current_path = Path(args.compare[1])
        if not baseline_path.exists():
            print(f"Error: baseline file not found: {baseline_path}")
            sys.exit(1)
        if not current_path.exists():
            print(f"Error: current file not found: {current_path}")
            sys.exit(1)
        compare_benchmarks(baseline_path, current_path)
        return

    # Run benchmark
    config = BenchmarkConfig(
        num_iters=args.num_iters,
        warmup_iters=args.warmup_iters,
        seed=args.seed,
        device_batch_size=args.device_batch_size,
        block_size=args.block_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        depth=args.depth,
        aspect_ratio=args.aspect_ratio,
        head_dim=args.head_dim,
        kv_ratio=args.kv_ratio,
        data_dir=args.data_dir,
        tokenizer_path=args.tokenizer_path,
        num_shards=args.num_shards,
        device=args.device,
        cudnn_benchmark=args.cudnn_benchmark,
        tf32_matmul=args.tf32_matmul,
        use_fused_adamw=args.use_fused_adamw,
        torch_compile_mode=args.torch_compile_mode,
        activation_checkpointing=args.activation_checkpointing,
        use_8bit_adamw=args.use_8bit_adamw,
        use_flex_attention=args.use_flex_attention,
        use_triton_kernels=args.use_triton_kernels,
    )

    result = run_benchmark(config)

    # Save results
    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w") as f:
            json.dump(asdict(result), f, indent=2)
        print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    main()
