#!/usr/bin/env python3
"""Training script for GPT pretraining on fineweb-edu dataset."""

from __future__ import annotations

import argparse
import json
import logging
import math
import sys
import time
from collections import deque
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import torch

from smolllm.bpb_eval import compute_bpb
from smolllm.core_eval import evaluate_core
from smolllm.dataloader import create_eval_loader, create_train_loader, split_shards
from smolllm.model import GPT, GPTConfig
from smolllm.profiler import ProfileConfig, ProfilerManager
from smolllm.tokenizer import TiktokenTokenizer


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

    def timer(self, sync: bool = False) -> Timer:
        """Create a timer. Only syncs GPU when sync=True to avoid overhead."""
        return Timer(sync_gpu=sync and self.sync_gpu, device=self.device)

    def total_timer(self) -> Timer:
        """Create a timer that syncs GPU for accurate total measurement."""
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


class StabilityMonitor:
    """Monitor training stability: NaN/Inf detection, loss spikes, per-layer grad/weight norms."""

    def __init__(self, model: torch.nn.Module, config: "TrainConfig", logger: logging.Logger):
        self.config = config
        self.logger = logger
        # Build param groups by walking named_parameters
        self.param_groups: dict[str, list[tuple[str, torch.nn.Parameter]]] = {}
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            # Strip torch.compile prefix
            clean = name.replace("_orig_mod.", "")
            group = self._classify(clean)
            if group not in self.param_groups:
                self.param_groups[group] = []
            self.param_groups[group].append((name, param))

    @staticmethod
    def _classify(name: str) -> str:
        """Classify a parameter name into a group."""
        # transformer.h.0.* -> block_0
        for part in name.split("."):
            if part == "h":
                idx = name.split("h.")[1].split(".")[0]
                return f"block_{idx}"
        if "wte" in name or "wpe" in name:
            return "embedding"
        if "ln_f" in name:
            return "ln_f"
        if "lm_head" in name:
            return "lm_head"
        return "other"

    def check_nan(self, loss: float, grad_norm: float | torch.Tensor, iter_num: int) -> bool:
        """Return True if NaN/Inf detected in loss or grad_norm."""
        gn = grad_norm.item() if torch.is_tensor(grad_norm) else grad_norm
        if math.isnan(loss) or math.isinf(loss):
            self.logger.critical(f"STABILITY [iter {iter_num}] NaN/Inf detected: loss={loss}")
            return True
        if math.isnan(gn) or math.isinf(gn):
            self.logger.critical(f"STABILITY [iter {iter_num}] NaN/Inf detected: grad_norm={gn}")
            return True
        return False

    def check_loss_spike(self, loss: float, loss_avg: float, iter_num: int) -> bool:
        """Return True if loss spike detected (loss > threshold * running avg)."""
        if loss_avg <= 0:
            return False
        ratio = loss / loss_avg
        if ratio > self.config.loss_spike_threshold:
            self.logger.warning(
                f"STABILITY [iter {iter_num}] Loss spike: {loss:.4f} ({ratio:.1f}x running avg {loss_avg:.4f})"
            )
            return True
        return False

    @torch.no_grad()
    def compute_metrics(self, lr: float) -> dict[str, dict[str, float]]:
        """Compute per-group grad_norm, weight_norm, and update_ratio."""
        metrics: dict[str, dict[str, float]] = {}
        for group, params in self.param_groups.items():
            grad_sq = 0.0
            weight_sq = 0.0
            update_sq = 0.0
            param_sq = 0.0
            for _name, param in params:
                w = param.data
                weight_sq += w.norm(2).item() ** 2
                if param.grad is not None:
                    g = param.grad
                    grad_sq += g.norm(2).item() ** 2
                    update_sq += (lr * g).norm(2).item() ** 2
                    param_sq += w.norm(2).item() ** 2
            grad_norm = math.sqrt(grad_sq)
            weight_norm = math.sqrt(weight_sq)
            update_ratio = math.sqrt(update_sq) / math.sqrt(param_sq) if param_sq > 0 else 0.0
            metrics[group] = {
                "grad_norm": grad_norm,
                "weight_norm": weight_norm,
                "update_ratio": update_ratio,
            }
        return metrics

    def format_summary(self, metrics: dict[str, dict[str, float]]) -> str:
        """Compact one-liner summary of stability metrics."""
        # Filter to block groups for min/max
        block_groups = {k: v for k, v in metrics.items() if k.startswith("block_")}
        if not block_groups:
            block_groups = metrics
        grad_norms = [v["grad_norm"] for v in block_groups.values()]
        update_ratios = [v["update_ratio"] for v in block_groups.values()]
        gn_min, gn_max = min(grad_norms), max(grad_norms)
        ur_min, ur_max = min(update_ratios), max(update_ratios)
        return (
            f"  stability: grad_norm [{gn_min:.2e}, {gn_max:.2e}] | "
            f"update_ratio [{ur_min:.2e}, {ur_max:.2e}]"
        )

    def get_wandb_metrics(self, metrics: dict[str, dict[str, float]]) -> dict[str, float]:
        """Flatten metrics into W&B-friendly keys."""
        flat: dict[str, float] = {}
        for group, vals in metrics.items():
            for metric_name, value in vals.items():
                flat[f"stability/{metric_name}/{group}"] = value
        return flat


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
    aspect_ratio: int = 64  # base_dim = n_layer * aspect_ratio
    head_dim: int = 64  # dimension per attention head
    kv_ratio: int = 1  # Q-to-KV head ratio (1 = MHA, >1 = GQA)
    # training
    batch_size: int = 32  # device batch size
    total_batch_size: int = 16384  # total batch size in tokens (for gradient accumulation)
    learning_rate: float = 3e-4
    weight_decay: float = 0.1
    max_iters: int | None = None  # None = auto from data_param_ratio * params
    data_param_ratio: float = 20.0  # Chinchilla optimal tokens-to-params ratio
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

    # CORE evaluation
    core_interval: int = 0  # evaluate CORE metric every N iters (0 = disabled)
    core_max_per_task: int = -1  # max examples per CORE task (-1 = all)

    # BPB evaluation
    bpb_interval: int = 0  # evaluate BPB every N iters (0 = disabled)

    # device
    device: str = "auto"

    # wandb
    wandb_project: str = "smolllm"
    wandb_run_name: str | None = None
    no_wandb: bool = False

    # stability monitoring
    loss_spike_threshold: float = 2.0  # warn if loss > threshold * running_avg
    nan_abort: bool = True  # abort training on NaN/Inf

    # profiling
    profile: bool = False
    profile_wait_steps: int = 5
    profile_warmup_steps: int = 3
    profile_active_steps: int = 5
    profile_output_dir: str = "profile_logs"

    # optimization flags
    cudnn_benchmark: bool = False  # Enable cudnn.benchmark for algorithm autotuning
    tf32_matmul: bool = False  # Enable TF32 matmul precision (Ampere+ GPUs)
    use_fused_adamw: bool = False  # Use fused AdamW optimizer (CUDA only)
    torch_compile_mode: str = "default"  # torch.compile mode: "default", "reduce-overhead", "max-autotune"
    activation_checkpointing: bool = False  # Gradient checkpointing to reduce memory
    use_8bit_adamw: bool = False  # Use 8-bit AdamW optimizer (CUDA only, requires bitsandbytes)
    use_flex_attention: bool = False  # Use FlexAttention instead of SDPA
    use_triton_kernels: bool = False  # Use Triton fused kernels (RoPE)

    @property
    def n_embd(self) -> int:
        """Embedding dimension, derived from n_layer * aspect_ratio rounded up to head_dim."""
        base_dim = self.n_layer * self.aspect_ratio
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
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return config.min_lr + coeff * (config.learning_rate - config.min_lr)


@torch.no_grad()
def estimate_loss(
    model: GPT,
    eval_loader,
    config: TrainConfig,
    device_type: str = "cpu",
    amp_dtype: torch.dtype = torch.bfloat16,
) -> float:
    """Estimate loss over eval_iters batches using the eval loader."""
    model.eval()
    losses = []

    eval_loader.reset()
    for i, (x, y) in enumerate(eval_loader):
        if i >= config.eval_iters:
            break
        with torch.amp.autocast(device_type=device_type, dtype=amp_dtype):
            _, loss = model(x, y)
        losses.append(loss.item())

    model.train()
    if not losses:
        return float("inf")
    return sum(losses) / len(losses)


@torch.no_grad()
def generate_sample(
    model: GPT,
    tokenizer: TiktokenTokenizer,
    device: torch.device,
    prompt: str = "The",
    max_tokens: int = 100,
    device_type: str = "cpu",
    amp_dtype: torch.dtype = torch.bfloat16,
) -> str:
    """Generate a text sample from the model."""
    model.eval()

    # Encode prompt
    tokens = tokenizer.encode(prompt)
    x = torch.tensor([tokens], dtype=torch.long, device=device)

    # Get EOS token ID for early stopping
    eos_token_id = tokenizer.special_tokens.get("<|eos|>")

    # Generate
    with torch.amp.autocast(device_type=device_type, dtype=amp_dtype):
        y = model.generate(
            x,
            max_new_tokens=max_tokens,
            temperature=0.8,
            top_k=40,
            eos_token_id=eos_token_id,
        )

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


def get_autocast_config(device: torch.device) -> tuple[torch.dtype, bool, str]:
    """Determine autocast dtype, whether to use GradScaler, and device_type.

    Returns:
        (amp_dtype, use_scaler, device_type)
    """
    device_type = device.type
    if device_type == "cuda":
        if torch.cuda.is_bf16_supported():
            return torch.bfloat16, False, device_type
        else:
            return torch.float16, True, device_type
    elif device_type == "mps":
        return torch.float16, False, device_type
    else:
        return torch.bfloat16, False, "cpu"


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


# Peak BF16 TFLOPS for common GPUs (tensor core / matrix engine throughput)
GPU_PEAK_TFLOPS: dict[str, float] = {
    "A100": 312.0,
    "A10G": 70.0,
    "H100": 989.0,
    "H200": 989.0,
    "H800": 989.0,
    "RTX 3090": 71.0,
    "RTX 4090": 165.2,
    "RTX 4080": 97.5,
    "RTX 3080": 45.2,
    "RTX A6000": 155.0,
    "L4": 120.0,
    "L40": 181.0,
    "L40S": 366.0,
    "T4": 65.0,
    "V100": 125.0,
}


def get_gpu_peak_flops() -> float | None:
    """Return peak BF16 FLOPS for the current GPU, or None if unknown.

    Uses longest-substring matching against GPU_PEAK_TFLOPS keys.
    """
    if not torch.cuda.is_available():
        return None

    device_name = torch.cuda.get_device_name()

    # Find the key whose name is the longest substring of the device name
    best_key = None
    best_len = 0
    for key in GPU_PEAK_TFLOPS:
        if key in device_name and len(key) > best_len:
            best_key = key
            best_len = len(key)

    if best_key is None:
        return None

    return GPU_PEAK_TFLOPS[best_key] * 1e12  # Convert TFLOPS to FLOPS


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

    # Apply optimization flags
    if config.cudnn_benchmark:
        torch.backends.cudnn.benchmark = True
        logger.info("Enabled cudnn.benchmark for optimal algorithm selection")

    if config.tf32_matmul:
        if device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            logger.info("Enabled TF32 matmul precision")
        else:
            logger.warning("TF32 matmul only available on CUDA devices, ignoring flag")

    if config.activation_checkpointing:
        logger.info("Enabled activation checkpointing (gradient checkpointing)")
    if config.use_flex_attention:
        logger.info("Enabled FlexAttention for causal attention")
    if config.use_triton_kernels:
        logger.info("Enabled Triton fused kernels (RoPE)")

    # Mixed precision setup
    amp_dtype, use_scaler, device_type = get_autocast_config(device)
    scaler = torch.amp.GradScaler(device_type) if use_scaler else None
    logger.info(f"Mixed precision: {amp_dtype}, scaler: {use_scaler}")

    # Load tokenizer
    logger.info(f"Loading tokenizer from {config.tokenizer_path}")
    tokenizer = TiktokenTokenizer.load(config.tokenizer_path)
    vocab_size = tokenizer.vocab_size
    logger.info(f"Vocab size: {vocab_size:,}")

    # Create data loaders with train/eval split
    train_files, eval_files = split_shards(config.data_dir, config.num_shards)
    train_loader = create_train_loader(config, tokenizer, device, train_files)
    eval_loader = create_eval_loader(config, tokenizer, device, eval_files)
    logger.info(f"Train shards: {len(train_files)}, Eval shards: {len(eval_files)}")

    # Create model
    model_config = GPTConfig(
        vocab_size=vocab_size,
        block_size=config.block_size,
        n_layer=config.n_layer,
        n_head=config.n_head,
        n_kv_head=config.n_kv_head,
        n_embd=config.n_embd,
        activation_checkpointing=config.activation_checkpointing,
        use_flex_attention=config.use_flex_attention,
        use_triton_kernels=config.use_triton_kernels,
    )
    model = GPT(model_config).to(device)

    # Compile model
    torch.set_float32_matmul_precision("high")
    compile_mode = config.torch_compile_mode if config.torch_compile_mode != "default" else None
    logger.info(f"Compiling model with torch.compile (mode={compile_mode or 'default'})...")
    model = torch.compile(model, mode=compile_mode)

    # Resolve max_iters from Chinchilla scaling if not explicitly set
    num_params = model.get_num_params()
    if config.max_iters is None:
        total_tokens = config.data_param_ratio * num_params
        tokens_per_iter = config.total_batch_size  # total_batch_size is in tokens
        config.max_iters = int(total_tokens / tokens_per_iter)
        logger.info("-" * 70)
        logger.info("Auto-computing max_iters from Chinchilla scaling:")
        logger.info(f"  Parameters: {num_params:,}")
        logger.info(f"  Data-param ratio: {config.data_param_ratio}")
        logger.info(f"  Total tokens: {total_tokens:,.0f} ({total_tokens / 1e9:.2f}B)")
        logger.info(f"  Tokens per iter: {tokens_per_iter:,}")
        logger.info(f"  -> max_iters: {config.max_iters:,}")

    # Log model info
    logger.info("-" * 70)
    logger.info("Model configuration:")
    kv_info = f", KV heads: {config.n_kv_head} ({config.kv_ratio}:1)" if config.kv_ratio > 1 else ""
    logger.info(f"  Depth: {config.n_layer}, Aspect ratio: {config.aspect_ratio}, Head dim: {config.head_dim}")
    logger.info(f"  -> n_embd: {config.n_embd}, Q heads: {config.n_head}{kv_info}")
    logger.info(f"  Block size: {config.block_size}, Vocab size: {vocab_size:,}")
    logger.info(f"  Parameters: {model.get_num_params():,} ({model.get_num_params() / 1e6:.2f}M)")

    # MFU setup
    flops_per_token = model.estimate_flops_per_token()
    gpu_peak_flops = get_gpu_peak_flops()
    logger.info(f"  FLOPs/token: {flops_per_token:,}")
    if gpu_peak_flops is not None:
        logger.info(f"  GPU peak FLOPS: {gpu_peak_flops:.2e} ({torch.cuda.get_device_name()})")
    else:
        logger.info("  GPU peak FLOPS: unknown (MFU will not be reported)")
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
    if config.core_interval > 0:
        logger.info(f"  CORE eval every: {config.core_interval} iters (max {config.core_max_per_task} examples/task)")
    if config.bpb_interval > 0:
        logger.info(f"  BPB eval every: {config.bpb_interval} iters")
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

    optim_groups = [
        {"params": decay_params, "weight_decay": config.weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]

    # Optimizer selection: 8-bit > fused > standard
    if config.use_8bit_adamw and config.use_fused_adamw:
        logger.warning("Both use_8bit_adamw and use_fused_adamw set; using 8-bit AdamW")

    if config.use_8bit_adamw and device.type == "cuda":
        import bitsandbytes as bnb
        optimizer = bnb.optim.AdamW8bit(optim_groups, lr=config.learning_rate, betas=(0.9, 0.95))
        optimizer_type = "8-bit AdamW"
    elif config.use_8bit_adamw and device.type != "cuda":
        logger.warning("8-bit AdamW only available on CUDA devices, using standard AdamW")
        optimizer = torch.optim.AdamW(optim_groups, lr=config.learning_rate, betas=(0.9, 0.95))
        optimizer_type = "AdamW"
    else:
        use_fused = config.use_fused_adamw and device.type == "cuda"
        optimizer = torch.optim.AdamW(optim_groups, lr=config.learning_rate, betas=(0.9, 0.95), fused=use_fused)
        optimizer_type = "fused AdamW" if use_fused else "AdamW"
        if config.use_fused_adamw and device.type != "cuda":
            logger.warning("Fused AdamW only available on CUDA devices, using standard AdamW")

    logger.info(f"Optimizer: {optimizer_type} with {len(decay_params)} decay params, {len(no_decay_params)} no-decay params")

    # Save config
    with open(checkpoint_dir / "train_config.json", "w") as f:
        json.dump(asdict(config), f, indent=2)
    with open(checkpoint_dir / "model_config.json", "w") as f:
        json.dump(asdict(model_config), f, indent=2)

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

    # Stability monitor
    stability_monitor = StabilityMonitor(model, config, logger)
    logger.info(f"Stability monitor: {len(stability_monitor.param_groups)} param groups "
                f"({', '.join(sorted(stability_monitor.param_groups))})")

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
    mfu_avg = RunningAverage(window_size=100)

    # Latency tracking (sync GPU for accurate timing)
    latency = LatencyTracker(window_size=100, device=device)

    # Gradient accumulation setup
    grad_accum_steps = config.gradient_accumulation_steps

    # Create profiler context (use nullcontext if profiling is disabled)
    profiler_context = profiler_manager.create_profiler() if profiler_manager else nullcontext()

    with profiler_context:
        for iter_num in range(config.max_iters):
            with latency.total_timer() as total_timer:
                # Update learning rate
                lr = get_lr(iter_num, config)
                for param_group in optimizer.param_groups:
                    param_group["lr"] = lr

                # Gradient accumulation loop
                optimizer.zero_grad(set_to_none=True)
                # Accumulate loss on GPU to avoid per-step CPU-GPU sync
                accum_loss_tensor = torch.zeros(1, device=device)
                data_time = 0.0
                forward_time = 0.0
                backward_time = 0.0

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

                    # Accumulate loss on GPU (no CPU sync)
                    accum_loss_tensor += loss.detach()

                # Update timing averages
                latency.update("data", data_time)
                latency.update("forward", forward_time)
                latency.update("backward", backward_time)

                # Average loss on GPU
                accum_loss_tensor = accum_loss_tensor / grad_accum_steps

                # Gradient clipping
                with latency.timer() as t:
                    if scaler is not None:
                        scaler.unscale_(optimizer)
                    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                latency.update("clip_grad", t.elapsed)

                # Optimizer step (before loss sync to let GPU work)
                with latency.timer() as t:
                    if scaler is not None:
                        scaler.step(optimizer)
                        scaler.update()
                    else:
                        optimizer.step()
                latency.update("optimizer", t.elapsed)

                # Sync loss to CPU (deferred - allows overlap with optimizer step)
                accum_loss = accum_loss_tensor.item()

                # NaN/Inf check
                if stability_monitor.check_nan(accum_loss, grad_norm, iter_num) and config.nan_abort:
                    logger.info(f"Aborting training at iter {iter_num} due to NaN/Inf")
                    break

            latency.update("total", total_timer.elapsed)

            # Step the profiler after each training iteration
            if profiler_manager is not None:
                profiler_manager.step()
                if profiler_manager.is_complete:
                    logger.info(f"Profiling complete at iter {iter_num}, stopping early.")
                    break

            # Update running averages
            loss_avg.update(accum_loss)

            # Loss spike check
            stability_monitor.check_loss_spike(accum_loss, loss_avg.average(), iter_num)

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

                # Compute MFU
                mfu = None
                if gpu_peak_flops is not None:
                    mfu = (tokens_per_sec * flops_per_token) / gpu_peak_flops
                    mfu_avg.update(mfu)

                # Build log message
                msg = (
                    f"iter {iter_num:5d}/{config.max_iters} ({progress:5.1f}%) | "
                    f"loss {accum_loss:.4f} (avg {loss_avg.average():.4f}) | "
                    f"grad {grad_norm:.2f} | lr {lr:.2e} | "
                    f"{tokens_per_sec:,.0f} tok/s | "
                )
                if mfu is not None:
                    msg += f"MFU {mfu * 100:.1f}% | "
                msg += f"elapsed {format_time(elapsed)} | ETA {format_time(eta)}"
                logger.info(msg)

                # Log detailed timing breakdown
                timing = latency.get_summary()
                total_ms = timing["total"]
                accounted = timing['data'] + timing['forward'] + timing['backward'] + timing['clip_grad'] + timing['optimizer']
                other_ms = total_ms - accounted
                logger.info(
                    f"  time: data {timing['data']:.1f} | fwd {timing['forward']:.1f} | "
                    f"bwd {timing['backward']:.1f} | "
                    f"clip {timing['clip_grad']:.1f} | opt {timing['optimizer']:.1f} | "
                    f"other {other_ms:.1f} | total {total_ms:.1f}ms"
                )

                # Log detailed data loading breakdown
                logger.info(f"  data: {train_loader.get_timing_summary()}")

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

                # Per-layer stability metrics
                stability_metrics = stability_monitor.compute_metrics(lr)
                logger.info(stability_monitor.format_summary(stability_metrics))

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
                    wb_metrics["train/flops"] = tokens_per_sec * flops_per_token
                    if mfu is not None:
                        wb_metrics["train/mfu"] = mfu
                    if gpu_info:
                        gpu_util, mem_used, mem_total, mem_util = gpu_info
                        if gpu_util is not None:
                            wb_metrics["gpu/utilization"] = gpu_util
                        wb_metrics["gpu/memory_used_gb"] = mem_used
                    wb_metrics.update(stability_monitor.get_wandb_metrics(stability_metrics))
                    wandb.log(wb_metrics, step=iter_num)

            # Evaluation and checkpointing
            if iter_num > 0 and iter_num % config.eval_interval == 0:
                eval_loss = estimate_loss(model, eval_loader, config, device_type, amp_dtype)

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
                    if scaler is not None:
                        checkpoint["scaler"] = scaler.state_dict()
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
                sample = generate_sample(model, tokenizer, device, prompt="The", max_tokens=config.sample_tokens, device_type=device_type, amp_dtype=amp_dtype)
                # Truncate and clean up sample for logging
                sample_display = sample.replace("\n", " ")[:200]
                logger.info(f"  >>> {sample_display}...")
                logger.info("")

                # W&B sample table
                if wandb is not None:
                    table = wandb.Table(columns=["iter", "prompt", "generated"])
                    table.add_data(iter_num, "The", sample)
                    wandb.log({"samples": table}, step=iter_num)

            # CORE evaluation
            if config.core_interval > 0 and iter_num > 0 and iter_num % config.core_interval == 0:
                logger.info("-" * 70)
                logger.info(f"CORE evaluation at iter {iter_num}:")
                core_results = evaluate_core(
                    model,
                    tokenizer,
                    device,
                    max_seq_len=config.block_size,
                    max_per_task=config.core_max_per_task,
                    device_type=device_type,
                    amp_dtype=amp_dtype,
                )
                logger.info(f"  CORE metric: {core_results['core_metric']:.4f}")
                logger.info("-" * 70)

                # W&B CORE metrics
                if wandb is not None:
                    core_metrics = {"core/metric": core_results["core_metric"]}
                    for task_name, centered_acc in core_results["centered_results"].items():
                        # Sanitize task name for W&B (replace special chars)
                        safe_name = task_name.replace(" ", "_").replace("-", "_")
                        core_metrics[f"core/{safe_name}"] = centered_acc
                    wandb.log(core_metrics, step=iter_num)

            # BPB evaluation
            if config.bpb_interval > 0 and iter_num > 0 and iter_num % config.bpb_interval == 0:
                logger.info("-" * 70)
                logger.info(f"BPB evaluation at iter {iter_num}:")
                bpb_results = compute_bpb(
                    model,
                    eval_loader,
                    tokenizer,
                    device,
                    max_batches=config.eval_iters,
                    device_type=device_type,
                    amp_dtype=amp_dtype,
                )
                logger.info(f"  BPB: {bpb_results['bpb']:.4f}")
                logger.info(f"  Avg token length: {bpb_results['avg_token_length']:.2f} bytes")
                logger.info("-" * 70)

                # W&B BPB metrics
                if wandb is not None:
                    wandb.log({
                        "eval/bpb": bpb_results["bpb"],
                        "eval/avg_token_length": bpb_results["avg_token_length"],
                    }, step=iter_num)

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

    # Stop prefetch thread
    train_loader.stop()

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
    if scaler is not None:
        checkpoint["scaler"] = scaler.state_dict()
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
    if mfu_avg.values:
        logger.info(f"  Avg MFU:          {mfu_avg.average() * 100:.1f}%")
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
    parser.add_argument("--aspect_ratio", type=int, default=64, help="Aspect ratio (base_dim = n_layer * aspect_ratio)")
    parser.add_argument("--head_dim", type=int, default=64, help="Dimension per attention head")
    parser.add_argument("--kv_ratio", type=int, default=1, help="Q-to-KV head ratio (1 = MHA, >1 = GQA)")
    # Training args
    parser.add_argument("--batch_size", type=int, default=32, help="Device batch size")
    parser.add_argument("--total_batch_size", type=int, default=16384, help="Total batch size in tokens (for gradient accumulation)")
    parser.add_argument("--learning_rate", type=float, default=3e-4, help="Max learning rate")
    parser.add_argument("--weight_decay", type=float, default=0.1, help="Weight decay")
    parser.add_argument("--max_iters", type=int, default=None, help="Total training iterations (auto from Chinchilla if not set)")
    parser.add_argument("--data_param_ratio", type=float, default=20.0, help="Chinchilla data-to-param ratio for auto max_iters")
    parser.add_argument("--warmup_iters", type=int, default=100, help="Warmup iterations")

    # Logging args
    parser.add_argument("--log_interval", type=int, default=10, help="Log every N iterations")
    parser.add_argument("--eval_interval", type=int, default=100, help="Eval every N iterations")
    parser.add_argument("--eval_tokens", type=int, default=524288, help="Tokens to use for evaluation")
    parser.add_argument("--sample_interval", type=int, default=100, help="Generate samples every N iterations")
    parser.add_argument("--checkpoint_dir", type=str, default="checkpoints", help="Checkpoint directory")

    # CORE evaluation
    parser.add_argument("--core_interval", type=int, default=0, help="Evaluate CORE metric every N iterations (0 = disabled)")
    parser.add_argument("--core_max_per_task", type=int, default=-1, help="Max examples per CORE task (-1 = all)")

    # BPB evaluation
    parser.add_argument("--bpb_interval", type=int, default=0, help="Evaluate BPB every N iterations (0 = disabled)")

    # Device
    parser.add_argument("--device", type=str, default="auto", help="Device (auto, cpu, cuda, mps)")

    # Optimization args
    parser.add_argument("--cudnn-benchmark", action="store_true", help="Enable cudnn.benchmark for algorithm autotuning")
    parser.add_argument("--tf32-matmul", action="store_true", help="Enable TF32 matmul precision (Ampere+ GPUs)")
    parser.add_argument("--use-fused-adamw", action="store_true", help="Use fused AdamW optimizer (CUDA only)")
    parser.add_argument("--torch-compile-mode", type=str, default="default",
                        choices=["default", "reduce-overhead", "max-autotune"],
                        help="torch.compile mode (default: default)")
    parser.add_argument("--activation-checkpointing", action="store_true",
                        help="Enable activation checkpointing to reduce memory")
    parser.add_argument("--use-8bit-adamw", action="store_true",
                        help="Use 8-bit AdamW optimizer (CUDA only, requires bitsandbytes)")
    parser.add_argument("--use-flex-attention", action="store_true",
                        help="Use FlexAttention instead of SDPA")
    parser.add_argument("--use-triton-kernels", action="store_true",
                        help="Use Triton fused kernels (RoPE)")

    # Profiling args
    parser.add_argument("--profile", action="store_true", help="Enable PyTorch profiler")
    parser.add_argument("--profile_wait_steps", type=int, default=5, help="Steps to wait before profiling starts")
    parser.add_argument("--profile_warmup_steps", type=int, default=3, help="Warmup steps for profiler")
    parser.add_argument("--profile_active_steps", type=int, default=5, help="Steps to actively profile")
    parser.add_argument("--profile_output_dir", type=str, default="profile_logs", help="Directory for profiler output")

    # Stability monitoring args
    parser.add_argument("--loss_spike_threshold", type=float, default=2.0, help="Warn if loss > threshold * running avg")
    parser.add_argument("--nan_abort", action=argparse.BooleanOptionalAction, default=True, help="Abort training on NaN/Inf")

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
        aspect_ratio=args.aspect_ratio,
        head_dim=args.head_dim,
        kv_ratio=args.kv_ratio,
        batch_size=args.batch_size,
        total_batch_size=args.total_batch_size,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        max_iters=args.max_iters,
        data_param_ratio=args.data_param_ratio,
        warmup_iters=args.warmup_iters,
        log_interval=args.log_interval,
        eval_interval=args.eval_interval,
        eval_tokens=args.eval_tokens,
        sample_interval=args.sample_interval,
        checkpoint_dir=args.checkpoint_dir,
        core_interval=args.core_interval,
        core_max_per_task=args.core_max_per_task,
        bpb_interval=args.bpb_interval,
        device=args.device,
        cudnn_benchmark=args.cudnn_benchmark,
        tf32_matmul=args.tf32_matmul,
        use_fused_adamw=args.use_fused_adamw,
        torch_compile_mode=args.torch_compile_mode,
        activation_checkpointing=args.activation_checkpointing,
        use_8bit_adamw=args.use_8bit_adamw,
        use_flex_attention=args.use_flex_attention,
        use_triton_kernels=args.use_triton_kernels,
        loss_spike_threshold=args.loss_spike_threshold,
        nan_abort=args.nan_abort,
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
