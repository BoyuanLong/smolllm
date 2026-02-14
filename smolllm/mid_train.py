#!/usr/bin/env python3
"""Mid-training (supervised fine-tuning) script.

Fine-tunes a pretrained GPT model on instruction/conversation data.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import sys
import time
from collections import deque
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import torch

from smolllm.model import GPT, GPTConfig
from smolllm.sft_dataset import (
    CustomJSON,
    GSM8K,
    MMLU,
    SFTDataLoader,
    SimpleSpelling,
    SmolTalk,
    SpellingBee,
    TaskMixture,
)
from smolllm.tokenizer import TiktokenTokenizer
from smolllm.train import (
    RunningAverage,
    StabilityMonitor,
    Timer,
    format_time,
    generate_sample,
    get_autocast_config,
    get_gpu_memory_info,
    get_gpu_peak_flops,
    get_gpu_utilization,
    setup_logging,
)


@dataclass
class MidTrainConfig:
    """Mid-training (SFT) configuration."""

    # checkpoint
    checkpoint_path: str = "checkpoints/best_model.pt"  # pretrained checkpoint to load
    tokenizer_path: str = "checkpoints/tokenizer.json"

    # SFT data paths
    identity_conversations: str = "data/sft/identity_conversations.jsonl"

    # model (overridden by checkpoint)
    block_size: int = 512

    # training
    batch_size: int = 16  # smaller batch size for SFT
    total_batch_size: int = 8192  # total batch size in tokens
    learning_rate: float = 1e-4  # lower LR for fine-tuning
    weight_decay: float = 0.1
    max_iters: int = 10000  # fewer iterations for SFT
    warmup_iters: int = 100
    lr_decay_iters: int | None = None  # None = max_iters
    min_lr: float = 1e-5

    # logging
    log_interval: int = 10
    eval_interval: int = 100
    checkpoint_dir: str = "checkpoints/sft"
    sample_interval: int = 100
    sample_tokens: int = 100

    # device
    device: str = "auto"

    # wandb
    wandb_project: str = "smolllm-sft"
    wandb_run_name: str | None = None
    no_wandb: bool = False

    # stability monitoring
    loss_spike_threshold: float = 2.0
    nan_abort: bool = True

    @property
    def tokens_per_batch(self) -> int:
        """Tokens per micro batch."""
        return self.batch_size * self.block_size

    @property
    def gradient_accumulation_steps(self) -> int:
        """Number of gradient accumulation steps."""
        return max(1, self.total_batch_size // self.tokens_per_batch)


def get_lr(it: int, config: MidTrainConfig) -> float:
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


def load_checkpoint(checkpoint_path: str, device: torch.device) -> tuple[GPT, dict, GPTConfig]:
    """Load a pretrained checkpoint.

    Returns:
        (model, checkpoint_dict, model_config)
    """
    print(f"Loading checkpoint from {checkpoint_path}...")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)

    # Extract model config
    model_config = GPTConfig(**checkpoint["model_config"])

    # Create model
    model = GPT(model_config).to(device)

    # Load weights (handle torch.compile prefixes)
    state_dict = checkpoint["model"]
    # Remove _orig_mod. prefix if present
    cleaned_state_dict = {}
    for k, v in state_dict.items():
        cleaned_key = k.replace("_orig_mod.", "")
        cleaned_state_dict[cleaned_key] = v

    model.load_state_dict(cleaned_state_dict)

    print(f"✓ Loaded checkpoint from iter {checkpoint.get('iter_num', 'unknown')}")
    print(f"✓ Best loss: {checkpoint.get('best_loss', 'unknown'):.4f}")

    return model, checkpoint, model_config


def create_task_mixture(identity_conversations_path: str) -> tuple[TaskMixture, TaskMixture]:
    """Create train and eval task mixtures.

    Returns:
        (train_dataset, val_dataset)
    """
    # Train mixture (848K total examples)
    train_dataset = TaskMixture([
        SmolTalk(split="train"),  # 460K
        MMLU(subset="auxiliary_train", split="train"),  # 100K
        GSM8K(subset="main", split="train"),  # 8K
        CustomJSON(filepath=identity_conversations_path),  # 1K
        CustomJSON(filepath=identity_conversations_path),  # 1K (2 epochs)
        SimpleSpelling(size=200000, split="train"),  # 200K
        SpellingBee(size=80000, split="train"),  # 80K
    ])

    # Val mixture (~39K examples)
    val_dataset = TaskMixture([
        SmolTalk(split="test"),  # 24K
        MMLU(subset="all", split="test", stop=5200),  # 5.2K
        GSM8K(subset="main", split="test", stop=420),  # 420
    ], shuffle=False)  # Don't shuffle eval

    return train_dataset, val_dataset


@torch.no_grad()
def estimate_loss(
    model: GPT,
    eval_loader: SFTDataLoader,
    max_batches: int,
    device_type: str = "cpu",
    amp_dtype: torch.dtype = torch.bfloat16,
) -> float:
    """Estimate loss over eval dataset."""
    model.eval()
    losses = []

    eval_loader.reset()
    for i in range(max_batches):
        try:
            x, y = eval_loader.get_batch()
            if x is None:
                break
            with torch.amp.autocast(device_type=device_type, dtype=amp_dtype):
                _, loss = model(x, y)
            losses.append(loss.item())
        except StopIteration:
            break

    model.train()
    if not losses:
        return float("inf")
    return sum(losses) / len(losses)


def mid_train(config: MidTrainConfig) -> None:
    """Main mid-training loop."""
    # Setup checkpoint directory and logging
    checkpoint_dir = Path(config.checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logging(checkpoint_dir, log_file="mid_train.log")

    # Log start time
    start_time = datetime.now()
    logger.info("=" * 70)
    logger.info(f"Mid-training started at {start_time.strftime('%Y-%m-%d %H:%M:%S')}")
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

    # Mixed precision setup
    amp_dtype, use_scaler, device_type = get_autocast_config(device)
    scaler = torch.amp.GradScaler(device_type) if use_scaler else None
    logger.info(f"Mixed precision: {amp_dtype}, scaler: {use_scaler}")

    # Load tokenizer
    logger.info(f"Loading tokenizer from {config.tokenizer_path}")
    tokenizer = TiktokenTokenizer.load(config.tokenizer_path)
    vocab_size = tokenizer.vocab_size
    logger.info(f"Vocab size: {vocab_size:,}")

    # Load pretrained checkpoint
    model, checkpoint, model_config = load_checkpoint(config.checkpoint_path, device)

    # Compile model
    torch.set_float32_matmul_precision("high")
    logger.info("Compiling model with torch.compile...")
    model = torch.compile(model)

    # Log model info
    logger.info("-" * 70)
    logger.info("Model configuration:")
    logger.info(f"  Layers: {model_config.n_layer}")
    logger.info(f"  Embedding dim: {model_config.n_embd}")
    logger.info(f"  Heads: {model_config.n_head}")
    logger.info(f"  Block size: {model_config.block_size}")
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

    # Create SFT datasets
    logger.info("Creating task mixture datasets...")
    train_dataset, val_dataset = create_task_mixture(config.identity_conversations)
    logger.info(f"Train dataset: {len(train_dataset):,} examples")
    logger.info(f"Val dataset: {len(val_dataset):,} examples")

    # Create data loaders
    train_loader = SFTDataLoader(
        dataset=train_dataset,
        tokenizer=tokenizer,
        block_size=config.block_size,
        batch_size=config.batch_size,
        device=device,
        shuffle=True,
        infinite=True,
    )

    val_loader = SFTDataLoader(
        dataset=val_dataset,
        tokenizer=tokenizer,
        block_size=config.block_size,
        batch_size=config.batch_size,
        device=device,
        shuffle=False,
        infinite=False,
    )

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
    logger.info(f"  Batch size: {config.batch_size}, Block size: {config.block_size}")
    logger.info(f"  Gradient accumulation steps: {grad_accum_steps}")
    logger.info(f"  Total batch size: {tokens_per_iter:,} tokens/iter")
    logger.info(f"  Max iters: {config.max_iters:,}")
    logger.info(f"  Learning rate: {config.learning_rate:.2e} -> {config.min_lr:.2e}")
    logger.info(f"  Warmup iters: {config.warmup_iters}")
    logger.info("-" * 70)

    # Optimizer (only optimize parameters that require grad)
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

    # Optionally load optimizer state from checkpoint
    if "optimizer" in checkpoint:
        logger.info("Loading optimizer state from checkpoint...")
        try:
            optimizer.load_state_dict(checkpoint["optimizer"])
            logger.info("✓ Optimizer state loaded")
        except Exception as e:
            logger.warning(f"Could not load optimizer state: {e}")

    # Save config
    with open(checkpoint_dir / "mid_train_config.json", "w") as f:
        json.dump(asdict(config), f, indent=2)
    with open(checkpoint_dir / "model_config.json", "w") as f:
        json.dump(asdict(model_config), f, indent=2)

    # Stability monitor
    stability_monitor = StabilityMonitor(model, config, logger)

    # Training state
    logger.info("")
    logger.info("Starting mid-training...")
    logger.info("")

    model.train()
    best_loss = float("inf")
    train_start = time.time()
    iter_start = time.time()

    # Running averages
    loss_avg = RunningAverage(window_size=100)
    tokens_per_sec_avg = RunningAverage(window_size=100)
    mfu_avg = RunningAverage(window_size=100)

    # Gradient accumulation setup
    grad_accum_steps = config.gradient_accumulation_steps

    for iter_num in range(config.max_iters):
        # Update learning rate
        lr = get_lr(iter_num, config)
        for param_group in optimizer.param_groups:
            param_group["lr"] = lr

        # Gradient accumulation loop
        optimizer.zero_grad(set_to_none=True)
        accum_loss = 0.0

        for micro_step in range(grad_accum_steps):
            x, y = train_loader.get_batch()

            # Forward pass
            with torch.amp.autocast(device_type=device_type, dtype=amp_dtype):
                _, loss = model(x, y)

            # Backward pass
            scaled_loss = loss / grad_accum_steps
            if scaler is not None:
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()

            accum_loss += loss.item()

        # Average loss
        accum_loss = accum_loss / grad_accum_steps

        # Gradient clipping
        if scaler is not None:
            scaler.unscale_(optimizer)
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

        # NaN check
        if stability_monitor.check_nan(accum_loss, grad_norm, iter_num) and config.nan_abort:
            logger.info(f"Aborting training at iter {iter_num} due to NaN/Inf")
            break

        # Optimizer step
        if scaler is not None:
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()

        # Update running averages
        loss_avg.update(accum_loss)

        # Loss spike check
        stability_monitor.check_loss_spike(accum_loss, loss_avg.average(), iter_num)

        # Logging
        if iter_num % config.log_interval == 0:
            iter_end = time.time()
            dt = iter_end - iter_start
            iter_start = iter_end

            tokens_per_sec = tokens_per_iter * config.log_interval / dt if dt > 0 else 0
            tokens_per_sec_avg.update(tokens_per_sec)

            # Compute MFU
            mfu = None
            if gpu_peak_flops is not None:
                mfu = (tokens_per_sec * flops_per_token) / gpu_peak_flops
                mfu_avg.update(mfu)

            progress = (iter_num + 1) / config.max_iters * 100
            elapsed = iter_end - train_start
            eta = elapsed / max(1, iter_num) * (config.max_iters - iter_num) if iter_num > 0 else 0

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

            # GPU info
            gpu_info = get_gpu_utilization()
            if gpu_info:
                gpu_util, mem_used, mem_total, mem_util = gpu_info
                if gpu_util is not None:
                    logger.info(f"  gpu: util {gpu_util:.0f}% | mem {mem_used:.1f}/{mem_total:.1f}GB ({mem_util:.0f}%)")

            # Stability metrics
            stability_metrics = stability_monitor.compute_metrics(lr)
            logger.info(stability_monitor.format_summary(stability_metrics))

            # W&B
            if wandb is not None:
                wb_metrics = {
                    "train/loss": accum_loss,
                    "train/loss_avg": loss_avg.average(),
                    "train/lr": lr,
                    "train/grad_norm": grad_norm.item() if torch.is_tensor(grad_norm) else grad_norm,
                    "train/tokens_per_sec": tokens_per_sec,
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

        # Evaluation
        if iter_num > 0 and iter_num % config.eval_interval == 0:
            eval_loss = estimate_loss(model, val_loader, max_batches=100, device_type=device_type, amp_dtype=amp_dtype)

            logger.info("-" * 70)
            logger.info(f"Evaluation at iter {iter_num}:")
            logger.info(f"  Train loss (avg): {loss_avg.average():.4f}")
            logger.info(f"  Eval loss:        {eval_loss:.4f}")

            mem_info = get_gpu_memory_info()
            if mem_info:
                logger.info(f"  {mem_info}")

            if eval_loss < best_loss:
                improvement = (best_loss - eval_loss) / best_loss * 100 if best_loss != float("inf") else 0
                best_loss = eval_loss
                checkpoint_data = {
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "model_config": asdict(model_config),
                    "iter_num": iter_num,
                    "best_loss": best_loss,
                }
                if scaler is not None:
                    checkpoint_data["scaler"] = scaler.state_dict()
                torch.save(checkpoint_data, checkpoint_dir / "best_sft_model.pt")
                logger.info(f"  New best model saved! (loss: {best_loss:.4f}, improvement: {improvement:.1f}%)")
            else:
                logger.info(f"  Best loss so far: {best_loss:.4f}")
            logger.info("-" * 70)

            if wandb is not None:
                wandb.log({"eval/loss": eval_loss, "eval/best_loss": best_loss}, step=iter_num)

        # Generate sample
        if iter_num > 0 and iter_num % config.sample_interval == 0:
            logger.info("")
            logger.info(f"Sample generation at iter {iter_num}:")
            prompts = [
                "Spell the word 'strawberry'.",
                "How many 'r' are in 'strawberry'?",
                "What is 2 + 2?",
            ]
            for prompt in prompts:
                sample = generate_sample(
                    model, tokenizer, device,
                    prompt=prompt,
                    max_tokens=config.sample_tokens,
                    device_type=device_type,
                    amp_dtype=amp_dtype,
                )
                sample_display = sample.replace("\n", " ")[:200]
                logger.info(f"  Q: {prompt}")
                logger.info(f"  A: {sample_display}")
            logger.info("")

    # Training complete
    train_end = time.time()
    total_time = train_end - train_start

    # Save final checkpoint
    final_checkpoint = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "model_config": asdict(model_config),
        "iter_num": config.max_iters,
        "best_loss": best_loss,
    }
    if scaler is not None:
        final_checkpoint["scaler"] = scaler.state_dict()
    torch.save(final_checkpoint, checkpoint_dir / "final_sft_model.pt")

    # Final summary
    logger.info("")
    logger.info("=" * 70)
    logger.info("Mid-training complete!")
    logger.info("=" * 70)
    logger.info(f"  Total time:       {format_time(total_time)}")
    logger.info(f"  Final train loss: {loss_avg.average():.4f}")
    logger.info(f"  Best eval loss:   {best_loss:.4f}")
    logger.info(f"  Avg throughput:   {tokens_per_sec_avg.average():,.0f} tokens/sec")
    if mfu_avg.values:
        logger.info(f"  Avg MFU:          {mfu_avg.average() * 100:.1f}%")
    logger.info("")
    logger.info(f"  Checkpoints:      {checkpoint_dir}")
    logger.info(f"    - best_sft_model.pt")
    logger.info(f"    - final_sft_model.pt")
    logger.info("=" * 70)

    if wandb is not None:
        wandb.finish()


def main():
    parser = argparse.ArgumentParser(description="Mid-train (SFT) GPT model on conversational data")

    # Checkpoint args
    parser.add_argument(
        "--checkpoint_path",
        type=str,
        default="checkpoints/best_model.pt",
        help="Path to pretrained checkpoint",
    )
    parser.add_argument(
        "--tokenizer_path",
        type=str,
        default="checkpoints/tokenizer.json",
        help="Path to tokenizer file",
    )

    # Data args
    parser.add_argument(
        "--identity_conversations",
        type=str,
        default="data/sft/identity_conversations.jsonl",
        help="Path to identity_conversations.jsonl",
    )

    # Model args
    parser.add_argument("--block_size", type=int, default=512, help="Context length")

    # Training args
    parser.add_argument("--batch_size", type=int, default=16, help="Device batch size")
    parser.add_argument("--total_batch_size", type=int, default=8192, help="Total batch size in tokens")
    parser.add_argument("--learning_rate", type=float, default=1e-4, help="Max learning rate")
    parser.add_argument("--weight_decay", type=float, default=0.1, help="Weight decay")
    parser.add_argument("--max_iters", type=int, default=10000, help="Total training iterations")
    parser.add_argument("--warmup_iters", type=int, default=100, help="Warmup iterations")

    # Logging args
    parser.add_argument("--log_interval", type=int, default=10, help="Log every N iterations")
    parser.add_argument("--eval_interval", type=int, default=100, help="Eval every N iterations")
    parser.add_argument("--sample_interval", type=int, default=100, help="Generate samples every N iterations")
    parser.add_argument("--checkpoint_dir", type=str, default="checkpoints/sft", help="Checkpoint directory")

    # Device
    parser.add_argument("--device", type=str, default="auto", help="Device (auto, cpu, cuda, mps)")

    # W&B args
    parser.add_argument("--wandb_project", type=str, default="smolllm-sft", help="W&B project name")
    parser.add_argument("--wandb_run_name", type=str, default=None, help="W&B run name")
    parser.add_argument("--no_wandb", action="store_true", help="Disable W&B logging")

    # Stability
    parser.add_argument("--loss_spike_threshold", type=float, default=2.0, help="Warn if loss > threshold * running avg")
    parser.add_argument("--nan_abort", action=argparse.BooleanOptionalAction, default=True, help="Abort on NaN/Inf")

    args = parser.parse_args()

    config = MidTrainConfig(
        checkpoint_path=args.checkpoint_path,
        tokenizer_path=args.tokenizer_path,
        identity_conversations=args.identity_conversations,
        block_size=args.block_size,
        batch_size=args.batch_size,
        total_batch_size=args.total_batch_size,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        max_iters=args.max_iters,
        warmup_iters=args.warmup_iters,
        log_interval=args.log_interval,
        eval_interval=args.eval_interval,
        sample_interval=args.sample_interval,
        checkpoint_dir=args.checkpoint_dir,
        device=args.device,
        loss_spike_threshold=args.loss_spike_threshold,
        nan_abort=args.nan_abort,
        wandb_project=args.wandb_project,
        wandb_run_name=args.wandb_run_name,
        no_wandb=args.no_wandb,
    )

    mid_train(config)


if __name__ == "__main__":
    main()
