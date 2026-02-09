#!/usr/bin/env python3
"""PyTorch profiler integration for GPU utilization analysis."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

import torch
from torch.profiler import ProfilerActivity, profile, schedule

if TYPE_CHECKING:
    from torch.profiler import profile as ProfileType

logger = logging.getLogger(__name__)


@dataclass
class ProfileConfig:
    """Configuration for PyTorch profiler."""

    enabled: bool = False
    wait_steps: int = 5  # Steps before warmup starts
    warmup_steps: int = 3  # Warmup steps (profiler active but not recording)
    active_steps: int = 5  # Steps to actively profile
    output_dir: str = "profile_logs"

    # What to profile
    record_shapes: bool = True
    profile_memory: bool = True
    with_stack: bool = False  # Can be expensive
    with_flops: bool = True  # Estimate FLOPS (CUDA only)
    with_modules: bool = True  # Show nn.Module hierarchy in trace

    @property
    def total_steps(self) -> int:
        """Total steps needed for one profiling cycle."""
        return self.wait_steps + self.warmup_steps + self.active_steps


@dataclass
class ProfilerManager:
    """Manages PyTorch profiler lifecycle."""

    config: ProfileConfig
    device: torch.device
    _profiler: "ProfileType | None" = field(default=None, init=False)
    _output_dir: Path = field(default=None, init=False)
    _trace_path: Path | None = field(default=None, init=False)
    _step_count: int = field(default=0, init=False)
    _profiling_complete: bool = field(default=False, init=False)

    def __post_init__(self) -> None:
        self._output_dir = Path(self.config.output_dir)
        self._output_dir.mkdir(parents=True, exist_ok=True)

    def _get_activities(self) -> list[ProfilerActivity]:
        """Get profiler activities based on device."""
        activities = [ProfilerActivity.CPU]
        if self.device.type == "cuda":
            activities.append(ProfilerActivity.CUDA)
        return activities

    def _trace_handler(self, prof: "ProfileType") -> None:
        """Handle trace export when profiling cycle completes."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self._trace_path = self._output_dir / f"trace_{timestamp}.json"

        # Export Chrome trace
        prof.export_chrome_trace(str(self._trace_path))
        logger.info(f"Chrome trace exported to: {self._trace_path}")

        # Export TensorBoard trace
        tb_dir = self._output_dir / "tensorboard"
        tb_dir.mkdir(exist_ok=True)
        tb_handler = torch.profiler.tensorboard_trace_handler(str(tb_dir))
        tb_handler(prof)
        logger.info(f"TensorBoard trace exported to: {tb_dir}")

        # Export stacks only if with_stack was enabled
        if self.config.with_stack:
            metric = "self_cuda_time_total" if self.device.type == "cuda" else "self_cpu_time_total"
            prof.export_stacks(str(tb_dir / f"stacks_{timestamp}.txt"), metric)

        self._profiling_complete = True

    def create_profiler(self) -> "ProfileType":
        """Create and return a configured profiler context."""
        prof_schedule = schedule(
            wait=self.config.wait_steps,
            warmup=self.config.warmup_steps,
            active=self.config.active_steps,
            repeat=1,  # Only run once
        )

        activities = self._get_activities()

        self._profiler = profile(
            activities=activities,
            schedule=prof_schedule,
            on_trace_ready=self._trace_handler,
            record_shapes=self.config.record_shapes,
            profile_memory=self.config.profile_memory,
            with_stack=self.config.with_stack,
            with_flops=self.config.with_flops and self.device.type == "cuda",
            with_modules=self.config.with_modules,
        )

        return self._profiler

    def step(self) -> None:
        """Call after each training iteration."""
        if self._profiler is not None:
            self._profiler.step()
            self._step_count += 1

    @property
    def is_complete(self) -> bool:
        """Check if profiling has completed."""
        return self._profiling_complete

    @property
    def trace_path(self) -> Path | None:
        """Path to the exported trace file."""
        return self._trace_path

    def get_summary(self) -> str:
        """Generate a summary of profiling results."""
        if self._profiler is None:
            return "Profiler not initialized"

        if not self._profiling_complete:
            return f"Profiling in progress ({self._step_count}/{self.config.total_steps} steps)"

        lines = []
        lines.append("=" * 80)
        lines.append("GPU PROFILER SUMMARY")
        lines.append("=" * 80)

        # Get key averages
        key_averages = self._profiler.key_averages()

        # Sort by CUDA time if available, else CPU time
        if self.device.type == "cuda":
            sorted_events = sorted(key_averages, key=lambda e: e.cuda_time_total, reverse=True)
            lines.append("\nTop operations by CUDA time:")
            lines.append(f"{'Name':<50} {'Self CUDA':>12} {'CUDA total':>12} {'Calls':>8}")
            lines.append("-" * 82)

            for event in sorted_events[:15]:
                name = event.key[:50]
                self_cuda = f"{event.self_cuda_time_total / 1000:.2f}ms"
                cuda_total = f"{event.cuda_time_total / 1000:.2f}ms"
                calls = str(event.count)
                lines.append(f"{name:<50} {self_cuda:>12} {cuda_total:>12} {calls:>8}")
        else:
            sorted_events = sorted(key_averages, key=lambda e: e.cpu_time_total, reverse=True)
            lines.append("\nTop operations by CPU time:")
            lines.append(f"{'Name':<50} {'Self CPU':>12} {'CPU total':>12} {'Calls':>8}")
            lines.append("-" * 82)

            for event in sorted_events[:15]:
                name = event.key[:50]
                self_cpu = f"{event.self_cpu_time_total / 1000:.2f}ms"
                cpu_total = f"{event.cpu_time_total / 1000:.2f}ms"
                calls = str(event.count)
                lines.append(f"{name:<50} {self_cpu:>12} {cpu_total:>12} {calls:>8}")

        # Memory info
        lines.append("")
        mem_info = get_memory_snapshot(self.device)
        if mem_info:
            lines.append(mem_info)

        # Trace file location
        lines.append("")
        lines.append(f"Chrome trace: {self._trace_path}")
        lines.append("  Open chrome://tracing and load the trace file to visualize")
        lines.append("")
        lines.append(f"TensorBoard logs: {self._output_dir / 'tensorboard'}")
        lines.append("  Run: tensorboard --logdir profile_logs/tensorboard")
        lines.append("=" * 80)

        return "\n".join(lines)


def get_memory_snapshot(device: torch.device) -> str | None:
    """Capture current GPU memory state."""
    if device.type == "cuda":
        allocated = torch.cuda.memory_allocated(device) / 1024**3
        reserved = torch.cuda.memory_reserved(device) / 1024**3
        max_allocated = torch.cuda.max_memory_allocated(device) / 1024**3
        return f"Memory: allocated {allocated:.2f}GB (peak {max_allocated:.2f}GB), reserved {reserved:.2f}GB"
    elif device.type == "mps":
        # MPS has limited memory introspection
        allocated = torch.mps.current_allocated_memory() / 1024**3
        return f"Memory: allocated {allocated:.2f}GB (MPS)"
    return None


def format_profiler_summary(prof: "ProfileType", device: torch.device) -> str:
    """Generate actionable summary tables from profiler results.

    This is a standalone function for use outside ProfilerManager.
    """
    lines = []
    lines.append("=" * 80)
    lines.append("PROFILER SUMMARY")
    lines.append("=" * 80)

    key_averages = prof.key_averages()

    if device.type == "cuda":
        # CUDA-specific summary
        lines.append("\nTop 10 CUDA operations by total time:")
        lines.append(
            key_averages.table(
                sort_by="cuda_time_total",
                row_limit=10,
            )
        )

        # Memory operations
        lines.append("\nTop 5 memory-intensive operations:")
        mem_sorted = sorted(
            [e for e in key_averages if e.cuda_memory_usage > 0],
            key=lambda x: x.cuda_memory_usage,
            reverse=True,
        )[:5]
        for event in mem_sorted:
            mem_mb = event.cuda_memory_usage / 1024**2
            lines.append(f"  {event.key}: {mem_mb:.1f}MB")
    else:
        # CPU summary
        lines.append("\nTop 10 CPU operations by total time:")
        lines.append(
            key_averages.table(
                sort_by="cpu_time_total",
                row_limit=10,
            )
        )

    return "\n".join(lines)
