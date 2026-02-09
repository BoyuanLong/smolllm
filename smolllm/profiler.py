#!/usr/bin/env python3
"""PyTorch profiler integration for GPU utilization analysis."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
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
        # Export TensorBoard trace (also produces a Chrome-compatible trace)
        tb_dir = self._output_dir / "tensorboard"
        tb_dir.mkdir(exist_ok=True)
        tb_handler = torch.profiler.tensorboard_trace_handler(str(tb_dir))
        tb_handler(prof)
        logger.info(f"TensorBoard trace exported to: {tb_dir}")

        # Record path to the trace file written by the TB handler
        traces = sorted(tb_dir.glob("*.json"))
        self._trace_path = traces[-1] if traces else tb_dir

        # Export stacks only if with_stack was enabled
        if self.config.with_stack:
            metric = "self_cuda_time_total" if self.device.type == "cuda" else "self_cpu_time_total"
            stacks_path = tb_dir / f"stacks_{self._step_count}.txt"
            prof.export_stacks(str(stacks_path), metric)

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

        # Get key averages table
        key_averages = self._profiler.key_averages()
        sort_by = "cuda_time" if self.device.type == "cuda" else "cpu_time"
        lines.append(f"\nTop operations by {sort_by}:")
        lines.append(key_averages.table(sort_by=sort_by, row_limit=15))

        # Memory info
        lines.append("")
        mem_info = get_memory_snapshot(self.device)
        if mem_info:
            lines.append(mem_info)

        # Trace file location
        tb_dir = self._output_dir / "tensorboard"
        lines.append("")
        lines.append(f"Trace file: {self._trace_path}")
        lines.append("  Also viewable in chrome://tracing")
        lines.append("")
        lines.append(f"TensorBoard logs: {tb_dir}")
        lines.append(f"  Run: tensorboard --logdir {tb_dir}")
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
