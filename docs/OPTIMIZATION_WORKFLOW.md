# Training Speed Optimization Workflow

This guide provides a systematic approach to optimizing training performance through iterative experimentation, measurement, and validation.

## Table of Contents

1. [Overview](#overview)
2. [Quick Start](#quick-start)
3. [Workflow Process](#workflow-process)
4. [Optimization Opportunities](#optimization-opportunities)
5. [Safety & Validation](#safety--validation)
6. [Interpreting Results](#interpreting-results)
7. [Common Pitfalls](#common-pitfalls)
8. [Example Iteration](#example-iteration)

## Overview

### Purpose

The smolllm training code is already well-optimized with modern best practices (torch.compile, flash attention, mixed precision, gradient accumulation, prefetching). However, there are still significant optimization opportunities that could improve training throughput by 20-50% or more.

This workflow enables a **tight feedback loop**:
- Hypothesis → Implementation → Benchmark → Analyze → Commit/Revert

### Tools

- **`smolllm/benchmark.py`**: Quick (2-5 min) reproducible performance measurements
- **`smolllm/train.py`**: Production training with configurable optimization flags
- **Tests**: Correctness validation (`uv run pytest tests/ -v`)
- **Git**: Version control for tracking successful optimizations

### Key Principles

1. **One optimization per commit** - Isolate changes for clear attribution
2. **Benchmark first, then integrate** - Test in `benchmark.py`, then add to `train.py`
3. **Always validate correctness** - Run tests + short training run after each change
4. **Data-driven decisions** - Use benchmark comparisons, not intuition
5. **Revert regressions quickly** - If it's slower or breaks correctness, revert immediately
6. **Update baselines** - After successful optimization, make it the new baseline

## Quick Start

### 1. Run Baseline Benchmark

```bash
# Run baseline (uses current code as-is)
uv run python -m smolllm.benchmark --output baseline.json

# View results
cat baseline.json | jq '.metrics.throughput_tokens_per_sec'
```

**Baseline metrics to note:**
- Throughput (tokens/sec) - **primary metric**
- Time per iteration (ms)
- Timing breakdown (data, forward, backward, optimizer)
- GPU utilization (%)
- Memory usage (GB)

### 2. Make an Optimization

Pick an optimization from the [priority matrix](#optimization-priority-matrix) below. For your first optimization, start with one of these low-risk options:

```bash
# Example 1: Enable cudnn.benchmark
uv run python -m smolllm.benchmark --cudnn-benchmark --output optimized.json

# Example 2: Enable TF32 matmul precision
uv run python -m smolllm.benchmark --tf32-matmul --output optimized.json

# Example 3: Use fused AdamW (CUDA only)
uv run python -m smolllm.benchmark --use-fused-adamw --output optimized.json
```

### 3. Compare Results

```bash
uv run python -m smolllm.benchmark --compare baseline.json optimized.json
```

**Look for:**
- ✓ Green checkmarks = improvements (faster throughput, lower latency)
- ✗ Red X's = regressions (slower, higher latency)
- Delta percentage > 2% = meaningful change
- Delta percentage < 1% = noise/within margin of error

### 4. Validate Correctness

```bash
# Run tests
uv run pytest tests/ -v

# Short training run (check loss convergence)
uv run python -m smolllm.train --num_shards 1 --max_iters 500 --no_wandb
# Compare final loss to baseline (should be within 5-10%)
```

### 5. Commit or Revert

**If improvement ≥ 2% and tests pass:**
```bash
git add .
git commit -m "Optimize: Enable cudnn.benchmark (+5.2% throughput)

Benchmark results:
- Throughput: 15234 -> 16026 tok/s (+5.2%)
- Time/iter: 210.4 -> 199.8 ms (-5.0%)

Validation:
- All tests pass
- Loss at 500 iters: 2.453 (baseline: 2.467)"
```

**If regression or correctness issue:**
```bash
git restore .
# Document what didn't work in notes
```

**Update baseline for next iteration:**
```bash
mv optimized.json baseline.json
```

## Workflow Process

### 7-Step Optimization Cycle

1. **Baseline**: Run benchmark, save results
2. **Hypothesis**: Choose an optimization from priority matrix
3. **Implement**: Make the change (in `benchmark.py` first for rapid iteration)
4. **Benchmark**: Run new benchmark
5. **Compare**: Analyze delta vs baseline
6. **Validate**: Run tests + short training
7. **Decide**: Commit if improvement, revert if regression

### Expected Iteration Time

- Quick optimizations (flags): **5-10 minutes** per cycle
- Medium optimizations (kernel changes): **15-30 minutes** per cycle
- Complex optimizations (custom CUDA): **1-2 hours** per cycle

### Success Criteria

An optimization is successful if:
- ✓ Throughput improvement ≥ 2% (meaningful, outside noise)
- ✓ All tests pass
- ✓ Loss convergence similar to baseline (within 10% at 500 iters)
- ✓ No NaN/Inf stability issues

## Optimization Opportunities

### Optimization Priority Matrix

| Optimization | Impact | Complexity | Risk | Priority | Expected Gain |
|--------------|--------|------------|------|----------|---------------|
| Fix loss.item() sync | Med | Low | Low | **START HERE** | 5-10% |
| cudnn.benchmark=True | Low-Med | Low | Low | **START HERE** | 2-5% |
| TF32 matmul precision | Low-Med | Low | Low | **START HERE** | 2-5% |
| Fused AdamW | Medium | Low | Low | High | 3-8% |
| Activation checkpointing | High | Medium | Low | High | 30-40% memory |
| torch.compile modes | Medium | Low | Low | Medium | 5-15% |
| ZeRO optimizer (stage 1) | Med-High | Medium | Low | Medium | 10-20% memory |
| Custom CUDA kernels | High | High | Medium | Advanced | 20-50% |
| FlexAttention | Med-High | High | Medium | Advanced | 10-30% |

### High-Impact Optimizations

#### 1. Fix loss.item() GPU Sync (5-10% speedup)

**Problem**: In the gradient accumulation loop, calling `loss.item()` forces a CPU-GPU sync, blocking the training loop.

**Current code** (`train.py:708-710`):
```python
# Loss sync (forces GPU sync)
with latency.timer() as t:
    accum_loss += loss.item()
```

**Solution**: Move `loss.item()` calls outside the accumulation loop or use async collection.

**Implementation**:
```python
# Option 1: Collect tensors, sync once after loop
losses = []
for micro_step in range(grad_accum_steps):
    # ... forward/backward ...
    losses.append(loss.detach())  # No sync

# Sync once after loop
accum_loss = sum(l.item() for l in losses) / grad_accum_steps
```

**Validation**: Loss values should be identical to baseline.

#### 2. cudnn.benchmark=True (2-5% speedup)

**What it does**: Enables cuDNN autotuner to find optimal convolution/matmul algorithms for your specific input sizes.

**Implementation**:
```python
# Add to train.py device setup (around line 516)
if device.type == "cuda":
    torch.backends.cudnn.benchmark = True
```

**Trade-off**: Adds ~10-30s warmup time at start, saves time on every iteration.

**Validation**: No correctness risk (deterministic results within floating-point precision).

#### 3. TF32 Matmul Precision (2-5% speedup, CUDA only)

**What it does**: Uses TensorFloat-32 (19-bit precision) instead of full FP32 for matmul, 8x faster on Ampere+ GPUs.

**Implementation**:
```python
# Add to train.py device setup
if device.type == "cuda":
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
```

**Trade-off**: Slightly reduced precision (still more than FP16), negligible impact on convergence.

**Validation**: Loss curve should be nearly identical (within 1-2%).

#### 4. Fused AdamW (3-8% speedup, CUDA only)

**What it does**: Uses CUDA-fused AdamW implementation instead of Python loop.

**Implementation**:
```python
# In train.py optimizer setup (around line 620)
use_fused = device.type == "cuda"
optimizer = torch.optim.AdamW(optim_groups, lr=config.learning_rate,
                              betas=(0.9, 0.95), fused=use_fused)
```

**Validation**: Optimizer behavior should be identical.

#### 5. Activation Checkpointing (30-40% memory reduction)

**What it does**: Trades compute for memory by recomputing activations during backward pass instead of storing them.

**Impact**: Enables larger batch sizes (which can increase throughput despite slower per-iteration time).

**Implementation**:
```python
# In model.py Block.forward (around line 132)
from torch.utils.checkpoint import checkpoint

def forward(self, x, rope_cos, rope_sin):
    # Use gradient checkpointing for attention and MLP
    x = x + checkpoint(self.attn, F.rms_norm(x, self.norm_shape),
                       rope_cos, rope_sin, use_reentrant=False)
    x = x + checkpoint(self.mlp, F.rms_norm(x, self.norm_shape),
                       use_reentrant=False)
    return x
```

**Trade-off**: ~20-30% slower per-iteration, but allows 1.5-2x larger batches.

**Validation**: Loss curve should be identical (deterministic recomputation).

### Medium-Impact Optimizations

#### 6. torch.compile Modes (5-15% speedup)

**What it does**: Different compilation strategies trade compile time for runtime performance.

**Modes**:
- `"default"`: Balanced (current)
- `"reduce-overhead"`: Faster for small models, less graph breaks
- `"max-autotune"`: Aggressive kernel fusion, longer compile time

**Implementation**:
```python
# In train.py model compilation (around line 544)
compile_mode = "reduce-overhead"  # or "max-autotune"
model = torch.compile(model, mode=compile_mode)
```

**Trade-off**: Longer initial compile time (30s-5min for max-autotune).

**Validation**: Output should be identical across modes.

#### 7. ZeRO Optimizer (Stage 1) (10-20% memory reduction)

**What it does**: Shards optimizer states across GPUs (even single-GPU benefits from memory layout optimization).

**Implementation**: Requires DeepSpeed integration.

```python
# Requires deepspeed package
import deepspeed

# Configure ZeRO stage 1
ds_config = {
    "train_batch_size": config.total_batch_size,
    "gradient_accumulation_steps": grad_accum_steps,
    "fp16": {"enabled": use_scaler},
    "zero_optimization": {"stage": 1},
}

model_engine, optimizer, _, _ = deepspeed.initialize(
    model=model, model_parameters=model.parameters(),
    config=ds_config
)
```

**Trade-off**: Adds dependency, more complex training loop.

**Priority**: Medium (consider after exhausting simpler optimizations).

### Advanced Optimizations

#### 8. Custom CUDA Kernels (20-50% speedup)

**Opportunities**:
- Fused RoPE application (combine cos/sin rotation with QK projection)
- Fused RMSNorm + linear (combine normalization with next layer)
- Fused attention kernels (FlashAttention-3 with custom patterns)

**Implementation**: Requires CUDA expertise and Triton/CUDA programming.

**Priority**: Advanced (requires significant expertise).

**Resources**:
- [Triton tutorials](https://triton-lang.org/main/getting-started/tutorials/index.html)
- [FlashAttention-3 paper](https://arxiv.org/abs/2407.08608)

#### 9. FlexAttention (10-30% speedup, PyTorch 2.5+)

**What it does**: PyTorch native framework for custom attention patterns with kernel fusion.

**Use case**: Optimize causal masking, potentially combine with custom score functions.

**Implementation**: Requires PyTorch 2.5+ and experimental API.

```python
from torch.nn.attention.flex_attention import flex_attention, create_block_mask

def causal_mask(b, h, q_idx, kv_idx):
    return q_idx >= kv_idx

block_mask = create_block_mask(causal_mask, ...)
output = flex_attention(q, k, v, block_mask=block_mask)
```

**Priority**: Advanced (API still experimental).

## Safety & Validation

### Correctness Checks

After every optimization, run these checks:

#### 1. Unit Tests
```bash
uv run pytest tests/ -v
```
All tests must pass. If any fail, the optimization has broken correctness.

#### 2. Short Training Run
```bash
uv run python -m smolllm.train --num_shards 1 --max_iters 500 --no_wandb
```

**Check**:
- Loss at 500 iters should be within 10% of baseline
- No NaN/Inf values
- Gradient norms in expected range (0.5-2.0)

#### 3. Numerical Stability

Monitor these metrics during training:
- Loss spikes (should be rare, < 2x running average)
- Gradient norm explosions (> 10.0 is suspicious)
- Weight norm growth (should be gradual, not exponential)

### When to Revert

Immediately revert if:
- ❌ Any test fails
- ❌ Throughput regression > 2%
- ❌ Loss divergence (> 20% difference from baseline at 500 iters)
- ❌ NaN/Inf during training
- ❌ Gradient norm instability (frequent spikes > 5.0)

### Safe Experimentation

For risky optimizations:
1. Create a feature branch: `git checkout -b experiment-custom-rope-kernel`
2. Implement and test
3. If successful, merge to main
4. If failed, delete branch, document lessons learned

## Interpreting Results

### Reading Benchmark Comparisons

```
Throughput (tokens/sec):
  Baseline: 15,234
  Current:  16,026
  ✓ Delta:    +792 (+5.2%)
```

**Interpretation**:
- ✓ = Improvement (good)
- +5.2% = Meaningful gain (outside noise threshold)
- This optimization is a **keeper**

### Timing Breakdown Analysis

```
Timing breakdown (ms):
  forward     :   45.2 ->   42.1  ✓   -3.1 ( -6.9%)
  backward    :   89.3 ->   88.5  ✓   -0.8 ( -0.9%)
  optimizer   :   15.8 ->   12.3  ✓   -3.5 (-22.1%)
```

**Interpretation**:
- Forward pass improved 6.9% - indicates better kernel efficiency
- Backward barely changed - expected, dominated by autograd
- Optimizer improved 22% - fused AdamW likely applied here

### Memory Analysis

```
Memory (GB):
  Peak: 3.42 -> 2.51  ✓ -0.91 (-26.6%)
```

**Interpretation**:
- 26% memory reduction enables larger batches
- Run again with `--device-batch-size 20` to see throughput impact

### GPU Utilization

```
GPU utilization (%):
  Baseline: 87%
  Current:  92%
  ✓ Delta:    +5%
```

**Interpretation**:
- Higher GPU util = less CPU bottleneck, better hardware utilization
- <80% util = likely data loading or CPU overhead issues
- >95% util = fully saturated, limited headroom

### Delta Thresholds

| Delta | Interpretation | Action |
|-------|----------------|--------|
| > +5% | Strong improvement | Commit immediately, update baseline |
| +2% to +5% | Meaningful improvement | Commit if tests pass |
| +1% to +2% | Marginal (noise?) | Run 3x, take average. Commit if consistent |
| -1% to +1% | No change | Optimization had no effect, revert |
| -1% to -2% | Marginal regression | Revert unless memory/other benefit |
| < -2% | Regression | Revert immediately |

## Common Pitfalls

### 1. Benchmarking Too Few Iterations

**Problem**: High variance in short runs leads to false positives.

**Solution**: Use at least 100 iterations (default), run 3x and average for marginal gains.

### 2. Forgetting to Warm Up

**Problem**: torch.compile needs warmup iterations to stabilize.

**Solution**: Benchmark script includes 10 warmup iterations by default.

### 3. Changing Multiple Things at Once

**Problem**: Can't attribute gains/losses to specific changes.

**Solution**: One optimization per commit. Use git branches for complex multi-part changes.

### 4. Ignoring Correctness Validation

**Problem**: Fast but wrong is useless.

**Solution**: Always run tests + short training after each optimization.

### 5. Not Updating Baselines

**Problem**: Comparing to stale baseline loses compounding gains.

**Solution**: After each successful optimization, make it the new baseline.

### 6. Optimizing Noise

**Problem**: Chasing 1% gains that are within measurement error.

**Solution**: Focus on > 2% gains, run multiple trials for marginal cases.

### 7. Over-Optimizing Microbenchmarks

**Problem**: Benchmark with tiny model may not reflect production workload.

**Solution**: Periodically validate with full training run (--max_iters 5000).

## Example Iteration

### Complete Walkthrough: Enable cudnn.benchmark

**Goal**: Test whether `cudnn.benchmark=True` improves throughput.

#### Step 1: Run Baseline

```bash
uv run python -m smolllm.benchmark --output baseline.json
```

**Output**:
```
Throughput:     15,234 tokens/sec
Time per iter:  210.4 ms
GPU util:       87%
```

#### Step 2: Hypothesis

cudnn.benchmark enables the cuDNN autotuner to find optimal convolution algorithms. Expected gain: 2-5% throughput improvement.

#### Step 3: Test in Benchmark Script

```bash
uv run python -m smolllm.benchmark --cudnn-benchmark --output optimized.json
```

**Output**:
```
Throughput:     15,873 tokens/sec
Time per iter:  201.8 ms
GPU util:       89%
```

#### Step 4: Compare

```bash
uv run python -m smolllm.benchmark --compare baseline.json optimized.json
```

**Output**:
```
Throughput (tokens/sec):
  Baseline: 15,234
  Current:  15,873
  ✓ Delta:    +639 (+4.2%)

Time per iteration (ms):
  Baseline: 210.4
  Current:  201.8
  ✓ Delta:    -8.6 (-4.1%)
```

**Interpretation**: 4.2% improvement, meaningful gain!

#### Step 5: Validate

```bash
# Run tests
uv run pytest tests/ -v
# ✓ All tests pass

# Short training run
uv run python -m smolllm.train --num_shards 1 --max_iters 500 --no_wandb
# Loss at 500 iters: 2.451 (baseline was 2.467, within 1%)
```

#### Step 6: Integrate into train.py

Add the optimization to the production training script:

```python
# In train.py, around line 516 (after device setup)
if device.type == "cuda":
    torch.backends.cudnn.benchmark = True
    logger.info("Enabled cudnn.benchmark for optimal algorithm selection")
```

#### Step 7: Commit

```bash
git add smolllm/train.py
git commit -m "Optimize: Enable cudnn.benchmark (+4.2% throughput)

Enable cuDNN autotuner to select optimal convolution/matmul algorithms
for the specific input shapes in our training loop.

Benchmark results:
- Throughput: 15,234 -> 15,873 tok/s (+4.2%)
- Time/iter: 210.4 -> 201.8 ms (-4.1%)
- GPU util: 87% -> 89%

Validation:
- All tests pass
- Loss at 500 iters: 2.451 (baseline: 2.467, +0.6%)
- No stability issues

Trade-off: Adds ~10-30s warmup time at training start.

Co-Authored-By: Claude Sonnet 4.5 <noreply@anthropic.com>"
```

#### Step 8: Update Baseline

```bash
mv optimized.json baseline.json
```

**Next iteration**: Pick next optimization from priority matrix (e.g., TF32 matmul).

---

## Summary

This workflow enables systematic, data-driven optimization:

1. **Measure** with `benchmark.py` (reproducible, quick)
2. **Optimize** one change at a time
3. **Validate** correctness (tests + training)
4. **Commit** improvements, revert regressions
5. **Iterate** through priority matrix

**Expected outcome**: 20-50% cumulative throughput improvement over 10-20 optimization iterations.

**Remember**: Fast but wrong is useless. Always validate correctness.

Happy optimizing! 🚀
