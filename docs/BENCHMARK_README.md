# Benchmark Tool - Quick Reference

## Prerequisites

Before running benchmarks, ensure you have:

1. **Trained tokenizer**:
   ```bash
   # Download data
   uv run python -m smolllm.dataset --num_shards 1

   # Train tokenizer
   uv run python -m smolllm.train_tokenizer --vocab_size 8192 --num_shards 1
   ```

2. **At least 1 data shard** in `data/` directory

## Quick Start

### Run Baseline Benchmark

```bash
uv run python -m smolllm.benchmark --output baseline.json
```

This runs 100 benchmark iterations (after 10 warmup iterations) and saves results to `baseline.json`.

**Expected runtime**: 2-5 minutes on GPU, 10-20 minutes on CPU

### Run with Optimization Flag

```bash
# Test cudnn.benchmark
uv run python -m smolllm.benchmark --cudnn-benchmark --output optimized.json

# Test TF32 matmul (CUDA only)
uv run python -m smolllm.benchmark --tf32-matmul --output optimized.json

# Test fused AdamW (CUDA only)
uv run python -m smolllm.benchmark --use-fused-adamw --output optimized.json

# Test torch.compile mode
uv run python -m smolllm.benchmark --torch-compile-mode reduce-overhead --output optimized.json
```

### Compare Results

```bash
uv run python -m smolllm.benchmark --compare baseline.json optimized.json
```

**Output example**:
```
======================================================================
BENCHMARK COMPARISON
======================================================================
Baseline: baseline.json
Current:  optimized.json
======================================================================

Throughput (tokens/sec):
  Baseline: 15,234
  Current:  16,026
  ✓ Delta:    +792 (+5.2%)

Time per iteration (ms):
  Baseline: 210.4
  Current:  201.8
  ✓ Delta:    -8.6 (-4.1%)

...
```

## Common Options

### Benchmark Configuration

```bash
# Run fewer iterations (faster, less accurate)
uv run python -m smolllm.benchmark --num-iters 50 --warmup-iters 5

# Run more iterations (slower, more accurate)
uv run python -m smolllm.benchmark --num-iters 200 --warmup-iters 20

# Use specific device
uv run python -m smolllm.benchmark --device cuda    # Force CUDA
uv run python -m smolllm.benchmark --device cpu     # Force CPU
```

### Model Configuration

```bash
# Larger model (slower, more realistic)
uv run python -m smolllm.benchmark \
  --depth 6 \
  --aspect-ratio 64 \
  --head-dim 64 \
  --device-batch-size 32

# Smaller model (faster iteration)
uv run python -m smolllm.benchmark \
  --depth 2 \
  --aspect-ratio 32 \
  --head-dim 32 \
  --device-batch-size 8
```

### Optimization Flags

```bash
# Combine multiple optimizations
uv run python -m smolllm.benchmark \
  --cudnn-benchmark \
  --tf32-matmul \
  --use-fused-adamw \
  --torch-compile-mode reduce-overhead \
  --output all_opts.json
```

## Output Format

Benchmark results are saved as JSON with this schema:

```json
{
  "config": {
    "num_iters": 100,
    "warmup_iters": 10,
    "seed": 42,
    "device_batch_size": 16,
    "block_size": 256,
    ...
  },
  "system": {
    "device": "cuda",
    "device_name": "NVIDIA RTX 4090",
    "pytorch_version": "2.0.0",
    "cuda_version": "12.1"
  },
  "metrics": {
    "throughput_tokens_per_sec": 15234.5,
    "time_per_iter_ms": 210.4,
    "timing_breakdown": {
      "data_ms": 12.1,
      "forward_ms": 45.2,
      "backward_ms": 89.3,
      "loss_item_ms": 3.2,
      "clip_grad_ms": 3.8,
      "optimizer_ms": 15.8,
      "total_ms": 210.4
    },
    "memory": {
      "allocated_gb": 3.2,
      "reserved_gb": 3.5,
      "peak_gb": 3.4
    },
    "gpu_utilization_pct": 87.3,
    "final_loss": 2.453,
    "loss_stddev": 0.123,
    "grad_norm_avg": 0.876
  },
  "timestamp": "2026-02-14T10:30:00Z"
}
```

## Interpreting Results

### Key Metrics

1. **throughput_tokens_per_sec** - Primary metric for performance
   - Higher is better
   - Compare before/after optimizations

2. **time_per_iter_ms** - Time per training iteration
   - Lower is better
   - Inverse of throughput

3. **timing_breakdown** - Where time is spent
   - Identify bottlenecks (data loading, forward, backward, optimizer)
   - Target optimizations at largest components

4. **gpu_utilization_pct** - GPU usage
   - 80-95% is ideal
   - <70% suggests CPU bottleneck or data loading issues
   - >95% suggests fully saturated (limited headroom)

5. **memory.peak_gb** - Peak GPU memory usage
   - Lower is better (enables larger batch sizes)
   - Track memory impact of optimizations

### Success Thresholds

- **≥ +5%**: Strong improvement, commit immediately
- **+2% to +5%**: Meaningful improvement, commit if tests pass
- **+1% to +2%**: Marginal, run 3x and average
- **-1% to +1%**: No change (within noise)
- **< -2%**: Regression, revert

## Troubleshooting

### "FileNotFoundError: tokenizer.json"

**Problem**: Tokenizer not trained yet.

**Solution**:
```bash
uv run python -m smolllm.dataset --num_shards 1
uv run python -m smolllm.train_tokenizer --num_shards 1
```

### "CUDA out of memory"

**Problem**: Batch size too large for GPU.

**Solution**: Reduce batch size or model size:
```bash
uv run python -m smolllm.benchmark --device-batch-size 8
```

### "Benchmark results vary by >5% between runs"

**Problem**: Insufficient warmup or system instability.

**Solution**:
1. Increase warmup iterations: `--warmup-iters 20`
2. Increase benchmark iterations: `--num-iters 200`
3. Close other GPU applications
4. Run multiple times and average

### "Comparison shows improvements but train.py is slower"

**Problem**: Benchmark uses smaller model/batch than production.

**Solution**: Configure benchmark to match production settings:
```bash
uv run python -m smolllm.benchmark \
  --depth 6 \
  --aspect-ratio 64 \
  --device-batch-size 32 \
  --block-size 512 \
  --gradient-accumulation-steps 16
```

## Tips

1. **Always run baseline first** - Establish reference point before optimizations

2. **One variable at a time** - Test optimizations individually to isolate impact

3. **Run 3x for marginal gains** - If delta is +1-2%, run multiple times to confirm

4. **Use same hardware** - Don't compare benchmarks across different machines

5. **Monitor GPU temperature** - Thermal throttling can skew results

6. **Close other applications** - Ensure GPU is dedicated to benchmark

7. **Use consistent settings** - Same num_iters, warmup_iters, seed across runs

## Next Steps

After benchmarking, see **[OPTIMIZATION_WORKFLOW.md](OPTIMIZATION_WORKFLOW.md)** for:
- Full optimization workflow
- Prioritized optimization opportunities
- Validation procedures
- Integration into production training
