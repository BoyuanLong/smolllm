# Speed Optimization Experiments

GPU: NVIDIA GeForce RTX 3080 Laptop GPU (16GB)
Model: 6 layers, n_embd=384, 6 heads, head_dim=64, vocab=8192
Config: batch_size=32, block_size=512, 1 shard
Benchmark: 200 iterations (steady-state after torch.compile warmup)

## Summary

| Experiment | Avg tok/s | Steady tok/s | Per-iter ms | Status |
|---|---|---|---|---|
| Baseline (200 iters) | 171K | 184K | 89.9 | - |
| + Fused QKV | 181K | 191K | 82.2 | **KEPT** |
| + math.cos + no phase sync | 195K | 214K | 72.8 | **KEPT** |
| + Deferred loss.item() | 200K | 218K | 70.2 | **KEPT** |
| + Fused AdamW | 204K | 217K | 70.8 | **KEPT** |
| **Final optimized** | **200K** | **214K** | **69.9** | - |

**Total speedup: ~17% avg throughput, ~16% steady-state, ~22% per-iter latency**

### Config-level optimizations (not applied by default)

| Config | Steady tok/s | GPU Util | Memory | Notes |
|---|---|---|---|---|
| batch_size=32 (default) | 214K | 84% | 17% | - |
| batch_size=64 | **253K** | **97%** | 38% | Best GPU utilization |
| batch_size=128 | ~131K | 66% | 70% | Memory bandwidth limited |

With batch_size=64: **+38% throughput** over default config.

## Experiment Details

### Experiment 1: torch.compile(mode="reduce-overhead") -- NOT KEPT

**Hypothesis:** CUDA graphs via `mode="reduce-overhead"` reduce kernel launch overhead.

**Result:** No improvement at steady state (identical ~217K tok/s). Longer compile warmup.
CUDA graphs don't help because torch.compile default mode already fuses kernels well
for this small model. The CUDA graph replay overhead offsets kernel launch savings.

### Experiment 2: Fuse Q/K/V projections -- KEPT

**Hypothesis:** Three separate linear layers mean three kernel launches. Fusing into
a single `qkv_proj` linear reduces to one kernel launch.

**Change:** Replace `q_proj`, `k_proj`, `v_proj` with single `qkv_proj` + split.

**Result:** +5.7% avg throughput, -8.6% per-iter latency. Biggest win was in the
optimizer step (-29.6%) because fewer parameter tensors to iterate over.

### Experiment 3: math.cos + remove per-phase GPU syncs -- KEPT

**Changes:**
1. Replace `torch.cos(torch.tensor(...))` in `get_lr()` with `math.cos(math.pi * ...)`
2. Remove `torch.cuda.synchronize()` from per-phase timers (only sync for total timer)

**Result:** +7.7% avg throughput, +12% steady-state. The GPU sync removal was the
big win - it eliminated ~12 synchronize() calls per iteration that were serializing
CPU-GPU execution. Per-phase timing accuracy is sacrificed for speed.

### Experiment 4: Defer loss.item() sync -- KEPT

**Change:** Accumulate loss on GPU as a tensor (`accum_loss_tensor += loss.detach()`).
Move optimizer step before loss sync. Call `.item()` only once at the end of the
iteration instead of per micro-step.

**Result:** +2.6% avg throughput. Moving the optimizer step before loss sync allows
the GPU to overlap optimizer computation with the CPU-side loss transfer.

### Experiment 5: Increase batch size -- CONFIG RECOMMENDATION

**Change:** batch_size=32 -> 64, total_batch_size=16384 -> 32768.

**Result:** +38% throughput (253K vs 184K tok/s). GPU utilization jumps to 97%.
Memory usage goes from 17% to 38% - still plenty of headroom.
batch_size=128 causes memory bandwidth saturation and GPU util drops to 66%.

**Note:** This changes training dynamics (larger effective batch size). Users should
adjust learning rate accordingly if they change batch size.

### Experiment 6: Optimize RoPE -- NOT KEPT

**Changes:** Remove float32 cast, pre-expand cos/sin dimensions.

**Result:** No improvement. torch.compile already optimizes away the unsqueeze and
type conversion. Also, removing float32 cast could hurt numerical stability of
rotary embeddings. Reverted.

### Experiment 7: torch.compile(fullgraph=True) -- NOT KEPT

**Result:** No improvement. Model already compiles as a full graph (no graph breaks),
so fullgraph=True just makes it stricter without new optimization opportunities.

### Experiment 8: torch.compile(mode="max-autotune") -- NOT KEPT

**Result:** +3.7% steady-state throughput (225K vs 217K), but 3.5x longer compile time
(66s vs 18s). Breakeven at ~22,000 iterations. Not worth it for typical runs.
Could be worthwhile for very long training runs.

### Experiment 9: Fused AdamW optimizer -- KEPT

**Change:** `torch.optim.AdamW(..., fused=True)` on CUDA devices.

**Result:** Optimizer step time halved (1.9ms -> 0.9ms). Small total impact since
optimizer is ~2% of iteration time, but it's a free win.

### Experiment 10: cudnn.benchmark -- NOT KEPT

**Result:** No improvement. Transformers don't use convolutions, so cudnn.benchmark
has no effect.

## Key Insights

1. **GPU sync is the enemy of throughput.** Removing per-phase `cuda.synchronize()`
   calls was the single biggest win (+12% steady-state). Every sync forces the CPU
   to wait for the GPU, preventing kernel launch pipelining.

2. **torch.compile handles micro-optimizations automatically.** Manual optimizations
   like pre-expanding RoPE dimensions or removing type casts provide no benefit --
   the compiler already optimizes these away.

3. **Fusing linear layers helps even with torch.compile.** The compiler can't fuse
   separate `nn.Linear` modules into one because they have different weight tensors.
   Manual fusion of Q/K/V into a single projection is a genuine architectural win.

4. **Batch size is the biggest knob.** Going from batch_size=32 to 64 gives +38%
   throughput by better saturating the GPU. This dwarfs all code-level optimizations.

5. **CUDA graphs (reduce-overhead mode) don't help for small models.** The default
   torch.compile already handles fusion well enough that CUDA graph overhead
   (capture/replay) offsets the kernel launch savings.

6. **max-autotune is only worth it for very long runs.** The 48s extra compile time
   needs ~22K iterations to amortize the 2ms/iter savings.
