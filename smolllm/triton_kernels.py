"""Triton fused kernels for training speed optimization."""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _fused_rope_fwd_kernel(
    X_ptr,          # input tensor (B, n_head, T, head_dim)
    OUT_ptr,        # output tensor (B, n_head, T, head_dim)
    COS_ptr,        # cos table (T, head_dim // 2)
    SIN_ptr,        # sin table (T, head_dim // 2)
    stride_xb,      # stride for batch dim
    stride_xh,      # stride for head dim
    stride_xt,      # stride for seq dim
    stride_xd,      # stride for head_dim dim
    stride_ct,      # stride for cos/sin seq dim
    stride_cd,      # stride for cos/sin half_dim dim
    T: tl.constexpr,
    half_dim: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Fused RoPE forward kernel.

    Each program handles one (batch, head, seq_pos) and processes
    all dimension pairs.
    """
    pid = tl.program_id(0)
    # Decode (batch, head, seq_pos) from flattened pid
    num_heads = tl.num_programs(1)
    b = pid
    h = tl.program_id(1)
    t = tl.program_id(2)

    # Offsets for even/odd elements
    d_offsets = tl.arange(0, BLOCK_D)
    mask = d_offsets < half_dim

    # Load cos/sin for this position
    cos_ptrs = COS_ptr + t * stride_ct + d_offsets * stride_cd
    sin_ptrs = SIN_ptr + t * stride_ct + d_offsets * stride_cd
    cos_val = tl.load(cos_ptrs, mask=mask, other=1.0).to(tl.float32)
    sin_val = tl.load(sin_ptrs, mask=mask, other=0.0).to(tl.float32)

    # Load even and odd elements
    base = b * stride_xb + h * stride_xh + t * stride_xt
    even_ptrs = X_ptr + base + (2 * d_offsets) * stride_xd
    odd_ptrs = X_ptr + base + (2 * d_offsets + 1) * stride_xd
    x_even = tl.load(even_ptrs, mask=mask, other=0.0).to(tl.float32)
    x_odd = tl.load(odd_ptrs, mask=mask, other=0.0).to(tl.float32)

    # Apply rotation
    out_even = x_even * cos_val - x_odd * sin_val
    out_odd = x_even * sin_val + x_odd * cos_val

    # Store results
    out_even_ptrs = OUT_ptr + base + (2 * d_offsets) * stride_xd
    out_odd_ptrs = OUT_ptr + base + (2 * d_offsets + 1) * stride_xd
    tl.store(out_even_ptrs, out_even, mask=mask)
    tl.store(out_odd_ptrs, out_odd, mask=mask)


@triton.jit
def _fused_rope_bwd_kernel(
    GRAD_OUT_ptr,   # gradient from upstream (B, n_head, T, head_dim)
    GRAD_IN_ptr,    # gradient to input (B, n_head, T, head_dim)
    COS_ptr,        # cos table (T, head_dim // 2)
    SIN_ptr,        # sin table (T, head_dim // 2)
    stride_xb,
    stride_xh,
    stride_xt,
    stride_xd,
    stride_ct,
    stride_cd,
    T: tl.constexpr,
    half_dim: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Fused RoPE backward kernel.

    Rotation is invertible: backward uses negated sin.
    """
    pid = tl.program_id(0)
    b = pid
    h = tl.program_id(1)
    t = tl.program_id(2)

    d_offsets = tl.arange(0, BLOCK_D)
    mask = d_offsets < half_dim

    # Load cos/sin
    cos_ptrs = COS_ptr + t * stride_ct + d_offsets * stride_cd
    sin_ptrs = SIN_ptr + t * stride_ct + d_offsets * stride_cd
    cos_val = tl.load(cos_ptrs, mask=mask, other=1.0).to(tl.float32)
    sin_val = tl.load(sin_ptrs, mask=mask, other=0.0).to(tl.float32)

    # Load gradient even/odd
    base = b * stride_xb + h * stride_xh + t * stride_xt
    even_ptrs = GRAD_OUT_ptr + base + (2 * d_offsets) * stride_xd
    odd_ptrs = GRAD_OUT_ptr + base + (2 * d_offsets + 1) * stride_xd
    g_even = tl.load(even_ptrs, mask=mask, other=0.0).to(tl.float32)
    g_odd = tl.load(odd_ptrs, mask=mask, other=0.0).to(tl.float32)

    # Inverse rotation (negate sin)
    out_even = g_even * cos_val + g_odd * sin_val
    out_odd = -g_even * sin_val + g_odd * cos_val

    # Store
    out_even_ptrs = GRAD_IN_ptr + base + (2 * d_offsets) * stride_xd
    out_odd_ptrs = GRAD_IN_ptr + base + (2 * d_offsets + 1) * stride_xd
    tl.store(out_even_ptrs, out_even, mask=mask)
    tl.store(out_odd_ptrs, out_odd, mask=mask)


def _next_power_of_2(n: int) -> int:
    """Return the smallest power of 2 >= n."""
    n -= 1
    n |= n >> 1
    n |= n >> 2
    n |= n >> 4
    n |= n >> 8
    n |= n >> 16
    return n + 1


def _rope_triton_fwd(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply RoPE forward using Triton kernel."""
    B, n_head, T, head_dim = x.shape
    half_dim = head_dim // 2
    BLOCK_D = _next_power_of_2(half_dim)

    out = torch.empty_like(x)

    grid = (B, n_head, T)
    _fused_rope_fwd_kernel[grid](
        x, out, cos, sin,
        x.stride(0), x.stride(1), x.stride(2), x.stride(3),
        cos.stride(0), cos.stride(1),
        T=T, half_dim=half_dim, BLOCK_D=BLOCK_D,
    )
    return out


def _rope_triton_bwd(grad_out: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply RoPE backward using Triton kernel."""
    B, n_head, T, head_dim = grad_out.shape
    half_dim = head_dim // 2
    BLOCK_D = _next_power_of_2(half_dim)

    grad_in = torch.empty_like(grad_out)

    grid = (B, n_head, T)
    _fused_rope_bwd_kernel[grid](
        grad_out, grad_in, cos, sin,
        grad_out.stride(0), grad_out.stride(1), grad_out.stride(2), grad_out.stride(3),
        cos.stride(0), cos.stride(1),
        T=T, half_dim=half_dim, BLOCK_D=BLOCK_D,
    )
    return grad_in


@torch.library.custom_op("smolllm::rope_fwd", mutates_args=())
def _rope_fwd_op(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    return _rope_triton_fwd(x.contiguous(), cos, sin)


@_rope_fwd_op.register_fake
def _rope_fwd_fake(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    return torch.empty_like(x.contiguous())


@torch.library.custom_op("smolllm::rope_bwd", mutates_args=())
def _rope_bwd_op(grad_output: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    return _rope_triton_bwd(grad_output.contiguous(), cos, sin)


@_rope_bwd_op.register_fake
def _rope_bwd_fake(grad_output: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    return torch.empty_like(grad_output)


def _rope_autograd_bwd(ctx, grad_output):
    cos, sin = ctx.cos, ctx.sin
    grad_input = torch.ops.smolllm.rope_bwd(grad_output, cos, sin)
    return grad_input, None, None


def _rope_fwd_setup_context(ctx, inputs, output):
    x, cos, sin = inputs
    ctx.cos = cos
    ctx.sin = sin


_rope_fwd_op.register_autograd(_rope_autograd_bwd, setup_context=_rope_fwd_setup_context)


def fused_apply_rotary_emb(
    xq: torch.Tensor, xk: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply rotary positional embeddings using fused Triton kernels.

    Args:
        xq: Query tensor of shape (B, n_head, T, head_dim)
        xk: Key tensor of shape (B, n_head, T, head_dim)
        cos: Cosine table of shape (T, head_dim // 2)
        sin: Sine table of shape (T, head_dim // 2)

    Returns:
        Tuple of rotated (xq, xk) tensors.
    """
    xq_out = torch.ops.smolllm.rope_fwd(xq, cos, sin)
    xk_out = torch.ops.smolllm.rope_fwd(xk, cos, sin)
    return xq_out, xk_out
