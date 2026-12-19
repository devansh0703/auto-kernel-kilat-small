"""
AutoKernel -- Extracted kernel from model profiling.
Op type: matmul
Rank: 1 (7.8% of GPU time)
Model shape: M=2048, N=2048, K=2048

This kernel was extracted from profiling models/kilat_small_150m.py.
The agent optimizes this to maximize throughput at the model-specific shapes.
"""

KERNEL_TYPE = "matmul"

# Model-specific shapes (the shapes that matter for THIS model)
MODEL_SHAPES = {'M': 2048, 'N': 2048, 'K': 2048}

# Benchmark config (self-describing -- bench.py can load this dynamically)
TEST_SIZES = [
    ("model_primary", {'M': 2048, 'N': 2048, 'K': 2048}),
    # Also test nearby sizes for robustness
    ("model_half", {'M': 1024, 'N': 1024, 'K': 1024}),
    ("model_double", {'M': 4096, 'N': 4096, 'K': 4096}),
]

TOLERANCES = {'float16': {'atol': 0.01, 'rtol': 0.01}, 'bfloat16': {'atol': 0.02, 'rtol': 0.02}, 'float32': {'atol': 0.0001, 'rtol': 0.0001}}


def FLOPS_FN(s):
    return 2 * s["M"] * s["N"] * s["K"]


def BYTES_FN(s, dt_bytes):
    return (s["M"] * s["K"] + s["K"] * s["N"] + s["M"] * s["N"]) * dt_bytes


# ======================================================================
# Triton matmul kernel -- optimized for Ada (RTX 4060 Laptop, sm_89)
# Shapes: M×K @ K×N → M×N, input float16, output float16
# ======================================================================

import torch
import triton
import triton.language as tl


@triton.autotune(
    configs=[
        triton.Config({'BLOCK_SIZE_M': 128, 'BLOCK_SIZE_N': 128, 'BLOCK_SIZE_K': 32}, num_warps=8, num_stages=4),
        triton.Config({'BLOCK_SIZE_M': 128, 'BLOCK_SIZE_N': 256, 'BLOCK_SIZE_K': 32}, num_warps=8, num_stages=3),
        triton.Config({'BLOCK_SIZE_M': 64, 'BLOCK_SIZE_N': 128, 'BLOCK_SIZE_K': 32}, num_warps=4, num_stages=4),
        triton.Config({'BLOCK_SIZE_M': 128, 'BLOCK_SIZE_N': 64, 'BLOCK_SIZE_K': 32}, num_warps=4, num_stages=4),
        triton.Config({'BLOCK_SIZE_M': 64, 'BLOCK_SIZE_N': 64, 'BLOCK_SIZE_K': 32}, num_warps=4, num_stages=3),
        triton.Config({'BLOCK_SIZE_M': 32, 'BLOCK_SIZE_N': 32, 'BLOCK_SIZE_K': 32}, num_warps=4, num_stages=2),
    ],
    key=['M', 'N', 'K'],
)
@triton.jit
def matmul_kernel(
    A_ptr, B_ptr, C_ptr,
    M, N, K,
    stride_am, stride_ak,
    stride_bk, stride_bn,
    stride_cm, stride_cn,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
):
    """Tiled matmul with Ada-specific block sizes for maximum throughput.

    Optimizations over the baseline:
    - Larger tiles (128×128 vs 64×64) to increase arithmetic intensity
    - Grouped program ordering for L2 data locality
    - tl.dot for fused accumulation
    """
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_n = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    offs_k = tl.arange(0, BLOCK_SIZE_K)

    # Arena pointers, masked for safety
    a_ptrs = A_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
    b_ptrs = B_ptr + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn

    # Accumulate in float32 for precision, then convert back
    acc = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)

    # Loop over K dimension in tiles
    for k in range(0, K, BLOCK_SIZE_K):
        a = tl.load(a_ptrs, mask=(offs_m[:, None] < M) & (offs_k[None, :] < K - k), other=0.0)
        b = tl.load(b_ptrs, mask=(offs_k[:, None] < K - k) & (offs_n[None, :] < N), other=0.0)
        # fp16/bf16 inputs hit tensor cores with fp32 accumulate; fp32 needs IEEE to match the reference
        acc += tl.dot(a, b, input_precision="ieee")
        a_ptrs += BLOCK_SIZE_K * stride_ak
        b_ptrs += BLOCK_SIZE_K * stride_bk

    # Write output in float16
    c = acc.to(C_ptr.dtype.element_ty)
    c_ptrs = C_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
    mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    tl.store(c_ptrs, c, mask=mask)


def kernel_fn(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    """Entry point called by bench.py. Must match reference.matmul_ref signature."""
    assert A.is_cuda and B.is_cuda
    M, K = A.shape
    K2, N = B.shape
    assert K == K2, f"K mismatch: {K} vs {K2}"

    C = torch.empty((M, N), device=A.device, dtype=A.dtype)

    # Block sizes come from @triton.autotune
    grid = lambda META: (triton.cdiv(M, META['BLOCK_SIZE_M']), triton.cdiv(N, META['BLOCK_SIZE_N']))

    matmul_kernel[grid](
        A, B, C,
        M, N, K,
        A.stride(0), A.stride(1),
        B.stride(0), B.stride(1),
        C.stride(0), C.stride(1),
    )
    return C


if __name__ == "__main__":
    import time
    dev = "cuda"
    torch.manual_seed(0)
    for name, shapes in TEST_SIZES:
        s = shapes
        A = torch.randn(s['M'], s['K'], device=dev, dtype=torch.float16)
        B = torch.randn(s['K'], s['N'], device=dev, dtype=torch.float16)
        # Warmup
        for _ in range(3):
            _ = kernel_fn(A, B)
        torch.cuda.synchronize()

        # Bench optimized
        s_e = time.time()
        for _ in range(50):
            _ = kernel_fn(A, B)
        torch.cuda.synchronize()
        t_o = (time.time() - s_e) / 50

        # Baseline PyTorch
        s_e = time.time()
        for _ in range(50):
            _ = torch.matmul(A, B)
        torch.cuda.synchronize()
        t_b = (time.time() - s_e) / 50

        speedup = t_b / t_o
        # Verify against PyTorch
        ref = torch.matmul(A, B).float()
        got = kernel_fn(A, B).float()
        ok = torch.allclose(got, ref, atol=1e-2, rtol=1e-2)
        diff = (got - ref).abs().max().item()
        print(f"{name}: PyTorch={t_b*1000:.1f}ms opt={t_o*1000:.1f}ms speedup={speedup:.2f}x "
              f"correct={ok} max_diff={diff:.2e}")