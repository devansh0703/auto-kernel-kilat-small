# AutoKernel -- Aggregate Optimization Report

Generated: 2026-12-19 17:13:04 UTC

## Per-Kernel Summary

| Rank | Kernel | Op Type | Status | Baseline (TFLOPS) | Best (TFLOPS) | Speedup | Experiments | Kept | Keep Rate | Time (min) |
|------|--------|---------|--------|-------------------|---------------|---------|-------------|------|-----------|------------|
| 1 | kernel_matmul_1.py | matmul | DONE | 29.12 | 29.12 | 1.00x | 10 | 3 | 30% | 4039 |
| 2 | kernel_matmul_2.py | matmul | DONE | 29.12 | 29.12 | 1.00x | 5 | 0 | 0% | 39 |
| 3 | kernel_matmul_3.py | matmul | DONE | 29.00 | 29.00 | 1.00x | 6 | 1 | 17% | 45 |
| 4 | kernel_matmul_4.py | matmul | DONE | 28.17 | 28.17 | 1.00x | 7 | 1 | 14% | 48 |
| 5 | kernel_matmul_5.py | matmul | DONE | 28.56 | 28.56 | 1.00x | 6 | 1 | 17% | 49 |

## Aggregate Model Speedup (Amdahl's Law)

No measurable aggregate speedup yet.

Breakdown by kernel (fraction of total GPU time):

- **kernel_matmul_1.py**: 32.5% of GPU time, 1.00x speedup (0.0% time saved)
- **kernel_matmul_2.py**: 16.6% of GPU time, 1.00x speedup (0.0% time saved)
- **kernel_matmul_3.py**: 8.5% of GPU time, 1.00x speedup (0.0% time saved)
- **kernel_matmul_4.py**: 5.9% of GPU time, 1.00x speedup (0.0% time saved)
- **kernel_matmul_5.py**: 5.9% of GPU time, 1.00x speedup (0.0% time saved)

## Time Allocation

Total optimization time: 4220 minutes (70.3 hours)

- kernel_matmul_1.py: 4039 min (96%)
- kernel_matmul_2.py: 39 min (1%)
- kernel_matmul_3.py: 45 min (1%)
- kernel_matmul_4.py: 48 min (1%)
- kernel_matmul_5.py: 49 min (1%)

## Keep Rates

- kernel_matmul_1.py: 3/10 (30%)
- kernel_matmul_2.py: 0/5 (0%)
- kernel_matmul_3.py: 1/6 (17%)
- kernel_matmul_4.py: 1/7 (14%)
- kernel_matmul_5.py: 1/6 (17%)

## Headroom Analysis

Kernels that may still have optimization potential:

- **kernel_matmul_1.py** (rank 1): speedup only 1.00x (target: 2.0x); high impact (32.5% of GPU time) with low speedup
- **kernel_matmul_2.py** (rank 2): speedup only 1.00x (target: 2.0x); high impact (16.6% of GPU time) with low speedup
- **kernel_matmul_3.py** (rank 3): speedup only 1.00x (target: 2.0x)
- **kernel_matmul_4.py** (rank 4): speedup only 1.00x (target: 2.0x)
- **kernel_matmul_5.py** (rank 5): speedup only 1.00x (target: 2.0x)
