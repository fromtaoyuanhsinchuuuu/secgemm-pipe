# Track A Computation Summary (V0 vs V1, Kernel-Only)

- Generated (UTC): `2026-12-02 10:48:47 UTC`
- GPU: `NVIDIA_H100_80GB_HBM3`
- Timing config: `warmup=3`, `iters=10`
- Kernel CSV: `results/comp/kernel_v0_v1.csv`
- Ablation CSV: `results/comp/compute_ablation.csv`

## 1. Kernel Latency, Speedup & Party Balance (V0 vs V1)

| Shape (M×K×N) | P0 V0 (ms) | P0 V1 (ms) | P0 Speedup | P0 V0 GOPS | P0 V1 GOPS | P1 V0 (ms) | P1 V1 (ms) | P1 Speedup | P1 V0 GOPS | P1 V1 GOPS | Party 0/1 (V0) | Party 0/1 (V1) | Verified |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| 1024x1024x1024 | 1.764 | 0.661 | 2.67x | 1217.5 | 3247.7 | 1.209 | 0.657 | 1.84x | 1776.3 | 3267.4 | 1.46x | 1.01x | PASS_SAMPLE |
| 2048x2048x2048 | 17.064 | 5.115 | 3.34x | 1006.8 | 3358.6 | 11.396 | 5.088 | 2.24x | 1507.5 | 3376.8 | 1.50x | 1.01x | PASS_SAMPLE |
| 4096x4096x4096 | 136.827 | 40.437 | 3.38x | 1004.5 | 3398.9 | 91.261 | 40.409 | 2.26x | 1506.0 | 3401.2 | 1.50x | 1.00x | PASS_SAMPLE |
| 32x4096x4096 | 2.388 | 0.501 | 4.77x | 449.6 | 2143.7 | 1.592 | 0.492 | 3.24x | 674.3 | 2182.3 | 1.50x | 1.02x | PASS_SAMPLE |
| 128x4096x4096 | 4.538 | 1.355 | 3.35x | 946.5 | 3170.7 | 3.029 | 1.338 | 2.26x | 1418.1 | 3210.3 | 1.50x | 1.01x | PASS_SAMPLE |
| 512x4096x4096 | 17.551 | 5.159 | 3.40x | 978.9 | 3330.0 | 11.697 | 5.120 | 2.28x | 1468.7 | 3355.7 | 1.50x | 1.01x | PASS_SAMPLE |
| 128x4096x11008 | 14.329 | 3.880 | 3.69x | 805.5 | 2974.9 | 9.559 | 3.861 | 2.48x | 1207.5 | 2989.5 | 1.50x | 1.00x | PASS_SAMPLE |

## 2. 5-Stage Compute Optimization Waterfall

| Shape (M×K×N) | Stage | Variant | P0 (ms) | P0 vs V0 | P0 Step | P0 GOPS | P1 (ms) | P1 vs V0 | P1 Step | P1 GOPS | P0/P1 | Verified |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| 2048x2048x2048 | 1. V0 Naive | `v0_naive` | 17.066 | 1.00x | - | 1006.7 | 11.395 | 1.00x | - | 1507.7 | 1.50x | PASS_SAMPLE |
| 2048x2048x2048 | 2. +SMEM Tiling | `v1_tiled_unfused` | 10.050 | 1.70x | 1.70x | 1709.4 | 6.710 | 1.70x | 1.70x | 2560.5 | 1.50x | PASS_SAMPLE |
| 2048x2048x2048 | 3. +Epilogue Fusion | `v1_fused_nofactor` | 8.770 | 1.95x | 1.15x | 1958.9 | 6.765 | 1.68x | 0.99x | 2539.5 | 1.30x | PASS_SAMPLE |
| 2048x2048x2048 | 4. +D(B+E) Factoring | `v1_fused_base` | 6.864 | 2.49x | 1.28x | 2502.8 | 6.766 | 1.68x | 1.00x | 2539.2 | 1.01x | PASS_SAMPLE |
| 2048x2048x2048 | 5. +DoubleBuffer/Vec128 | `v1_opt` | 5.111 | 3.34x | 1.34x | 3361.5 | 5.088 | 2.24x | 1.33x | 3376.5 | 1.00x | PASS_SAMPLE |
| 4096x4096x4096 | 1. V0 Naive | `v0_naive` | 136.845 | 1.00x | - | 1004.3 | 91.260 | 1.00x | - | 1506.0 | 1.50x | PASS_SAMPLE |
| 4096x4096x4096 | 2. +SMEM Tiling | `v1_tiled_unfused` | 78.237 | 1.75x | 1.75x | 1756.7 | 52.190 | 1.75x | 1.75x | 2633.4 | 1.50x | PASS_SAMPLE |
| 4096x4096x4096 | 3. +Epilogue Fusion | `v1_fused_nofactor` | 68.674 | 1.99x | 1.14x | 2001.3 | 52.600 | 1.73x | 0.99x | 2612.9 | 1.31x | PASS_SAMPLE |
| 4096x4096x4096 | 4. +D(B+E) Factoring | `v1_fused_base` | 53.177 | 2.57x | 1.29x | 2584.6 | 52.600 | 1.73x | 1.00x | 2612.9 | 1.01x | PASS_SAMPLE |
| 4096x4096x4096 | 5. +DoubleBuffer/Vec128 | `v1_opt` | 40.436 | 3.38x | 1.32x | 3398.9 | 40.408 | 2.26x | 1.30x | 3401.3 | 1.00x | PASS_SAMPLE |
| 32x4096x4096 | 1. V0 Naive | `v0_naive` | 2.389 | 1.00x | - | 449.5 | 1.593 | 1.00x | - | 674.2 | 1.50x | PASS_SAMPLE |
| 32x4096x4096 | 2. +SMEM Tiling | `v1_tiled_unfused` | 2.275 | 1.05x | 1.05x | 471.9 | 1.518 | 1.05x | 1.05x | 707.2 | 1.50x | PASS_SAMPLE |
| 32x4096x4096 | 3. +Epilogue Fusion | `v1_fused_nofactor` | 1.305 | 1.83x | 1.74x | 822.9 | 1.468 | 1.09x | 1.03x | 731.7 | 0.89x | PASS_SAMPLE |
| 32x4096x4096 | 4. +D(B+E) Factoring | `v1_fused_base` | 1.643 | 1.45x | 0.79x | 653.6 | 1.469 | 1.08x | 1.00x | 730.9 | 1.12x | PASS_SAMPLE |
| 32x4096x4096 | 5. +DoubleBuffer/Vec128 | `v1_opt` | 0.501 | 4.77x | 3.28x | 2143.0 | 0.492 | 3.24x | 2.99x | 2182.3 | 1.02x | PASS_SAMPLE |
| 128x4096x4096 | 1. V0 Naive | `v0_naive` | 4.545 | 1.00x | - | 945.0 | 3.030 | 1.00x | - | 1417.4 | 1.50x | PASS_SAMPLE |
| 128x4096x4096 | 2. +SMEM Tiling | `v1_tiled_unfused` | 3.563 | 1.28x | 1.28x | 1205.5 | 2.378 | 1.27x | 1.27x | 1806.4 | 1.50x | PASS_SAMPLE |
| 128x4096x4096 | 3. +Epilogue Fusion | `v1_fused_nofactor` | 2.758 | 1.65x | 1.29x | 1557.0 | 2.307 | 1.31x | 1.03x | 1861.4 | 1.20x | PASS_SAMPLE |
| 128x4096x4096 | 4. +D(B+E) Factoring | `v1_fused_base` | 2.520 | 1.80x | 1.09x | 1704.4 | 2.307 | 1.31x | 1.00x | 1861.4 | 1.09x | PASS_SAMPLE |
| 128x4096x4096 | 5. +DoubleBuffer/Vec128 | `v1_opt` | 1.355 | 3.35x | 1.86x | 3170.3 | 1.338 | 2.26x | 1.72x | 3209.8 | 1.01x | PASS_SAMPLE |
| 128x4096x11008 | 1. V0 Naive | `v0_naive` | 14.328 | 1.00x | - | 805.6 | 9.559 | 1.00x | - | 1207.5 | 1.50x | PASS_SAMPLE |
| 128x4096x11008 | 2. +SMEM Tiling | `v1_tiled_unfused` | 8.029 | 1.78x | 1.78x | 1437.6 | 5.351 | 1.79x | 1.79x | 2157.1 | 1.50x | PASS_SAMPLE |
| 128x4096x11008 | 3. +Epilogue Fusion | `v1_fused_nofactor` | 6.878 | 2.08x | 1.17x | 1678.2 | 5.422 | 1.76x | 0.99x | 2128.9 | 1.27x | PASS_SAMPLE |
| 128x4096x11008 | 4. +D(B+E) Factoring | `v1_fused_base` | 5.549 | 2.58x | 1.24x | 2080.0 | 5.424 | 1.76x | 1.00x | 2128.1 | 1.02x | PASS_SAMPLE |
| 128x4096x11008 | 5. +DoubleBuffer/Vec128 | `v1_opt` | 3.880 | 3.69x | 1.43x | 2975.0 | 3.861 | 2.48x | 1.40x | 2989.5 | 1.00x | PASS_SAMPLE |

### Waterfall Geomean Across 5 Shapes

| Stage | Variant | P0 vs V0 | P0 Step | P1 vs V0 | P1 Step | P0/P1 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| 1. V0 Naive | `v0_naive` | 1.00x | - | 1.00x | - | 1.50x |
| 2. +SMEM Tiling | `v1_tiled_unfused` | 1.48x | 1.48x | 1.48x | 1.48x | 1.50x |
| 3. +Epilogue Fusion | `v1_fused_nofactor` | 1.89x | 1.28x | 1.49x | 1.01x | 1.18x |
| 4. +D(B+E) Factoring | `v1_fused_base` | 2.12x | 1.12x | 1.49x | 1.00x | 1.05x |
| 5. +DoubleBuffer/Vec128 | `v1_opt` | 3.67x | 1.73x | 2.47x | 1.66x | 1.01x |

## 3. Nsight Compute (`ncu`) Hardware Metrics

- NCU status: Collected 7 ncu profile(s).

| File | Shape | Party | Ver | Launches | DRAM Read | DRAM Write | Total DRAM | L2 Hit Rate | SM Occupancy |
| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `ncu_v0_skinny_128x4096x4096.csv` | 128x4096x4096 | p0 | v0 | 4 | 797.54 MiB | 13.44 MiB | 810.97 MiB | 55.42% | 91.24% |
| `ncu_v1_skinny_128x4096x4096.csv` | 128x4096x4096 | p0 | v1 | 1 | 347.97 MiB | 2.57 MiB | 350.55 MiB | 61.86% | 11.97% |
| `ncu_v0_2048.csv` | 2048x2048x2048 | p0 | v0 | 4 | 1.73 GiB | 126.67 MiB | 1.85 GiB | 66.85% | 93.10% |
| `ncu_v1_tiled_unfused_2048.csv` | 2048x2048x2048 | p0 | v1_tiled_unfused | 4 | 959.75 MiB | 117.70 MiB | 1.05 GiB | 58.89% | 45.09% |
| `ncu_v1_2048.csv` | 2048x2048x2048 | p0 | v1 | 1 | 469.51 MiB | 31.24 MiB | 500.74 MiB | 80.80% | 23.57% |
| `ncu_v0_2048_p1.csv` | 2048x2048x2048 | p1 | v0 | 3 | 1.16 GiB | 90.74 MiB | 1.25 GiB | 63.47% | 91.26% |
| `ncu_v1_2048_p1.csv` | 2048x2048x2048 | p1 | v1 | 1 | 469.58 MiB | 31.24 MiB | 500.82 MiB | 80.59% | 23.57% |

### V0 vs V1 DRAM Traffic Comparison

| Shape | Party | V0 DRAM Total | V1 DRAM Total | DRAM Traffic Reduction (V0/V1) |
| :--- | :--- | ---: | ---: | ---: |
| 128x4096x4096 | p0 | 810.97 MiB | 350.55 MiB | 2.31x |
| 2048x2048x2048 | p0 | 1.85 GiB | 500.74 MiB | 3.79x |
| 2048x2048x2048 | p1 | 1.25 GiB | 500.82 MiB | 2.56x |

### V0 Naive vs Unfused Tiled vs Fused V1 DRAM Traffic Contrast

| Shape | Party | V0 Naive DRAM | V1 Tiled-Unfused DRAM | V1 Fused DRAM | Tiling Reduction (V0/Tiled) | Fusion Reduction (Tiled/Fused) | Total Reduction (V0/Fused) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2048x2048x2048 | p0 | 1.85 GiB | 1.05 GiB | 500.74 MiB | 1.76x | 2.15x | 3.79x |
