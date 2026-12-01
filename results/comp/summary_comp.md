# Track A Computation Summary (V0 vs V1, Kernel-Only)

- Generated (UTC): `2026-12-01 20:23:08 UTC`
- GPU: `NVIDIA_GB10`
- Timing config: `warmup=3`, `iters=10`
- Kernel CSV: `results/comp/kernel_v0_v1.csv`
- Ablation CSV: `results/comp/compute_ablation.csv`

## 1. Kernel Latency, Speedup & Party Balance (V0 vs V1)

| Shape (M×K×N) | P0 V0 (ms) | P0 V1 (ms) | P0 Speedup | P0 V0 GOPS | P0 V1 GOPS | P1 V0 (ms) | P1 V1 (ms) | P1 Speedup | P1 V0 GOPS | P1 V1 GOPS | Party 0/1 (V0) | Party 0/1 (V1) | Verified |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| 1024x1024x1024 | 4.458 | 1.531 | 2.91x | 481.7 | 1402.9 | 3.011 | 1.525 | 1.97x | 713.2 | 1408.2 | 1.48x | 1.00x | PASS_SAMPLE |
| 2048x2048x2048 | 54.209 | 11.140 | 4.87x | 316.9 | 1542.2 | 37.389 | 11.624 | 3.22x | 459.5 | 1478.0 | 1.45x | 0.96x | PASS_SAMPLE |
| 4096x4096x4096 | 540.391 | 92.029 | 5.87x | 254.3 | 1493.4 | 360.228 | 94.856 | 3.80x | 381.5 | 1448.9 | 1.50x | 0.97x | PASS_SAMPLE |
| 32x4096x4096 | 4.428 | 1.216 | 3.64x | 242.5 | 883.0 | 2.968 | 1.217 | 2.44x | 361.8 | 882.1 | 1.49x | 1.00x | PASS_SAMPLE |
| 128x4096x4096 | 17.606 | 3.000 | 5.87x | 244.0 | 1431.5 | 11.701 | 3.115 | 3.76x | 367.1 | 1378.8 | 1.50x | 0.96x | PASS_SAMPLE |
| 512x4096x4096 | 65.640 | 11.084 | 5.92x | 261.7 | 1550.0 | 44.484 | 11.431 | 3.89x | 386.2 | 1502.9 | 1.48x | 0.97x | PASS_SAMPLE |
| 128x4096x11008 | 47.213 | 8.143 | 5.80x | 244.5 | 1417.5 | 31.674 | 8.134 | 3.89x | 364.4 | 1419.1 | 1.49x | 1.00x | PASS_SAMPLE |

## 2. 5-Stage Compute Optimization Waterfall

| Shape (M×K×N) | Stage | Variant | P0 (ms) | P0 vs V0 | P0 Step | P0 GOPS | P1 (ms) | P1 vs V0 | P1 Step | P1 GOPS | P0/P1 | Verified |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| 2048x2048x2048 | 1. V0 Naive | `v0_naive` | 53.858 | 1.00x | - | 319.0 | 36.555 | 1.00x | - | 470.0 | 1.47x | PASS_SAMPLE |
| 2048x2048x2048 | 2. +SMEM Tiling | `v1_tiled_unfused` | 18.821 | 2.86x | 2.86x | 912.8 | 12.344 | 2.96x | 2.96x | 1391.8 | 1.52x | PASS_SAMPLE |
| 2048x2048x2048 | 3. +Epilogue Fusion | `v1_fused_nofactor` | 18.609 | 2.89x | 1.01x | 923.2 | 12.613 | 2.90x | 0.98x | 1362.1 | 1.48x | PASS_SAMPLE |
| 2048x2048x2048 | 4. +D(B+E) Factoring | `v1_fused_base` | 12.076 | 4.46x | 1.54x | 1422.7 | 12.363 | 2.96x | 1.02x | 1389.6 | 0.98x | PASS_SAMPLE |
| 2048x2048x2048 | 5. +DoubleBuffer/Vec128 | `v1_opt` | 11.537 | 4.67x | 1.05x | 1489.1 | 11.521 | 3.17x | 1.07x | 1491.1 | 1.00x | PASS_SAMPLE |
| 4096x4096x4096 | 1. V0 Naive | `v0_naive` | 536.831 | 1.00x | - | 256.0 | 362.323 | 1.00x | - | 379.3 | 1.48x | PASS_SAMPLE |
| 4096x4096x4096 | 2. +SMEM Tiling | `v1_tiled_unfused` | 152.467 | 3.52x | 3.52x | 901.4 | 102.301 | 3.54x | 3.54x | 1343.5 | 1.49x | PASS_SAMPLE |
| 4096x4096x4096 | 3. +Epilogue Fusion | `v1_fused_nofactor` | 149.003 | 3.60x | 1.02x | 922.4 | 103.587 | 3.50x | 0.99x | 1326.8 | 1.44x | PASS_SAMPLE |
| 4096x4096x4096 | 4. +D(B+E) Factoring | `v1_fused_base` | 102.992 | 5.21x | 1.45x | 1334.5 | 103.362 | 3.51x | 1.00x | 1329.7 | 1.00x | PASS_SAMPLE |
| 4096x4096x4096 | 5. +DoubleBuffer/Vec128 | `v1_opt` | 93.382 | 5.75x | 1.10x | 1471.8 | 93.155 | 3.89x | 1.11x | 1475.4 | 1.00x | PASS_SAMPLE |
| 32x4096x4096 | 1. V0 Naive | `v0_naive` | 4.460 | 1.00x | - | 240.8 | 3.055 | 1.00x | - | 351.4 | 1.46x | PASS_SAMPLE |
| 32x4096x4096 | 2. +SMEM Tiling | `v1_tiled_unfused` | 2.025 | 2.20x | 2.20x | 530.3 | 1.366 | 2.24x | 2.24x | 786.2 | 1.48x | PASS_SAMPLE |
| 32x4096x4096 | 3. +Epilogue Fusion | `v1_fused_nofactor` | 1.532 | 2.91x | 1.32x | 700.7 | 1.226 | 2.49x | 1.11x | 875.8 | 1.25x | PASS_SAMPLE |
| 32x4096x4096 | 4. +D(B+E) Factoring | `v1_fused_base` | 1.266 | 3.52x | 1.21x | 847.9 | 1.237 | 2.47x | 0.99x | 867.7 | 1.02x | PASS_SAMPLE |
| 32x4096x4096 | 5. +DoubleBuffer/Vec128 | `v1_opt` | 1.226 | 3.64x | 1.03x | 875.8 | 1.220 | 2.51x | 1.01x | 880.3 | 1.01x | PASS_SAMPLE |
| 128x4096x4096 | 1. V0 Naive | `v0_naive` | 17.739 | 1.00x | - | 242.1 | 11.725 | 1.00x | - | 366.3 | 1.51x | PASS_SAMPLE |
| 128x4096x4096 | 2. +SMEM Tiling | `v1_tiled_unfused` | 5.369 | 3.30x | 3.30x | 800.0 | 3.556 | 3.30x | 3.30x | 1207.8 | 1.51x | PASS_SAMPLE |
| 128x4096x4096 | 3. +Epilogue Fusion | `v1_fused_nofactor` | 5.298 | 3.35x | 1.01x | 810.7 | 3.694 | 3.17x | 0.96x | 1162.7 | 1.43x | PASS_SAMPLE |
| 128x4096x4096 | 4. +D(B+E) Factoring | `v1_fused_base` | 3.661 | 4.84x | 1.45x | 1173.0 | 3.704 | 3.17x | 1.00x | 1159.6 | 0.99x | PASS_SAMPLE |
| 128x4096x4096 | 5. +DoubleBuffer/Vec128 | `v1_opt` | 3.037 | 5.84x | 1.21x | 1414.2 | 3.138 | 3.74x | 1.18x | 1368.7 | 0.97x | PASS_SAMPLE |
| 128x4096x11008 | 1. V0 Naive | `v0_naive` | 47.077 | 1.00x | - | 245.2 | 31.324 | 1.00x | - | 368.5 | 1.50x | PASS_SAMPLE |
| 128x4096x11008 | 2. +SMEM Tiling | `v1_tiled_unfused` | 13.906 | 3.39x | 3.39x | 830.0 | 9.208 | 3.40x | 3.40x | 1253.5 | 1.51x | PASS_SAMPLE |
| 128x4096x11008 | 3. +Epilogue Fusion | `v1_fused_nofactor` | 13.750 | 3.42x | 1.01x | 839.5 | 9.531 | 3.29x | 0.97x | 1211.1 | 1.44x | PASS_SAMPLE |
| 128x4096x11008 | 4. +D(B+E) Factoring | `v1_fused_base` | 9.545 | 4.93x | 1.44x | 1209.3 | 9.598 | 3.26x | 0.99x | 1202.6 | 0.99x | PASS_SAMPLE |
| 128x4096x11008 | 5. +DoubleBuffer/Vec128 | `v1_opt` | 8.171 | 5.76x | 1.17x | 1412.6 | 8.101 | 3.87x | 1.18x | 1424.8 | 1.01x | PASS_SAMPLE |

### Waterfall Geomean Across 5 Shapes

| Stage | Variant | P0 vs V0 | P0 Step | P1 vs V0 | P1 Step | P0/P1 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| 1. V0 Naive | `v0_naive` | 1.00x | - | 1.00x | - | 1.49x |
| 2. +SMEM Tiling | `v1_tiled_unfused` | 3.01x | 3.01x | 3.05x | 3.05x | 1.50x |
| 3. +Epilogue Fusion | `v1_fused_nofactor` | 3.22x | 1.07x | 3.05x | 1.00x | 1.41x |
| 4. +D(B+E) Factoring | `v1_fused_base` | 4.55x | 1.41x | 3.05x | 1.00x | 1.00x |
| 5. +DoubleBuffer/Vec128 | `v1_opt` | 5.05x | 1.11x | 3.39x | 1.11x | 1.00x |

## 3. Nsight Compute (`ncu`) Hardware Metrics

- NCU status: Unavailable (ERR_NVGPUCTRPERM: GPU performance counter access denied on gx10-f668).

_No valid `ncu_*.csv` metrics found._
