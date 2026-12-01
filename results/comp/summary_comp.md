# Track A Computation Summary (V0 vs V1, Kernel-Only)

- Generated (UTC): `2026-12-01 19:05:10 UTC`
- GPU: `NVIDIA_GB10`
- Timing config: `warmup=3`, `iters=10`
- Kernel CSV: `results/comp/kernel_v0_v1.csv`

## 1. Kernel Latency, Speedup & Party Balance

| Shape (M×K×N) | P0 V0 (ms) | P0 V1 (ms) | P0 Speedup | P0 V0 GOPS | P0 V1 GOPS | P1 V0 (ms) | P1 V1 (ms) | P1 Speedup | P1 V0 GOPS | P1 V1 GOPS | Party 0/1 (V0) | Party 0/1 (V1) | Verified |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| 1024x1024x1024 | 4.462 | 1.655 | 2.70x | 481.3 | 1297.6 | 3.009 | 1.666 | 1.81x | 713.8 | 1289.1 | 1.48x | 0.99x | PASS_SAMPLE |
| 2048x2048x2048 | 53.640 | 12.015 | 4.46x | 320.3 | 1429.9 | 37.016 | 12.531 | 2.95x | 464.1 | 1371.0 | 1.45x | 0.96x | PASS_SAMPLE |
| 4096x4096x4096 | 527.225 | 102.392 | 5.15x | 260.7 | 1342.3 | 358.792 | 103.062 | 3.48x | 383.1 | 1333.5 | 1.47x | 0.99x | PASS_SAMPLE |
| 32x4096x4096 | 4.434 | 1.249 | 3.55x | 242.2 | 859.9 | 2.956 | 1.216 | 2.43x | 363.2 | 883.0 | 1.50x | 1.03x | PASS_SAMPLE |
| 128x4096x4096 | 17.705 | 3.662 | 4.83x | 242.6 | 1172.9 | 11.538 | 3.637 | 3.17x | 372.3 | 1180.9 | 1.53x | 1.01x | PASS_SAMPLE |
| 512x4096x4096 | 66.623 | 12.944 | 5.15x | 257.9 | 1327.3 | 44.544 | 12.805 | 3.48x | 385.7 | 1341.7 | 1.50x | 1.01x | PASS_SAMPLE |
| 128x4096x11008 | 46.874 | 9.612 | 4.88x | 246.2 | 1200.9 | 31.444 | 9.251 | 3.40x | 367.1 | 1247.7 | 1.49x | 1.04x | PASS_SAMPLE |

## 2. Nsight Compute (`ncu`) Hardware Metrics

- NCU status: Unavailable (ERR_NVGPUCTRPERM: GPU performance counter access denied on gx10-f668).

_No valid `ncu_*.csv` metrics found._
