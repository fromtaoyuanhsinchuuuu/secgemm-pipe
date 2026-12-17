# SecGEMM-Pipe

[Presentation slides (PDF)](https://drive.google.com/file/d/12ys8Hq8Imuie04_ZlkjwZ75m01f4-OAY/view)

SecGEMM-Pipe benchmarks kernel fusion and communication–compute pipelining for two-party secure matrix multiplication on two CUDA GPUs. It measures the online phase of Beaver-triple multiplication over $\mathbb{Z}_{2^{64}}$, using additive shares and `uint64_t` wraparound arithmetic. The benchmark verifies the reconstructed product against a bit-exact CPU reference.

## Hardware and software

| Run | Hardware | Software |
| --- | --- | --- |
| [Reported measurements](results/summary_2xh100_main.md) | One node, 2 × NVIDIA H100 80GB HBM3, NVLink (`NV18`), peer access enabled | CUDA Toolkit 12.4 (`nvcc` 12.4.99), `-O3 -std=c++17 -arch=sm_90` |
| Single-GPU correctness check | 1 × NVIDIA GB10 (`sm_121`) | Ubuntu 24.04.5 LTS (aarch64), driver 580.178.04, CUDA Toolkit 13.0 (`nvcc` 13.0.88), G++ 13.3.0, GNU Make 4.3, Bash 5.2.21 |

The [original H100 log](results/topo.txt) records the GPU topology and CUDA compiler version. It omits the driver, OS and host compiler versions.

To build and run, use Linux, Bash, GNU Make, a C++17 host compiler compatible with your CUDA Toolkit, `nvcc` on `PATH`, and a compatible NVIDIA driver. The benchmark generates its inputs locally and uses the CUDA runtime and C++ standard library. Python, NumPy, Matplotlib and NVIDIA Nsight are optional analysis and profiling tools.

## Quick start

Run these commands on a machine with at least one visible CUDA GPU.

```bash
git clone https://github.com/fromtaoyuanhsinchuuuu/secgemm-pipe.git
cd secgemm-pipe
./scripts/build.sh
make test
./scripts/run.sh
```

The [build script](scripts/build.sh) rebuilds `build/beaver_bench` for the visible GPU by default. For the H100 configuration, use `ARCH=sm_90 ./scripts/build.sh`. If CUDA is installed in a nonstandard location, set `CUDA_ROOT` to the toolkit directory containing `include/cuda_runtime.h`.

`make test` should end with `ALL SELF-TESTS PASSED`. The [run script](scripts/run.sh) prints one CSV header and four rows. Check `verified` for `PASS_SAMPLE` or `PASS_FULL`. With one GPU, the program simulates both parties on it and reports `single_gpu_sim=1`. For the reported NVLink setup, check that `single_gpu_sim=0` and `p2p_enabled=1`.

## Reproduce the baseline and pipeline

The default comparison uses $M=K=N=2048$, seed 42, peer-to-peer transfers, 3 warmups and 10 timed iterations per variant. The sequential versions use one chunk and the pipelines use eight. Run any variant separately with the same defaults.

```bash
./scripts/run.sh v0    # Sequential baseline
./scripts/run.sh v1    # Fusion only
./scripts/run.sh v2    # Pipeline only
./scripts/run.sh v3    # Fusion and pipeline
```

Compare `median_ms` across rows with the same shape and transport. For example, the [dual-H100 CSV](results/ablation.csv) gives 17.3802 ms for v0 and 5.70945 ms for v3 at the default settings, a 3.04× speedup. Compare v0 with v2 or v1 with v3 to isolate pipelining. Single-GPU timings include simulated communication and cannot reproduce the two-GPU speedups.

```bash
# Check every output element on a small, non-tile-aligned shape
M=131 K=97 N=137 CHUNKS=7 VERIFY=full ./scripts/run.sh

# Compare all four variants with host staging or a simulated 25 Gbps link
COMM=host ./scripts/run.sh > build/host.csv
COMM=delay BW_GBPS=25 LATENCY_US=20 ./scripts/run.sh > build/delay.csv

# Recreate the full kernel, ablation and chunk sweeps in a separate directory
OUT_DIR=build/sweep ./scripts/run_sweep.sh
```

The full sweep writes `topo.txt`, `kernel_only.csv`, `ablation.csv` and `chunk_sensitivity.csv`. Keep `OUT_DIR` separate from the checked-in [results](results/) to preserve the original data. Use `./scripts/run.sh --help` for environment overrides and `./build/beaver_bench --help` for the underlying CLI.

## Implementation

The inputs are $X$ of shape $M \times K$ and $Y$ of shape $K \times N$. Each party holds shares of the inputs and of a precomputed Beaver triple $(A, B, C)$ with $C = AB$. The parties exchange masked shares to reconstruct $D = X - A$ and $E = Y - B$, then compute output shares $Z_p = C_p + D B_p + A_p E + \mathbf{1}_{p=0} D E$.

- **Kernel fusion** uses shared-memory tiling and register accumulation to compute the output share in a single CUDA kernel, avoiding intermediate GEMM outputs in global memory. Party 0 computes $D(B_0 + E) + A_0 E$ to combine two products that share $D$.
- **Fine-grained pipelining** uses separate CUDA streams for communication and computation. By default, when $M \ge N$, it exchanges all of $E$ first and pipelines row chunks of $D$. When $M < N$, it exchanges all of $D$ first and pipelines column chunks of $E$. Each chunk can start computing as soon as its required data is available.

## Benchmark variants

| `--ver` | Local computation | Communication schedule |
| --- | --- | --- |
| `v0` | Separate GEMMs and epilogue | Sequential full-matrix exchange |
| `v1` | Fused CUDA kernel | Sequential full-matrix exchange |
| `v2` | Separate GEMMs and epilogue | Chunked pipeline |
| `v3` | Fused CUDA kernel | Chunked pipeline |

Each variant supports the same three communication modes.

| `--comm` | Transport |
| --- | --- |
| `p2p` | Direct GPU peer-to-peer transfers |
| `host` | Transfers staged through pinned host memory |
| `delay` | Local peer transfers with GPU-side waits that emulate link bandwidth and per-transfer latency |

The `--kernel-only` mode measures one party's local computation. For example, to measure the fused kernel for party 0, run

```bash
./build/beaver_bench --ver v1 --kernel-only --party 0 --M 2048 --K 2048 --N 2048
```

The binary defaults to `--verify auto`, which checks the full output for smaller shapes and a deterministic sample for larger ones. The run and sweep scripts default to `VERIFY=sample` to match the recorded measurements.

## Repository layout

| Path | Contents |
| --- | --- |
| [`src/kernels_comp.cu`](src/kernels_comp.cu) | Baseline and fused CUDA kernels |
| [`src/pipeline_comm.cu`](src/pipeline_comm.cu) | GPU transfers and online scheduling |
| [`src/bench_main.cu`](src/bench_main.cu) and [`src/cpu_ref.cpp`](src/cpu_ref.cpp) | Benchmark CLI and CPU reference |
| [`scripts/`](scripts/) | Benchmark sweeps, profiling, and figure generation |
| [`results/`](results/) | Benchmark data and figures, including the [2× H100 evaluation](results/summary_2xh100_main.md) |
| [`paper/main.pdf`](paper/main.pdf) | Project report |
