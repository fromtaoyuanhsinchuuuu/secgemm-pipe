# SecGEMM-Pipe

SecGEMM-Pipe benchmarks kernel fusion and communication–compute pipelining for two-party secure matrix multiplication on two CUDA GPUs. It measures the online phase of Beaver-triple multiplication over $\mathbb{Z}_{2^{64}}$, using additive shares and `uint64_t` wraparound arithmetic. The benchmark verifies the reconstructed product against a bit-exact CPU reference.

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

The `--kernel-only` mode measures one party's local computation. On a single-GPU machine, the benchmark runs both parties on that GPU and reports `single_gpu_sim=1`.

## Quick start

Build with a CUDA toolkit and a C++17 compiler. On an H100, use `make ARCH=sm_90` to target the GPU explicitly.

```bash
make
make test

# Run the sequential baseline with GPU peer-to-peer transfers
./build/beaver_bench --ver v0 --M 2048 --K 2048 --N 2048 --comm p2p

# Measure the fused kernel for party 0
./build/beaver_bench --ver v1 --kernel-only --party 0 --M 2048 --K 2048 --N 2048

# Run the fused pipeline on a simulated 25 Gbps link with 20 us latency
./build/beaver_bench --ver v3 --M 2048 --K 2048 --N 2048 --chunks 8 \
  --comm delay --bw-gbps 25 --latency-us 20
```

`make test` runs the bit-exact self-test suite. The benchmark reports timing, throughput, and verification status as CSV. By default, it checks the full output for smaller shapes and a deterministic sample for larger ones. Run `./build/beaver_bench --help` for all options.

## Repository layout

| Path | Contents |
| --- | --- |
| [`src/kernels_comp.cu`](src/kernels_comp.cu) | Baseline and fused CUDA kernels |
| [`src/pipeline_comm.cu`](src/pipeline_comm.cu) | GPU transfers and online scheduling |
| [`src/bench_main.cu`](src/bench_main.cu) and [`src/cpu_ref.cpp`](src/cpu_ref.cpp) | Benchmark CLI and CPU reference |
| [`scripts/`](scripts/) | Benchmark sweeps, profiling, and figure generation |
| [`results/`](results/) | Benchmark data and figures, including the [2× H100 evaluation](results/summary_2xh100_main.md) |
| [`paper/main.pdf`](paper/main.pdf) | Project report |
