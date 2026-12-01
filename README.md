# Fine-Grained Pipelining and Kernel Fusion for GPU-Accelerated Secure Matrix Multiplication

> **PPoPP 2026 Course Final Project** — Online-Phase Scheduling and Memory-Traffic Optimization for 2-Party Beaver-Triple Matrix Multiplication over $\mathbb{Z}_{2^{64}}$ on Multi-GPU (Nano5 2× H100).

---

## 0. TL;DR — 雙人分工總覽（你 vs. Bic1210）

> **核心原則：完全平行開發、互不等待、最後 Merge 自動合體成 V3。**

| 項目 | 你（Track A：`computation` 分支） | Bic1210（Track B：`communication` 分支） |
| :--- | :--- | :--- |
| **負責版本** | **V1（Kernel Fusion，無 Pipeline）** | **V2（Fine-Grained Pipeline，無 Fusion）** |
| **核心任務** | 寫好單一個 CUDA Kernel (`launch_beaver_chunk_fused`)，把 $C + DB + AE + DE$ 在 Shared Memory / Register 算完，消除中間矩陣讀寫 HBM（再用 $D(B+E)+AE$ 減少 Party 0 乘法數） | 用雙 CUDA Stream + CUDA Events 把通訊與計算排成流水線（先換較小的 $E$ 或 $D$，再切 $P$ 個 chunk 邊傳邊算），並支援 `p2p` / `host` / `delay` 三種模式 |
| **不需要管的事** | ❌ 不用管多卡 P2P、不用管 Stream/Event 排程、不用管切 chunk | ❌ 不用改寫 GEMM kernel 內部、不用管 Shared Memory tiling |
| **唯一編輯的程式檔** | `src/kernels_comp.cu` | `src/pipeline_comm.cu` |
| **Profiling / 實驗工具** | `beaver_bench --kernel-only`、`compute-sanitizer`、**`ncu`**（DRAM 讀寫量、L2 Hit Rate、Occupancy） | `nvidia-smi topo -m`、**`nsys`**（Timeline 重疊率）、`beaver_bench --chunks 1..32` + 成本模型 $P^*$ |
| **產出論文圖表與章節** | **Table 1**、**Fig. 3**、Section 3.1 & 4.4 (`ncu`) | **Fig. 2**、**Fig. 4**、Section 3.2, 4.3 & 4.4 (`nsys`) |
| **合體成 V3** | Sync 2 時把 `computation` 與 `communication` merge 回 `main` → Pipeline 內自動改呼叫 fused kernel，**零衝突直接變成 V3**，共同收 **Fig. 1 (2×2 Ablation)** |

---

## 1. Project Overview & Paper Structure

We accelerate the **online phase** of 2-party additive secret-sharing Beaver MatMul over $\mathbb{Z}_{2^{64}}$ (`uint64_t`, Row-Major, natural mod $2^{64}$ wraparound):

- **Inputs (additive shares on GPU 0 and GPU 1):** $X = X_0 + X_1 \in \mathbb{Z}_{2^{64}}^{M \times K}$, $Y = Y_0 + Y_1 \in \mathbb{Z}_{2^{64}}^{K \times N}$
- **Offline Beaver triple:** $A = A_0 + A_1$, $B = B_0 + B_1$, $C = C_0 + C_1$ where $C = AB \pmod{2^{64}}$
- **Online phase:**
  1. Mask locally: $D_p = X_p - A_p$, $E_p = Y_p - B_p$
  2. Open (inter-GPU exchange): $D = D_0 + D_1$, $E = E_0 + E_1$
  3. Local Beaver MatMul:
     $$Z_p = C_p + D B_p + A_p E + \mathbb{I}[p == 0]\cdot D E \pmod{2^{64}}$$
  4. **Correctness invariant:** $Z_0 + Z_1 \equiv X Y \pmod{2^{64}}$ **bit-exactly**.

### 2×2 Ablation Matrix (`--ver v0|v1|v2|v3`)

| Version | Compute Kernel (`src/kernels_comp.cu`) | Communication / Schedule (`src/pipeline_comm.cu`) | Purpose |
| :--- | :--- | :--- | :--- |
| **V0** | Unfused naive GEMM (3 GEMMs + epilogue add) | Sequential full-matrix comm | Baseline |
| **V1** | Shared-Memory Tiled + Epilogue Fused GEMM | Sequential full-matrix comm | Isolates computation & HBM traffic gain |
| **V2** | Unfused naive GEMM | Dependency-aware dual-stream chunk pipeline | Isolates comm-compute overlap gain |
| **V3** | Shared-Memory Tiled + Epilogue Fused GEMM | Dependency-aware dual-stream chunk pipeline | Full combined system (automatic on merge!) |

### Three Key Technical Points to Preserve in Code & Paper

1. **Literature Positioning:** MPC-Pipe (ASPLOS '25) pipelines *inter-linear* layers and *non-linear* layers in PyTorch/CrypTen; CryptGPU (IEEE S&P '21) and Piranha (USENIX Security '22) accelerate individual operators on GPU without jointly optimizing **intra-MatMul fine-grained chunk pipelining + $\mathbb{Z}_{2^{64}}$ GEMM epilogue fusion**.
2. **Protocol Dependency in Chunking:** Computing row chunk $Z_i = C_i + D_i B + A_i E + \mathbb{I}[p{=}0] D_i E$ requires chunk $D_i$ **and the full matrix $E$**. Therefore:
   - When $M \ge N$ (`axis=row`): exchange **full $E$ first** (overlapping with local masking of $D$), then pipeline $P$ row-chunks of $D_i$.
   - When $M < N$ (`axis=col`, e.g., skinny inference $M \in \{32, 128, 512\}$): exchange **full $D$ first** (smaller!), then pipeline $P$ column-chunks of $E_j$.
3. **Interconnect Regime Coverage:** Native NVLink P2P on 2× H100 has hundreds of GB/s, where large square matrices can be heavily compute-bound (making V0 vs. V2 overlap look tiny). Always evaluate **both**:
   - Native 2-GPU P2P (`--comm p2p`)
   - Host-staged (`--comm host`) and simulated LAN bandwidth/latency (`--comm delay --bw-gbps 10|25|100 --latency-us 20|50`), across both **Square** and **Skinny** shapes.

---

## 2. Repository Structure & Locked Contract (Zero-Conflict Collaboration)

```text
.
├── Makefile                    # [LOCKED] Build system (make / make ARCH=sm_90 / make test)
├── include/
│   └── beaver_api.h            # [LOCKED CONTRACT] Shared structs, PartyContext, V0-V3 signatures
├── src/
│   ├── cpu_ref.cpp             # [LOCKED] Deterministic Z_{2^64} shares, exact triple, bit-exact verifier
│   ├── bench_main.cu           # [LOCKED] Unified CLI driver, --self-test, --kernel-only, CSV output
│   ├── kernels_comp.cu         # [TRACK A OWNER: You (`computation` branch)]
│   └── pipeline_comm.cu        # [TRACK B OWNER: Bic1210 (`communication` branch)]
├── scripts/
│   ├── run_sweep.sh            # [SHARED] Slurm sbatch + local full sweep (V0-V3, P=1..32, comm modes)
│   └── plot_figures.py         # [SHARED] Generates publication PDF figures from CSVs
└── results/
    ├── comp/                   # [TRACK A] Single-GPU kernel CSVs & ncu summaries
    └── comm/                   # [TRACK B] Dual-GPU topo, nsys summaries, chunk-sweep CSVs
```

### Strict Rules for Parallel, Non-Blocking Work

1. **Do NOT edit locked files** (`include/beaver_api.h`, `src/cpu_ref.cpp`, `src/bench_main.cu`, `Makefile`) on feature branches without agreeing on `main` first.
2. **Each teammate works on their own branch & their own source file:**
   - **You (Track A):** branch `computation` → edit **only** `src/kernels_comp.cu`, plus your own scripts under `scripts/profile_ncu.sh` and outputs under `results/comp/`.
   - **Bic1210 (Track B):** branch `communication` → edit **only** `src/pipeline_comm.cu`, plus your own scripts under `scripts/profile_nsys.sh` and outputs under `results/comm/`.
3. **Why neither teammate needs to wait:** `main` already compiles and passes `--self-test` for `v0`, `v1`, `v2`, `v3` (with `launch_beaver_chunk_fused` delegating to `unfused` as a placeholder, and `run_pipelined_online` running a basic baseline scaffold).
   - Track A develops and profiles `V0` vs `V1` independently using `--kernel-only` and sequential `online` mode.
   - Track B develops and profiles `V0` vs `V2` independently (and `V3` will automatically combine both optimizations the instant `computation` and `communication` merge into `main` with **zero merge conflicts**!).
4. **1-GPU Local Dev Fallback:** If you develop on a 1-GPU machine before running on Nano5 2× H100, `beaver_bench` automatically enables `single_gpu_sim=1` (simulating both parties on GPU 0 with separate streams/buffers) so you can verify bit-exactness without burning Nano5 SU. Official paper numbers MUST have `single_gpu_sim=0` on Nano5 2× H100.

---

## 3. Quick Start

```bash
# 1. Build (auto-detects local GPU; on Nano5 H100 use `make ARCH=sm_90`)
make

# 2. Run 15-case bit-exact self-test (square, odd prime dims, skinny, tall, p2p/host/delay, kernel-only)
make test

# 3. Single benchmark run (prints standardized CSV)
./build/beaver_bench --ver v0 --M 2048 --K 2048 --N 2048 --comm p2p --warmup 3 --iters 10

# 4. Single-GPU kernel-only run (ideal for ncu / Track A V0 vs V1)
./build/beaver_bench --ver v1 --kernel-only --party 0 --M 2048 --K 2048 --N 2048 --warmup 3 --iters 10

# 5. Simulated LAN bandwidth/latency run (ideal for Track B overlap study)
./build/beaver_bench --ver v2 --M 2048 --K 2048 --N 2048 --chunks 8 --comm delay --bw-gbps 25 --latency-us 20
```

---

## 4. Track A — Computation Optimization (Owner: You | Branch: `computation`)

> **Goal:** Make `launch_beaver_chunk_fused()` in `src/kernels_comp.cu` dramatically faster and far more HBM-efficient than `launch_beaver_chunk_unfused()`, verify bit-exactness + zero memory errors, and produce **Table 1** (Single-GPU V0 vs. V1 speedup & correctness) + **Fig. 3** (`ncu` DRAM bytes read/write, L2 hit rate, SM occupancy) + **Paper Section 3.1 & 4.4 (ncu)**.

### Branch Setup
```bash
git checkout main && git pull
git checkout -b computation
```

### Files You Own
- **Edit:** `src/kernels_comp.cu` (implement `launch_beaver_chunk_fused`, and optionally optimize `launch_mask_sub` / `launch_reconstruct_add` with vectorized `uint64_t` / `ulonglong2` loads).
- **Create:** `scripts/profile_ncu.sh` (your automated V0 vs V1 benchmark + `ncu` profiling script).
- **Save results to:** `results/comp/` (CSVs and parsed `ncu` metrics table).
- **Do NOT edit:** `include/beaver_api.h`, `src/pipeline_comm.cu`, `src/cpu_ref.cpp`, `src/bench_main.cu`.

### Detailed Technical Specification

1. **Contract of `launch_beaver_chunk_fused(const BeaverChunkArgs& args, cudaStream_t stream)`:**
   - Computes for every $r \in [\text{row\_start}, \text{row\_end})$ and $c \in [\text{col\_start}, \text{col\_end})$:
     $$Z[r, c] = C[r, c] + \sum_{k=0}^{K-1} \Big(D[r,k]\cdot B[k,c] + A[r,k]\cdot E[k,c] + \mathbb{I}[\text{party\_id}==0]\cdot D[r,k]\cdot E[k,c]\Big) \pmod{2^{64}}$$
   - **MUST NOT read or write `args.tmp1`, `args.tmp2`, `args.tmp3`** (zero intermediate HBM round-trips!).
   - **MUST support arbitrary rectangular chunks** where `row_start/end`, `col_start/end`, `M`, `K`, `N` are **not** multiples of the tile size (e.g., `131x97x137`, skinny `32x4096x4096`, tall `512x256x32`, or chunked slices from Track B's pipeline!).
   - **MUST preserve `launch_beaver_chunk_unfused()` untouched** as the V0/V2 baseline so ablation numbers remain consistent.

2. **Key Optimization Techniques to Implement & Tune for H100 (`sm_90`):**
   - **Algebraic Factoring (Big Win!):** Over $\mathbb{Z}_{2^{64}}$, for Party 0:
     $$D\cdot B_0 + A_0\cdot E + D\cdot E \equiv D\cdot(B_0 + E) + A_0\cdot E \pmod{2^{64}}$$
     When loading tiles of `B` and `E` into shared memory (or in registers), Party 0 computes `b_eff = b + e` on the fly and executes only **2** 64-bit multiplies per $k$-step instead of **3**! Bonus: this also balances Party 0 and Party 1 compute time so GPU 0 is no longer a straggler behind GPU 1!
   - **Shared-Memory Tiling + 2D Register Blocking (Thread Tiling):**
     - Each thread block computes a `BM × BN` output tile (e.g., `64×64` or `128×64` with `BK = 16` or `32`), where each thread accumulates a `TM × TN` register sub-tile (e.g., `4×4` or `8×4` `uint64_t` accumulators).
     - Note `sizeof(uint64_t) == 8` bytes (twice FP32!), so calculate shared memory footprint carefully: 4 tiles (`Ds, As, Bs, Es`) of `64×16×8B = 8 KB` each = `32 KB` per block (or fuse `B+E` into `Bs` during load for Party 0 so you still store 4 tiles cleanly, with `+1` padding on inner dimension to avoid 64-bit shared-memory bank conflicts!).
     - Template the kernel on `template<int PARTY_ID>` so there is zero runtime branch inside the inner $k$-loop.
   - **Epilogue Fusion:** After the $k$-loop finishes, each thread loads its `C[r, c]` once, adds `acc`, and writes `Z[r, c]` once to HBM.
   - **Skinny-Shape Efficiency:** Test both Square (`1024³`, `2048³`, `4096³`) and Skinny (`M ∈ {32, 128, 512}, K=4096, N=4096`, `128×4096×11008`). If `BM=64` wastes half the threads when `M=32`, consider dispatching a skinny-friendly tile config (e.g., `BM=32, BN=64`) when `row_end - row_start <= 32`!
   - *(Optional Bonus for Paper Rigor)*: Measure and record an extra offline ablation in `results/comp/` comparing **Unfused Tiled** vs **Fused Tiled** so Section 3.1 / 4.4 can explicitly quantify how much speedup comes from shared-memory tiling vs. epilogue fusion + `D(B+E)` factoring!

3. **Verification & Profiling Commands (Track A):**
   ```bash
   # Correctness (all 15 cases including odd primes, skinny, tall, kernel-only p=0 & p=1)
   make ARCH=sm_90 && ./build/beaver_bench --self-test

   # Memory safety check (must report 0 errors!)
   compute-sanitizer --tool memcheck ./build/beaver_bench --ver v1 --kernel-only --party 0 --M 131 --K 97 --N 137 --warmup 0 --iters 1 --verify full
   compute-sanitizer --tool memcheck ./build/beaver_bench --ver v1 --kernel-only --party 1 --M 131 --K 97 --N 137 --warmup 0 --iters 1 --verify full

   # Single-GPU V0 vs V1 benchmark sweep -> results/comp/kernel_v0_v1.csv
   for shape in "1024 1024 1024" "2048 2048 2048" "4096 4096 4096" "32 4096 4096" "128 4096 4096" "512 4096 4096" "128 4096 11008"; do
     read -r M K N <<< "$shape"
     for ver in v0 v1; do
       for p in 0 1; do
         ./build/beaver_bench --ver $ver --kernel-only --party $p --M $M --K $K --N $N --warmup 3 --iters 10 --verify sample --no-header --csv results/comp/kernel_v0_v1.csv
       done
     done
   done

   # Nsight Compute (ncu) HBM traffic, L2 hit rate, SM occupancy (V0 vs V1)
   ncu --metrics dram__bytes_read.sum,dram__bytes_write.sum,lts__t_sector_hit_rate.pct,sm__warps_active.avg.pct_of_peak_sustained_active \
       --csv --log-file results/comp/ncu_v0_2048.csv \
       ./build/beaver_bench --ver v0 --kernel-only --party 0 --M 2048 --K 2048 --N 2048 --warmup 1 --iters 1 --verify none

   ncu --metrics dram__bytes_read.sum,dram__bytes_write.sum,lts__t_sector_hit_rate.pct,sm__warps_active.avg.pct_of_peak_sustained_active \
       --csv --log-file results/comp/ncu_v1_2048.csv \
       ./build/beaver_bench --ver v1 --kernel-only --party 0 --M 2048 --K 2048 --N 2048 --warmup 1 --iters 1 --verify none
   ```

4. **Definition of Done (Track A):**
   - [ ] `launch_beaver_chunk_fused` implemented in `src/kernels_comp.cu` (zero touches to `tmp1..tmp3`).
   - [ ] `./build/beaver_bench --self-test` passes 100% bit-exact (`PASS_FULL` / `PASS_SAMPLE`).
   - [ ] `compute-sanitizer --tool memcheck` reports **0 errors** for both `party=0` and `party=1` on non-aligned sizes.
   - [ ] `results/comp/kernel_v0_v1.csv` collected on H100 (or initial dev GPU, then finalized on Nano5 H100).
   - [ ] `results/comp/ncu_v0_*.csv` and `results/comp/ncu_v1_*.csv` collected showing clear HBM DRAM traffic reduction & occupancy/L2 stats.
   - [ ] Push `computation` branch and open PR / merge into `main` at Sync 2.

### Ready-to-Use AI Assistant Prompt (Track A — Copy/Paste to Your AI Agent)

```text
You are helping me implement Track A (Computation Optimization) on branch `computation` of this repository.
First read `README.md`, `include/beaver_api.h`, and `src/kernels_comp.cu`.

Rules:
- ONLY modify `src/kernels_comp.cu`, create `scripts/profile_ncu.sh`, and write results to `results/comp/`.
- Do NOT modify `include/beaver_api.h`, `src/pipeline_comm.cu`, `src/cpu_ref.cpp`, `src/bench_main.cu`, or `Makefile`.
- Keep `launch_beaver_chunk_unfused` intact as the V0 baseline.

Task:
1. Implement a high-performance Shared-Memory Tiled + 2D Register-Blocked + Epilogue-Fused Z_{2^64} Beaver MatMul kernel in `launch_beaver_chunk_fused(const BeaverChunkArgs& args, cudaStream_t stream)`.
2. Use the algebraic factoring D*(B + E) + A*E for party_id == 0 (template-specialized on PARTY_ID) so both parties perform 2 uint64 multiplies per K step and zero intermediate matrices are written to HBM (do not touch args.tmp1/tmp2/tmp3).
3. Handle arbitrary non-tile-aligned M, K, N, row_start/row_end, col_start/col_end, including skinny shapes (M=32, 128, 512) with bank-conflict-free padded shared memory.
4. Build with `make`, verify 100% bit-exactness with `./build/beaver_bench --self-test`, and verify zero memory errors with `compute-sanitizer --tool memcheck` on odd prime shapes for both party 0 and party 1.
5. Benchmark V0 vs V1 with `--kernel-only` across square and skinny shapes, and write `scripts/profile_ncu.sh` to collect `ncu` DRAM read/write bytes, L2 hit rate, and SM occupancy into `results/comp/`.
```

---

## 5. Track B — Communication & Fine-Grained Pipeline (Owner: Bic1210 | Branch: `communication`)

> **Goal:** Implement the dependency-aware dual-stream chunk pipeline in `src/pipeline_comm.cu` (V2/V3) supporting adaptive row/column chunking, native P2P + host-staged + async LAN delay modes, validate the analytical chunk model $P^*$, and produce **Fig. 2** (`nsys` timeline: Sequential vs. Pipelined overlap) + **Fig. 4** (Chunk Size Sensitivity + model curve) + **Paper Section 3.2, 4.3 & 4.4 (nsys)**.

### Branch Setup
```bash
git checkout main && git pull
git checkout -b communication
```

### Files Bic1210 Owns
- **Edit:** `src/pipeline_comm.cu` (optimize `run_pipelined_online`, event/stream management, adaptive row vs. column chunking, async host/delay communication modes).
- **Create:** `scripts/profile_nsys.sh` (topology capture `nvidia-smi topo -m`, `nsys profile` captures for V0 vs V2, chunk sensitivity sweep script) and optionally `scripts/fit_chunk_model.py` (analytical cost model $P^*$ fitter & plot overlay).
- **Save results to:** `results/comm/` (topology, chunk sweep CSVs, `nsys` timeline overlap stats).
- **Do NOT edit:** `include/beaver_api.h`, `src/kernels_comp.cu`, `src/cpu_ref.cpp`, `src/bench_main.cu`.

### Detailed Technical Specification

1. **Dependency-Aware Dual-Stream Pipeline (`run_pipelined_online` in `src/pipeline_comm.cu`):**
   - **Step 0 — Axis Selection (`cfg.axis`):**
     - `Auto`: choose `Row` if `M >= N` (because $E$ has $KN \le MK$ elements, so exchanging $E$ upfront is smaller), else choose `Col` (when $M < N$, e.g., skinny `M=32, 128, 512`, exchanging $D$ upfront is much smaller!).
     - Record the resolved axis in `timings->resolved_axis`.
   - **Step 1 — Overlap Initial Full-Matrix Exchange with Local Masking (ZERO unnecessary host sync!):**
     - **Row-chunking case (`M >= N`):**
       1. On each GPU's `compute_stream`: launch `launch_mask_sub` for $E_p = Y_p - B_p$ first, record `ev_E_masked[p]`.
       2. Immediately enqueue `launch_mask_sub` for $D_p = X_p - A_p$ on `compute_stream` (chunk-by-chunk or full, recording `ev_D_masked[p][i]`!).
       3. Meanwhile on `comm_stream`: wait on `ev_E_masked[p]`, exchange **full $E$** between GPU 0 and GPU 1 (`cudaMemcpyPeerAsync` / host / delay), record `ev_E_recv[p]`. Thus **full-$E$ transfer overlaps with masking $D_p$**!
       4. Reconstruct $E = E_0 + E_1$ on `compute_stream` after waiting for `ev_E_recv[peer]`.
     - **Column-chunking case (`M < N`, skinny shapes):**
       1. Mask $D_p = X_p - A_p$ first, exchange **full $D$** on `comm_stream` while masking $E_p = Y_p - B_p$ on `compute_stream`, reconstruct $D$.
       2. Partition columns $[0, N)$ into $P$ chunks $[c_j, c_{j+1})$!
       3. Transfer column slice $E_{p, \cdot, j}$ via `cudaMemcpy2DPeerAsync` (pitch `N * sizeof(uint64_t)`, width `(c1 - c0) * sizeof(uint64_t)`, height `K`) — or pack/unpack if P2P 2D copy overhead is high; benchmark both!
       4. Reconstruct column slice using the already-provided `launch_reconstruct_add_2d(...)` from `beaver_api.h`, then call `launch_beaver_chunk_unfused` / `launch_beaver_chunk_fused` with `make_chunk_args(pc, 0, M, c0, c1)`!
   - **Step 2 — Event-Synchronized Async Chunk Loop (NO `cudaStreamSynchronize` / `cudaDeviceSynchronize` inside the loop!):**
     - Pre-allocate reusable `cudaEvent_t` pools (e.g., cached per `SystemContext` or static/struct pool) so **zero** `cudaEventCreate` / `cudaEventDestroy` calls happen during timed iterations!
     - For chunk $i = 0 \dots P-1$:
       - `comm_stream` transfers chunk $i$ (waits only for chunk $i$'s mask event), records `ev_comm_done[p][i]`.
       - `compute_stream` waits for `ev_comm_done[peer][i]` (and `ev_E_open[p]` for chunk 0), reconstructs chunk $i$, and launches `launch_beaver_chunk_unfused` (V2) or `launch_beaver_chunk_fused` (V3) on chunk $i$.
       - Notice: while GPU $p$'s `compute_stream` executes chunk $i$, `comm_stream` is ALREADY transferring chunk $i+1, i+2, \dots$ asynchronously!
     - Only synchronize both GPUs **once** at the very end of the iteration!
   - **Step 3 — Async Overlap for ALL Three Comm Modes:**
     - `CommMode::P2P`: native bidirectional `cudaMemcpyPeerAsync` (or `cudaMemcpy2DPeerAsync` for col-chunks).
     - `CommMode::Delay`: keep P2P transfer + async `comm_delay_kernel` (on `comm_stream`, already scaffolded in `pipeline_comm.cu` via `%globaltimer`!) so simulated 10–100 Gbps LAN + latency genuinely overlaps with `compute_stream` and renders cleanly in `nsys`!
     - `CommMode::Host`: remove the blocking `cudaStreamSynchronize` currently in `exchange_contiguous` for `CommMode::Host`! Use CUDA events (GPU 0 D2H on `comm_stream` → `ev_d2h[0][i]` → GPU 1 `comm_stream` `cudaStreamWaitEvent(ev_d2h[0][i])` → H2D!) so even Host-staged pinned transfers pipeline asynchronously across chunks without stalling the host thread!
     - **Important race check:** Never overwrite `d_D_local` while peer is still reading it (keep `d_D_local`, `d_D_peer`, `d_D_open` separate as designed in `PartyContext`).

2. **Analytical Chunk Cost Model (Section 3.2 & 4.3):**
   Model total online latency as a function of chunk count $P$ given $(M, K, N, B_{\text{comm}}, T_{\text{lat}}, T_{\text{launch}}, T_{\text{comp}})$:
   - Initial un-overlapped smaller-matrix exchange: $T_{\text{init}} = T_{\text{lat}} + \frac{8 \cdot K \cdot \min(M, N)}{B_{\text{comm}}}$
   - Per-chunk comm time: $t_{\text{comm}}(P) = T_{\text{lat}} + \frac{8 \cdot K \cdot \max(M, N)}{P \cdot B_{\text{comm}}}$
   - Per-chunk compute time: $t_{\text{comp}}(P) = \frac{T_{\text{comp}}}{P} + T_{\text{launch}}$ (plus tail wave-quantization overhead for very large $P$)
   - Steady-state pipeline makespan:
     $$T(P) \approx T_{\text{init}} + \min\big(t_{\text{comm}}(P), t_{\text{comp}}(P)\big) + P \cdot \max\big(t_{\text{comm}}(P), t_{\text{comp}}(P)\big)$$
   - Fit $(B_{\text{comm}}, T_{\text{lat}}, T_{\text{launch}}, T_{\text{comp}})$ from $P=1$ / V0 measurements, predict $P^* = \arg\min_P T(P)$, and validate against empirical $P \in \{1, 2, 4, 8, 16, 32\}$ in Fig. 4!

3. **Verification & Profiling Commands (Track B):**
   ```bash
   # 1. Capture Nano5 2x H100 topology (for Section 4.1)
   nvidia-smi topo -m | tee results/comm/topo.txt

   # 2. Bit-exact self-test (tests row, col, odd dims, p2p, host, delay)
   make ARCH=sm_90 && ./build/beaver_bench --self-test

   # 3. Verify column-chunking explicitly on skinny shapes
   ./build/beaver_bench --ver v2 --M 32 --K 256 --N 512 --chunks 4 --axis col --verify full
   ./build/beaver_bench --ver v2 --M 128 --K 1024 --N 2048 --chunks 8 --axis auto --comm delay --bw-gbps 25 --latency-us 20 --verify sample

   # 4. Nsight Systems (nsys) Timeline Comparison: Sequential V0 vs Pipelined V2 (Fig. 2)
   nsys profile -o results/comm/nsys_v0_seq --trace=cuda,nvtx --force-overwrite=true \
       ./build/beaver_bench --ver v0 --M 2048 --K 2048 --N 2048 --comm delay --bw-gbps 25 --latency-us 20 --warmup 2 --iters 3 --verify none

   nsys profile -o results/comm/nsys_v2_pipe --trace=cuda,nvtx --force-overwrite=true \
       ./build/beaver_bench --ver v2 --M 2048 --K 2048 --N 2048 --chunks 8 --comm delay --bw-gbps 25 --latency-us 20 --warmup 2 --iters 3 --verify none

   # Also capture native P2P timeline on Nano5 2x H100:
   nsys profile -o results/comm/nsys_v2_p2p --trace=cuda,nvtx --force-overwrite=true \
       ./build/beaver_bench --ver v2 --M 128 --K 4096 --N 4096 --chunks 8 --comm p2p --warmup 2 --iters 3 --verify none

   # 5. Chunk sensitivity sweep (P in 1..32 across P2P / Host / 25G & 100G Delay) -> results/comm/chunk_sweep_v2.csv
   for comm_spec in "p2p 0 0" "host 0 0" "delay 100 20" "delay 25 20"; do
     read -r COMM BW LAT <<< "$comm_spec"
     for shape in "2048 2048 2048" "4096 4096 4096" "128 4096 4096" "512 4096 4096"; do
       read -r M K N <<< "$shape"
       for P in 1 2 4 8 16 32; do
         ./build/beaver_bench --ver v2 --M $M --K $K --N $N --chunks $P \
             --comm $COMM --bw-gbps $BW --latency-us $LAT --axis auto \
             --warmup 3 --iters 10 --verify sample --no-header --csv results/comm/chunk_sweep_v2.csv
       done
     done
   done
   ```

4. **Definition of Done (Track B):**
   - [ ] Dependency-aware dual-stream pipeline implemented in `src/pipeline_comm.cu` with zero host sync inside chunk loop and pre-allocated event pools.
   - [ ] Adaptive `axis=auto` supports both Row-chunking ($M \ge N$) and Column-chunking ($M < N$) bit-exactly.
   - [ ] All three comm modes (`p2p`, `host`, `delay`) execute asynchronously and overlap with `compute_stream`.
   - [ ] `./build/beaver_bench --self-test` + `compute-sanitizer --tool memcheck` pass with 0 errors.
   - [ ] `results/comm/topo.txt`, `nsys` overlap metrics/screenshots (V0 vs V2), and `results/comm/chunk_sweep_v2.csv` + analytical model $P^*$ comparison collected.
   - [ ] Push `communication` branch and open PR / merge into `main` at Sync 2.

### Ready-to-Use AI Assistant Prompt (Track B — Copy/Paste to Bic1210's AI Agent)

```text
You are helping Bic1210 implement Track B (Communication & Fine-Grained Pipeline) on branch `communication` of this repository.
First read `README.md`, `include/beaver_api.h`, and `src/pipeline_comm.cu`.

Rules:
- ONLY modify `src/pipeline_comm.cu`, create `scripts/profile_nsys.sh` (and optional `scripts/fit_chunk_model.py`), and write results to `results/comm/`.
- Do NOT modify `include/beaver_api.h`, `src/kernels_comp.cu`, `src/cpu_ref.cpp`, `src/bench_main.cu`, or `Makefile`.
- Keep `run_sequential_online` intact as the V0/V1 sequential baseline.

Task:
1. Upgrade `run_pipelined_online` in `src/pipeline_comm.cu` into a true zero-host-sync, dependency-aware dual-stream chunk pipeline using pre-allocated CUDA Event pools (`cudaEventRecord` / `cudaStreamWaitEvent`).
2. Implement adaptive axis selection (`cfg.axis`):
   - Row-chunking (`M >= N` or `Row`): mask E_p -> exchange full E on `comm_stream` overlapping with masking D_p on `compute_stream` -> reconstruct E -> pipeline P row-chunks of D_i.
   - Column-chunking (`M < N` or `Col`): mask D_p -> exchange full D on `comm_stream` overlapping with masking E_p on `compute_stream` -> reconstruct D -> pipeline P column-chunks of E_j using `cudaMemcpy2DPeerAsync` (or async 2D copy in single-GPU sim) + `launch_reconstruct_add_2d` + `make_chunk_args(pc, 0, M, c0, c1)`.
3. Make ALL three comm modes (`p2p`, `host`, `delay`) truly asynchronous across chunks (remove any per-chunk `cudaStreamSynchronize` in `CommMode::Host` by chaining cross-stream CUDA events; keep `comm_delay_kernel` on `comm_stream` for `CommMode::Delay`). Add optional NVTX ranges (`nvtxRangePushA/Pop` guarded by `#ifdef USE_NVTX` or clean stream naming) so `nsys` timelines clearly distinguish Mask / Comm / Compute chunks.
4. Build with `make`, verify 100% bit-exactness with `./build/beaver_bench --self-test` plus explicit `--axis col` skinny tests and `compute-sanitizer --tool memcheck`.
5. Write `scripts/profile_nsys.sh` to capture `nvidia-smi topo -m`, `nsys` timelines (V0 vs V2), and chunk sensitivity sweeps (`P=1,2,4,8,16,32`) into `results/comm/`, and implement the analytical chunk cost model P* validation.
```

---

## 6. Sync Schedule & V3 Integration (12/01 → 12/04 23:59)

| Milestone | Target Time | Actions |
| :--- | :--- | :--- |
| **Sync 1** | **12/01 23:59** | `main` branch locked & pushed with working V0 + bit-exact CPU reference + CLI driver + scripts. Both teammates branch off `main` (`computation` / `communication`) and check Nano5 `nvidia-smi topo -m` & remaining SU. |
| **Sync 2** | **12/02 21:00** | Track A finishes V1 fused kernel + `ncu` profiling; Track B finishes V2 dual-stream pipeline + `nsys` profiling. Merge both branches into `main` → **V3 works automatically** → verify `--self-test` on V3! |
| **Sync 3** | **12/03 18:00** | Submit **one** `sbatch scripts/run_sweep.sh` on Nano5 2× H100 to collect all official V0–V3 CSVs (`results/ablation.csv`, `results/chunk_sensitivity.csv`, `results/kernel_only.csv`). Run `python3 scripts/plot_figures.py` to generate all PDF figures and begin Overleaf writing. |
| **Sync 4** | **12/04 21:00** (DDL 23:59) | Double-blind check per PPoPP 2026 template: English only, ≤10 pages main body, remove all author names/affiliations/GitHub URLs, enable line numbers, cross-check every table/figure against CSVs, upload to OpenReview. |

### Merging V3 at Sync 2
```bash
git checkout main && git pull
git merge computation      # updates src/kernels_comp.cu only
git merge communication    # updates src/pipeline_comm.cu only -> ZERO conflicts!
make ARCH=sm_90 clean && make ARCH=sm_90
./build/beaver_bench --self-test
```

---

## 7. Standardized CSV Schema

Every run of `beaver_bench` emits one row with these columns:

```text
mode,version,M,K,N,chunks,comm_mode,bw_gbps,latency_us,axis,single_gpu_sim,p2p_enabled,gpu_name,warmup,iters,median_ms,mean_ms,min_ms,max_ms,mask_ms,comm_ms,comp_ms,effective_gops,verified
```

- `mode`: `online` (2-party full online phase) or `kernel_p0` / `kernel_p1` (`--kernel-only` local GEMM)
- `single_gpu_sim`: `0` = real 2-GPU run (required for official paper data); `1` = 1-GPU dev fallback
- `mask_ms, comm_ms, comp_ms`: phase breakdown for sequential V0/V1; `-1` for overlapped V2/V3 (no inter-chunk sync barriers inserted during timed runs)
- `effective_gops`: plaintext-equivalent throughput $2 M K N / (\text{median\_ms} \times 10^6)$
- `verified`: `PASS_FULL`, `PASS_SAMPLE`, `SKIP`, or `FAIL`
