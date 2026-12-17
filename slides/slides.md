---
marp: true
theme: default
paginate: true
size: 16:9
style: |
  section {
    font-size: 24px;
    padding: 40px 56px;
  }
  h1 {
    font-size: 1.7em;
    color: #1a365d;
  }
  h2 {
    font-size: 1.35em;
    color: #1a365d;
    border-bottom: 2px solid #cbd5e0;
    padding-bottom: 6px;
  }
  table {
    font-size: 0.78em;
  }
  code {
    background: #edf2f7;
    padding: 2px 5px;
    border-radius: 4px;
  }
---

<!-- _paginate: false -->

# AI-usage-disclose

I use several AI  agent help me to complete this final project (eg: gemini, chatgpt..)
the whole experiment is done by AI, and the improve  method is also proposed by AI.
At the time I am wrting this, I havent fully understand the implementation AI did.

I think the only thing I can explain it well is the mathematical part in beaver triple.
for the cuda/GPU part. I only read  the little part of code about it actually write.

also the speaker note is also completely generate by AI.

Tsao Chun Hao

---

<!-- _paginate: false -->

# SecGEMM-Pipe
### Fused $\mathbb{Z}_{2^{64}}$ Kernels and Adaptive Chunk Pipelining for 2-GPU Beaver MatMul

**Tsao Chun Hao** (National Taiwan University)
**Ayibike Kuannixibaike** (Shanghai Jiao Tong University)

NTU Parallel Programming MiniConf 2026

<!--
Speaker Notes (~25s):
Hello everyone. Today we present SecGEMM-Pipe, a CUDA execution engine for accelerating two-party online Beaver-triple matrix multiplication over the 64-bit integer ring Z_{2^64} on dual GPUs.
-->

---

## 1. Motivation & Problem Statement

Privacy-preserving ML (2PC over $\mathbb{Z}_{2^{64}}$) relies on **Beaver triples** $(A, B, C)$ with $C = AB \pmod{2^{64}}$:
1. **Mask:** $D_p = X_p - A_p$, $E_p = Y_p - B_p$
2. **Open:** Exchange $(D_p, E_p)$ to reconstruct $D = X - A$, $E = Y - B$
3. **Compute:** $Z_p = C_p + D B_p + A_p E + \mathbb{I}[p{=}0]\cdot D E \pmod{2^{64}}$

**Two Coupled Bottlenecks in Sequential Baselines (V0):**
- **HBM Traffic & Party Imbalance:** Separate GEMMs materialize up to **3 intermediate $M{\times}N$ matrices** in HBM and give Party 0 **$1.5\times$ more multiplications** than Party 1.
- **Coarse Barrier Serialization:** Full-matrix opening of $D$ and $E$ serializes communication and compute; naive row-chunking on skinny shapes ($M \ll N$) exposes full-$E$ barrier up to **$128\times$ larger** than $D$.

<!--
Speaker Notes (~45s):
In two-party computation over Z_{2^64}, linear layers use Beaver triples. After masking and opening D and E, each party computes its output share Z_p.
In a naive sequential baseline V0, we see two coupled bottlenecks. First, launching separate GEMM kernels materializes up to three intermediate M-by-N matrices in HBM, and Party 0 does 1.5x more multiplications because of the extra DE term. Second, opening full D and E creates a global barrier that leaves GPUs idle during communication and links idle during compute—and for skinny transformer shapes where M is much smaller than N, naive row-chunking still exposes the entire matrix E on the critical path.
-->

---

## 2. System Overview: $2 \times 2$ Modular Design

We isolate compute optimization and communication scheduling across four variants:

| Variant | Local Computation | Communication Schedule |
| :--- | :--- | :--- |
| **V0** | Unfused GEMMs + epilogue | Sequential full-matrix exchange |
| **V1** | **Fused & factored $\mathbb{Z}_{2^{64}}$ kernel** | Sequential full-matrix exchange |
| **V2** | Unfused GEMMs + epilogue | **Adaptive dual-stream chunk pipeline** |
| **V3** | **Fused & factored $\mathbb{Z}_{2^{64}}$ kernel** | **Adaptive dual-stream chunk pipeline** |

- **Exact Ring Arithmetic:** Hardware `uint64_t` wraparound (`IMAD` emulation, no Tensor Core approximation), verified bit-exact against a CPU $\mathbb{Z}_{2^{64}}$ reference (`PASS_FULL` on all 15 self-tests).

<!--
Speaker Notes (~35s):
To study both bottlenecks cleanly, we build a modular 2-by-2 design: V0 is the sequential unfused baseline, V1 adds our fused and factored kernel, V2 adds adaptive dual-stream chunk pipelining, and V3 combines both. All variants use exact uint64_t wraparound arithmetic and pass bit-exact verification against a CPU reference.
-->

---

## 3. Method — V1: Fused & Factored $\mathbb{Z}_{2^{64}}$ Kernel

**1. Epilogue Fusion in Registers**
- Accumulate partial products directly in per-thread 64-bit register tiles `acc[TM][TN]` and add $C_p$ in the epilogue—eliminating all intermediate HBM writes/reads.

**2. Ring-Distributive Algebraic Factoring**
$$D B_0 + A_0 E + D E \equiv D(B_0 + E) + A_0 E \pmod{2^{64}}$$
- Party 0 computes $B_{\text{eff}} = B_0 + E \pmod{2^{64}}$ on the fly when loading tiles into shared memory (`PARTY_ID == 0` template specialization).
- Cuts Party 0's 64-bit multiplications by **$33\%$**, balancing Party 0 and Party 1.

**3. Microarchitectural Tuning**
- Double-buffered SMEM (+2 `uint64_t` padding for `LDS.128`), `ulonglong2` 16-byte global vector loads, and shape-aware tile dispatch ($16{\times}32$, $32{\times}32$, $64{\times}32$, $32{\times}64$, $64{\times}64$) to keep SMs saturated.

<!--
Speaker Notes (~50s):
V1 attacks the compute and memory bottleneck in three ways. First, we fuse all matrix products and the C_p addition into a single CUDA kernel using register tiles, completely eliminating intermediate HBM traffic. Second, over Z_{2^64}, Party 0's expression factors into D(B_0 + E) + A_0 E. By adding B_0 and E on the fly in shared memory, Party 0 runs the exact same two-GEMM inner loop as Party 1, cutting its multiplications by 33%. Third, we use double-buffered shared memory, 16-byte vectorized loads, and chunk-aware tile dispatch to hide IMAD latency.
-->

---

## 4. Method — V2: Dependency-Aware Chunk Pipelining

**Asymmetric Operand Dependencies:**
- **Row chunk** $Z_{p,i} = C_{p,i} + D_i B_p + A_{p,i} E + \mathbb{I}[p{=}0] D_i E$: needs slice $D_i$, **full $E$**.
- **Column chunk** $Z_{p,j} = C_{p,j} + D B_{p,j} + A_p E_j + \mathbb{I}[p{=}0] D E_j$: needs **full $D$**, slice $E_j$.

**Adaptive Axis Selection ($8K \min(M, N)$ initial barrier):**
- **$M \ge N$ (Square):** Exchange full $E$ first, pipeline $P$ row chunks of $D$.
- **$M < N$ (Skinny Inference):** Exchange full $D$ first, pipeline $P$ column chunks of $E$ (shrinks initial barrier by $8\times$–$128\times$ for $M \in \{32, 128, 512\}, N{=}4096$).

**Event-Driven Dual-Stream Execution + Cost Model:**
- `compute_stream` + high-priority `comm_stream` (+ `h2d_stream` in host-staged PCIe mode) synchronized via CUDA events—no host sync inside the chunk loop.
- **SM-wave-aware cost model** predicts optimal chunk count $P^*$ balancing overlap vs. launch overhead and SM wave quantization ($T_{\text{wave}}$).

<!--
Speaker Notes (~55s):
V2 exploits the asymmetric dependencies of Beaver MatMul. A row chunk of Z only needs a row slice of D, but requires the entire matrix E. Symmetrically, a column chunk needs full D and a column slice of E.
So V2 chooses the axis adaptively: row-chunking when M >= N, and column-chunking when M < N, which shrinks the exposed initial transfer from 8KN down to 8MK bytes.
On the GPU, compute_stream, a high-priority comm_stream, and an h2d_stream in host mode coordinate via CUDA events with no host synchronization inside the loop. We also build an SM-wave-aware analytical cost model to select the optimal chunk count P*.
-->

---

## 5. Experimental Setup

- **Platform:** Single-node dual **NVIDIA H100 80GB HBM3** (`NV18` NVLink, CUDA 12.4, `sm_90`)
- **7 Benchmark Shapes:**
  - Square: $1024^3$, $2048^3$, $4096^3$
  - Skinny transformer inference: $32{\times}4096^2$, $128{\times}4096^2$, $512{\times}4096^2$, $128{\times}4096{\times}11008$
- **Interconnect Regimes:**
  - Native `NV18` NVLink P2P
  - Host-staged pinned PCIe (`host`)
  - GPU-timer-emulated LAN (`100 Gbps / 20 us`, `25 Gbps / 20 us`, `10 Gbps / 50 us`)
- **Methodology:** Median of 10 timed iterations after 3 warmups; `ncu` & `nsys` profiling; `compute-sanitizer` clean.

<!--
Speaker Notes (~35s):
We evaluate SecGEMM-Pipe on a dual NVIDIA H100 80GB node with NV18 NVLink. We test seven shapes—three square and four skinny transformer inference shapes—across native P2P, host-staged pinned PCIe, and GPU-timer-emulated LAN links from 10 to 100 Gbps.
-->

---

## 6. Results — Single-GPU Compute Waterfall (V0 $\to$ V1)

![w:780 center](assets/fig3b_compute_waterfall_summary.png)

- **Geomean Party 0 Speedup:** $1.00\times$ (V0) $\to 1.48\times$ (+SMEM) $\to 1.89\times$ (+Fusion) $\to 2.12\times$ (+Factoring) $\to \mathbf{3.67\times}$ (+DoubleBuf/Vec128 + Grid Saturation).
- **Peak:** **$4.77\times$** on $32{\times}4096^2$ ($2.39 \to 0.50$ ms); **$3398.9$ GOPS** on $4096^3$.
- **Cross-Party Balance:** Party 0 / Party 1 latency ratio drops from **$1.46\times$–$1.50\times$** down to **$1.00\times$–$1.02\times$**.

<!--
Speaker Notes (~40s):
Here is our five-stage compute optimization waterfall on H100. Across five representative shapes, geometric-mean Party 0 speedup climbs from 1x to 3.67x, reaching 4.77x on 32x4096x4096 and 3399 GOPS on 4096 cubed. Just as importantly, algebraic factoring collapses the Party 0 to Party 1 latency imbalance from 1.50x down to 1.00–1.02x.
-->

---

## 7. Results — HBM Traffic & Cache Efficiency (`ncu`)

![w:760 center](assets/fig3c_ncu_dram_traffic.png)

- **$2048^3$ Party 0 (`ncu`):**
  - Total DRAM traffic reduced **$3.79\times$** ($1.85\text{ GiB} \to 500.74\text{ MiB}$)
  - DRAM writes reduced **$4\times$** ($126.67 \to 31.24\text{ MiB}$)
  - L2 cache hit rate increases from **$66.85\%$** to **$80.80\%$**
- **$128{\times}4096^2$ Party 0:** DRAM traffic reduced **$2.31\times$** ($810.97 \to 350.55\text{ MiB}$); L2 hit rate $55.42\% \to 61.86\%$.

<!--
Speaker Notes (~35s):
Nsight Compute confirms where the speedup comes from. On 2048 cubed, V1 cuts total DRAM traffic by 3.79x—from 1.85 GiB down to 500.74 MiB—with a 4x reduction in DRAM writes and an L2 hit rate jump from 66.85% to 80.80%.
-->

---

## 8. Results — End-to-End $2 \times 2$ Ablation (Dual H100)

| Interconnect | V1 / V0 | V2 / V0 | V3 / V0 | V3 / V1 | V3 / V2 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Native P2P (`NV18`) | **2.85$\times$** | 0.62$\times$ | 1.49$\times$ | 0.52$\times$ | 2.41$\times$ |
| Host-Staged PCIe | 1.64$\times$ | 1.06$\times$ | **2.07$\times$** | **1.26$\times$** | **1.95$\times$** |
| LAN 100 Gbps / 20 $\mu$s | 1.58$\times$ | 1.05$\times$ | **1.72$\times$** | **1.08$\times$** | **1.63$\times$** |
| LAN 25 Gbps / 20 $\mu$s | 1.24$\times$ | 1.15$\times$ | **1.36$\times$** | **1.10$\times$** | **1.18$\times$** |
| LAN 10 Gbps / 50 $\mu$s | 1.11$\times$ | 1.12$\times$ | **1.16$\times$** | **1.04$\times$** | **1.04$\times$** |

*(7-shape geometric mean; fixed $P=8$ for V2/V3)*

**Highlights:**
- **Host-Staged PCIe:** V3 achieves **$2.07\times$** geomean over V0 (up to **$3.15\times$** on $512{\times}4096^2$, **$2.99\times$** on $4096^3$).
- **Emulated 25 Gbps LAN:** V2 cuts $2048^3$ latency by **$22.7\%$** ($38.96 \to 30.21$ ms); V3 cuts $4096^3$ from $224.03 \to 92.24$ ms ($89.14$ ms at $P^*{=}32$).
- **Adaptive Column-Chunking:** Outperforms forced row-chunking by up to **$1.72\times$** on $128{\times}4096^2$ host PCIe.

<!--
Speaker Notes (~45s):
Looking at the end-to-end 2-by-2 ablation across all 7 shapes at fixed P=8:
On host-staged PCIe and emulated LAN, V3 consistently outperforms every other variant—reaching 2.07x geometric mean speedup over V0 on PCIe, and up to 3.15x on 512x4096x4096. In isolation, V2 cuts 2048 cubed latency by 22.7% on 25 Gbps LAN, and adaptive column-chunking beats forced row-chunking by up to 1.72x on skinny shapes.
-->

---

## 9. Results — When Does Chunking Help? (P2P vs. Host PCIe)

| ![w:520](assets/fig1_ablation_p2p.png) | ![w:520](assets/fig1_ablation_host.png) |
| :---: | :---: |
| **Native NV18 P2P** | **Host-Staged PCIe** |

- **Large matrices on NVLink ($4096^3$):** V3 reaches **$3.28\times$** ($137.80 \to 42.03$ ms).
- **Small/skinny shapes on NVLink ($32{\times}4096^2$):** Fixed $P{=}8$ hurts ($1.16 \to 7.19$ ms) because transfers are tiny ($0.42$ ms) while 32 CTAs/chunk underutilize 132 H100 SMs.
- **Wave-Aware Cost Model:** Correctly selects **$P^* = 1$** for tiny NVLink shapes ($2.00$ ms) and **$P^* = 8$–$32$** when communication dominates.

<!--
Speaker Notes (~45s):
Comparing native NVLink P2P on the left with host-staged PCIe on the right reveals a key insight. On 4096 cubed over NVLink, V3 achieves 3.28x speedup. However, on tiny skinny shapes like 32x4096x4096 over fast NVLink, fixed P=8 actually slows down execution because P2P transfer takes under half a millisecond while splitting into 8 chunks leaves only 32 CTAs per chunk across 132 H100 SMs. Our SM-wave-aware cost model captures this trade-off and selects P*=1 when link latency dominates, and P*=8 to 32 when communication overlap pays off.
-->

---

## 10. Conclusion & Key Takeaways

- **V1 (Fused & Factored Kernel):** Eliminates intermediate HBM traffic ($3.79\times$ DRAM reduction), cuts Party 0 multiplications by $33\%$, and reaches up to **$4.77\times$** compute speedup with balanced Party 0/1 latency.
- **V2 (Adaptive Chunk Pipelining):** Exploits Beaver operand asymmetry ($8K\min(M,N)$ initial barrier) with event-driven dual/tri-stream overlap and an SM-wave-aware cost model.
- **V3 (Combined System):** Up to **$3.28\times$** end-to-end speedup on NVLink ($4096^3$) and **$2.07\times$** geomean on host-staged PCIe.
- **Takeaway:** Pipelining helps only when hidden communication outweighs chunk launch and SM grid-underutilization overheads.

**Code & Reproducibility:** `make && make test` (bit-exact `PASS_FULL`, dual-H100 artifacts included).

<!--
Speaker Notes (~35s):
To summarize: SecGEMM-Pipe combines a fused, factored Z_{2^64} CUDA kernel with dependency-aware chunk pipelining for two-party Beaver MatMul. V1 cuts DRAM traffic by 3.79x and balances both parties; V2 overlaps communication using adaptive row or column chunking; and V3 achieves up to 3.28x end-to-end speedup. Overall, our study shows that operand dependencies, interconnect speed, and SM grid utilization jointly determine when finer chunking pays off. Thank you!
-->
