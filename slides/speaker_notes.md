# SecGEMM-Pipe — Video Presentation Script (English)

- **Target length:** ~6.5–7 minutes (Requirement: 5–10 minutes)
- **Tip:** Open this file side-by-side while presenting `slides.pdf` (Pages 1–12).

---

### Page 1 — AI-usage-disclose (~15s)
> *(Show Page 1 briefly before moving to the title slide, or state briefly:)*
> Before we begin, here is our AI usage disclosure statement for this project.

---

### Page 2 — Title: SecGEMM-Pipe (~25s)
> Hello everyone. Today we present **SecGEMM-Pipe**, a CUDA execution engine for accelerating two-party online Beaver-triple matrix multiplication over the 64-bit integer ring $\mathbb{Z}_{2^{64}}$ on dual GPUs.

---

### Page 3 — 1. Motivation & Problem Statement (~45s)
> In two-party computation over $\mathbb{Z}_{2^{64}}$, linear layers use Beaver triples. After masking and opening $D$ and $E$, each party computes its output share $Z_p$.
>
> In a naive sequential baseline, V0, we see two coupled bottlenecks. First, launching separate GEMM kernels materializes up to three intermediate $M \times N$ matrices in HBM, and Party 0 does $1.5\times$ more multiplications because of the extra $DE$ term. Second, opening full $D$ and $E$ creates a global barrier that leaves GPUs idle during communication and links idle during compute—and for skinny transformer shapes where $M$ is much smaller than $N$, naive row-chunking still exposes the entire matrix $E$ on the critical path.

---

### Page 4 — 2. System Overview: $2 \times 2$ Modular Design (~35s)
> To study both bottlenecks cleanly, we build a modular $2 \times 2$ design: V0 is the sequential unfused baseline, V1 adds our fused and factored kernel, V2 adds adaptive dual-stream chunk pipelining, and V3 combines both. All variants use exact `uint64_t` wraparound arithmetic and pass bit-exact verification against a CPU reference.

---

### Page 5 — 3. Method — V1: Fused & Factored $\mathbb{Z}_{2^{64}}$ Kernel (~50s)
> V1 attacks the compute and memory bottleneck in three ways. First, we fuse all matrix products and the $C_p$ addition into a single CUDA kernel using register tiles, completely eliminating intermediate HBM traffic. Second, over $\mathbb{Z}_{2^{64}}$, Party 0's expression factors into $D(B_0 + E) + A_0 E$. By adding $B_0$ and $E$ on the fly in shared memory, Party 0 runs the exact same two-GEMM inner loop as Party 1, cutting its multiplications by $33\%$. Third, we use double-buffered shared memory, 16-byte vectorized loads, and chunk-aware tile dispatch to hide IMAD latency.

---

### Page 6 — 4. Method — V2: Dependency-Aware Chunk Pipelining (~55s)
> V2 exploits the asymmetric dependencies of Beaver MatMul. A row chunk of $Z$ only needs a row slice of $D$, but requires the entire matrix $E$. Symmetrically, a column chunk needs full $D$ and a column slice of $E$.
>
> So V2 chooses the axis adaptively: row-chunking when $M \ge N$, and column-chunking when $M < N$, which shrinks the exposed initial transfer from $8KN$ down to $8MK$ bytes.
>
> On the GPU, `compute_stream`, a high-priority `comm_stream`, and an `h2d_stream` in host mode coordinate via CUDA events with no host synchronization inside the loop. We also build an SM-wave-aware analytical cost model to select the optimal chunk count $P^*$.

---

### Page 7 — 5. Experimental Setup (~35s)
> We evaluate SecGEMM-Pipe on a dual NVIDIA H100 80GB node with NV18 NVLink. We test seven shapes—three square and four skinny transformer inference shapes—across native P2P, host-staged pinned PCIe, and GPU-timer-emulated LAN links from 10 to 100 Gbps.

---

### Page 8 — 6. Results — Single-GPU Compute Waterfall (V0 → V1) (~40s)
> Here is our five-stage compute optimization waterfall on H100. Across five representative shapes, geometric-mean Party 0 speedup climbs from $1\times$ to $3.67\times$, reaching $4.77\times$ on $32 \times 4096 \times 4096$ and $3399$ GOPS on $4096$ cubed. Just as importantly, algebraic factoring collapses the Party 0 to Party 1 latency imbalance from $1.50\times$ down to $1.00$–$1.02\times$.

---

### Page 9 — 7. Results — HBM Traffic & Cache Efficiency (`ncu`) (~35s)
> Nsight Compute confirms where the speedup comes from. On $2048$ cubed, V1 cuts total DRAM traffic by $3.79\times$—from $1.85$ GiB down to $500.74$ MiB—with a $4\times$ reduction in DRAM writes and an L2 hit rate jump from $66.85\%$ to $80.80\%$.

---

### Page 10 — 8. Results — End-to-End $2 \times 2$ Ablation (Dual H100) (~45s)
> Looking at the end-to-end $2 \times 2$ ablation across all 7 shapes at fixed $P = 8$:
> On host-staged PCIe and emulated LAN, V3 consistently outperforms every other variant—reaching $2.07\times$ geometric mean speedup over V0 on PCIe, and up to $3.15\times$ on $512 \times 4096 \times 4096$. In isolation, V2 cuts $2048$ cubed latency by $22.7\%$ on 25 Gbps LAN, and adaptive column-chunking beats forced row-chunking by up to $1.72\times$ on skinny shapes.

---

### Page 11 — 9. Results — When Does Chunking Help? (P2P vs. Host PCIe) (~45s)
> Comparing native NVLink P2P on the left with host-staged PCIe on the right reveals a key insight. On $4096$ cubed over NVLink, V3 achieves $3.28\times$ speedup. However, on tiny skinny shapes like $32 \times 4096 \times 4096$ over fast NVLink, fixed $P = 8$ actually slows down execution because P2P transfer takes under half a millisecond while splitting into 8 chunks leaves only 32 CTAs per chunk across 132 H100 SMs. Our SM-wave-aware cost model captures this trade-off and selects $P^* = 1$ when link latency dominates, and $P^* = 8$ to $32$ when communication overlap pays off.

---

### Page 12 — 10. Conclusion & Key Takeaways (~35s)
> To summarize: SecGEMM-Pipe combines a fused, factored $\mathbb{Z}_{2^{64}}$ CUDA kernel with dependency-aware chunk pipelining for two-party Beaver MatMul. V1 cuts DRAM traffic by $3.79\times$ and balances both parties; V2 overlaps communication using adaptive row or column chunking; and V3 achieves up to $3.28\times$ end-to-end speedup. Overall, our study shows that operand dependencies, interconnect speed, and SM grid utilization jointly determine when finer chunking pays off. Thank you!
