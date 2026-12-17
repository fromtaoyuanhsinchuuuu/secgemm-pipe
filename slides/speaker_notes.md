# SecGEMM-Pipe — Video Presentation Script (English)

- **Target length:** ~5–5.5 minutes (Requirement: 5–10 minutes)
- **Tip:** Open this file side-by-side while presenting `slides.pdf` (Pages 1–12).

---

### Page 1 — AI-usage-disclose (~10s)
> Before we begin, here is our AI usage disclosure statement for this project.

---

### Page 2 — Title: SecGEMM-Pipe (~15s)
> Hello everyone. Today we present **SecGEMM-Pipe**, a CUDA engine for accelerating two-party online Beaver-triple matrix multiplication over $\mathbb{Z}_{2^{64}}$ on dual GPUs.

---

### Page 3 — 1. Motivation & Problem Statement (~30s)
> In 2PC over $\mathbb{Z}_{2^{64}}$, linear layers use Beaver triples: mask, open $D$ and $E$, then compute $Z_p$.
>
> A naive sequential baseline, V0, has two bottlenecks. First, separate GEMMs write up to three intermediate matrices to HBM, and Party 0 does $1.5\times$ more multiplies. Second, opening full $D$ and $E$ serializes communication and compute—and on skinny shapes ($M \ll N$), naive row-chunking still exposes the entire $E$ matrix.

---

### Page 4 — 2. System Overview: $2 \times 2$ Modular Design (~20s)
> We use a modular $2 \times 2$ design: V0 is the sequential baseline, V1 adds our fused kernel, V2 adds adaptive chunk pipelining, and V3 combines both. All variants use exact `uint64_t` arithmetic and pass bit-exact CPU verification.

---

### Page 5 — 3. Method — V1: Fused & Factored $\mathbb{Z}_{2^{64}}$ Kernel (~35s)
> V1 solves the compute bottleneck in three ways. First, we fuse all products and the $C_p$ epilogue into register tiles, eliminating intermediate HBM traffic. Second, we factor Party 0's expression into $D(B_0 + E) + A_0 E$ in shared memory, cutting multiplies by $33\%$ and balancing both parties. Third, we use double-buffered SMEM, 16-byte vector loads, and shape-aware tile dispatch.

---

### Page 6 — 4. Method — V2: Dependency-Aware Chunk Pipelining (~35s)
> V2 exploits Beaver operand asymmetry: row chunks need $D_i$ and full $E$, while column chunks need full $D$ and $E_j$. So V2 picks row-chunking when $M \ge N$ and column-chunking when $M < N$, shrinking the initial barrier from $8KN$ to $8MK$ bytes.
>
> Separate `compute_stream`, `comm_stream`, and `h2d_stream` coordinate via CUDA events, and an SM-wave-aware cost model selects the optimal chunk count $P^*$.

---

### Page 7 — 5. Experimental Setup (~20s)
> We evaluate on a dual NVIDIA H100 80GB node with NV18 NVLink across seven square and skinny shapes, testing native P2P, host-staged PCIe, and emulated 10 to 100 Gbps LAN links.

---

### Page 8 — 6. Results — Single-GPU Compute Waterfall (V0 → V1) (~25s)
> Our five-stage compute waterfall reaches $3.67\times$ geometric-mean speedup on Party 0, peaking at $4.77\times$ on $32 \times 4096 \times 4096$ and $3399$ GOPS on $4096^3$. Factoring also drops the Party 0 to Party 1 latency ratio from $1.50\times$ down to $1.00$–$1.02\times$.

---

### Page 9 — 7. Results — HBM Traffic & Cache Efficiency (`ncu`) (~20s)
> Nsight Compute on $2048^3$ shows V1 cuts total DRAM traffic by $3.79\times$ ($1.85$ GiB to $500.74$ MiB), reduces DRAM writes by $4\times$, and boosts L2 hit rate from $66.85\%$ to $80.80\%$.

---

### Page 10 — 8. Results — End-to-End $2 \times 2$ Ablation (Dual H100) (~30s)
> Across all seven shapes at $P = 8$, V3 consistently wins on host-staged PCIe and emulated LAN—achieving $2.07\times$ geomean speedup over V0 on PCIe, and up to $3.15\times$ on $512 \times 4096^2$. In isolation, V2 cuts $2048^3$ latency by $22.7\%$ on 25 Gbps LAN, and adaptive column-chunking beats forced row-chunking by up to $1.72\times$.

---

### Page 11 — 9. Results — When Does Chunking Help? (P2P vs. Host PCIe) (~30s)
> Comparing NVLink P2P and host PCIe shows a key trade-off. On $4096^3$ over NVLink, V3 reaches $3.28\times$ speedup. But on tiny shapes like $32 \times 4096^2$, fixed $P = 8$ hurts because transfers take under $0.5$ ms while 32 CTAs/chunk underutilize 132 SMs. Our cost model avoids this by picking $P^* = 1$ on fast links and $P^* = 8$ to $32$ when overlap pays off.

---

### Page 12 — 10. Conclusion & Key Takeaways (~25s)
> In summary, SecGEMM-Pipe pairs a fused, factored $\mathbb{Z}_{2^{64}}$ kernel with adaptive chunk pipelining—cutting DRAM traffic by $3.79\times$ and reaching up to $3.28\times$ end-to-end speedup. Our results show that operand dependencies, interconnect speed, and SM grid utilization jointly govern when chunking helps. Thank you!
