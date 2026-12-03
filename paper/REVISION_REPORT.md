# SecGEMM-Pipe 论文第二轮深度修订报告（Round 2 Revision Report）

> 本报告记录 `paper-r2` 分支原始修订。合并后的论文见 [`main.pdf`](main.pdf)。
> 合并版以 ACM 出版记录订正 MPC-Pipe 的 DOI，并依据原始 CSV 将 V3 零延迟损失的配置数订正为 10/16。

**目标版本**：`paper/main_revised_v2.pdf`（保留 `paper/main_revised.pdf` 未覆盖）
**课程与格式**：National Taiwan University Parallel Programming Final Project（ACM/PPoPP `sigplan,anonymous,review` 雙盲格式，共 **9 頁**，嚴格 $\le 10$ 頁含參考文獻）

---

## A. 修改文件列表

| 檔案路徑 | 狀態 | 用途說明 |
| :--- | :---: | :--- |
| `paper/main_revised_v2.pdf` | 新增 | 第二輪深度修訂編譯產出之最終 PDF（9 頁） |
| `paper/REVISION_REPORT.md` | 新增 | 本修訂與審稿回應報告 |
| `paper/references.bib` | 更新 | 核查並補全 14 篇正式文獻之作者順序、卷期、頁碼、DOI/arXiv ID、URL 與存取日期 |
| `results/comm/paper_common_sections.tex` | 更新 | 修訂 Abstract、Sec 1 Intro、Sec 2 Threat Model（含公開 Metadata 假設）、Sec 5 Related Work 與 Table 6 |
| `results/comm/track_b_paper_sections.tex` | 更新 | 新增 V2 通訊複雜度與關鍵路徑表（Table 1）、Column Packing 空間分析、理想 2 階段上限（Eq. 9）、模型誤差來源、Held-Out Validation 數學定義（Eq. 10）、Model $P^*$ vs Fixed $P{=}8$ 離線比較表（Table 5）與 `nsys` `OverlapRatio` 定義 |
| `paper/track_a_and_eval.tex` | 更新 | 統一 GPU 術語（SM coverage / grid underutilization）、補齊 Baseline 公平性與 LAN 模擬邊界、核對 `ncu` 十進位 MB vs 二進位 MiB 單位、新增 Truncation/Tensor Core/Portability 討論、重寫 Limitations 與 Conclusion |
| `paper/main_revised.pdf` | 保留未動 | 第一輪修訂版 PDF |
| `src/*`, `Makefile`, `scripts/*`, `results/*.csv` | **未修改** | 嚴格遵守凍結規範，零更動 CUDA 實作、構建配置與原始實驗數據 |

---

## B. 逐章节修改说明

### 1. Abstract & Section 1 (Introduction)
- **原有問題**：原文將所有 PPML 推理泛化為 MatMul 主導，並將 `eliminates the straggler bottleneck` 等表述寫得過於絕對；對 `CryptGPU` 與 `MPC-Pipe` 的比較不夠精準。
- **修改方式與新增內容**：將 MatMul 定位調整為 Beaver-triple PPML 線上階段的主要瓶頸之一；明確 `MPC-Pipe`~\cite{mpcpipe2024} 在 PyTorch/CrypTen 層級研究 inter-linear、inner-layer 與 inter-batch pipelining；將 V1 貢獻改為「消除中間 HBM 寫回/重讀並大幅降低 Party 0/1 計算失衡」，V2/Evaluation 統一使用 `SM coverage` 與 `grid underutilization`。
- **修改依據**：`CryptGPU` 論文機制、`MPC-Pipe` ASPLOS '24 原文與 `src/kernels_comp.cu` 實作範圍。

### 2. Section 2 (Preliminaries and Threat Model)
- **原有問題**：缺少對執行元資料（矩陣維度、切分方向、Chunk 數）是否公開及 Timing Side-Channel 的安全邊界說明；未說明實驗中 Beaver triple 的實際生成方式。
- **修改方式與新增內容**：明確加入公開 Metadata 假設（矩陣維度、$P$、切分軸向與互連配置為公開執行元資料，不涵蓋 Metadata 隱藏與 Timing Side-Channel 防護）；明確說明測試框架是在 Host 上以確定性偽隨機數產生測試 Triple，並重申代數與訊息等價性不等同於端對端部署的形式化密碼學證明。
- **修改依據**：`src/cpu_ref.cpp` 與 `src/bench_main.cu` 之測試 Triple 生成邏輯，以及半誠實 2PC 協議邊界。

### 3. Section 3.1 (V1 Fused & Factored Beaver GEMM)
- **原有問題**：將 CTA 數增加表述為 `increase SM occupancy`，並寫成 `eliminates the 1.5x cross-party straggler bottleneck`。
- **修改方式與新增內容**：依 GPU 性能指標定義修正為 `increase SM coverage on skinny grids, without equating CTA count with full compute saturation`，並改為 `substantially reduces cross-party computational imbalance`。
- **修改依據**：GPU `Occupancy`（active warps / max warps）與 `SM coverage`（active SMs）之定義區別。

### 4. Section 3.2 (V2 Dependency-Aware Chunk Pipelining)
- **原有問題**：缺少協議通訊複雜度對比表、Column Packing 額外顯存量化、理想流水線加速上限推導與系統性誤差來源；存在絕對化措辭（`zero-overhead dispatch safeguard`、`physical interconnect latency`）。
- **修改方式與新增內容**：
  1. 新增 **Table 1**（V0 vs V2 通訊複雜度、邏輯訊息數 $2$ vs $P{+}1$ 與關鍵路徑對比）。
  2. 依據 `src/pipeline_comm.cu` 補入 Column Packing 空間分析：每張 GPU 延遲配置一個 `d_E_pack_send`（$S_{\text{pack}} = 8KN$ bytes，兩張卡共 $2S_{\text{pack}}$），預設 Strided 2D DMA 無需此專用打包緩衝區。
  3. 保留 Eq. (5)–(8) 並新增理想兩階段加速上限 **Eq. (9)**（$S_{\text{ideal}} = (I+C+G)/(I+\max(C,G)) \le 2$），明確列出 4 項理論假設並指出 $2\times$ 不適用於 V3 與 `host` 三階段模式。
  4. 新增 **Model Assumptions and Error Sources** 段落（固定 $B_{\text{comm}}$、打包式 $T_{\text{launch}}$、配置相關 $T_{\text{wave}}$、Host 兩階段近似）。
  5. 修正措辭：`a high-priority scheduling configuration`、`effective startup-latency parameter/assumption`。
- **修改依據**：`src/pipeline_comm.cu`（lines 57, 108–112, 828–889）與 Eq. (5)–(8) 物理結構。

### 5. Section 4 (Evaluation)
- **原有問題**：缺少 Baseline 公平性說明、LAN 模擬邊界、Held-Out MAPE 明確數學定義、Model-Selected $P^*$ vs Fixed $P{=}8$ 的實測對比表、`ncu` MB/MiB 單位說明與 `nsys` `OverlapRatio` 數學定義；存在 `strictly additive`、`8x wave-quantization` 等過度表述。
- **修改方式與新增內容**：
  1. **Sec 4.1**：區分 `PASS_FULL`（15 個自測）與 `PASS_SAMPLE`（benchmark），說明 `compute-sanitizer` 僅涵蓋代表性 V0–V3 配置；補充 V0/V2 共用 Unfused kernel、V1/V3 共用 Fused kernel 及 `host` 模式額外包含 `h2d_stream` 解耦的公平性說明；補充內部消融不代表外部 MPC 框架對比；補充 LAN 模擬器限制。
  2. **Sec 4.2**：`strictly additive` 改為 `complementary performance gains`；壓縮 Figure 4（P2P + Host）並保留 Table 4（全 5 種互連）。
  3. **Sec 4.3**：明確說明 Figure 5 使用十進位 MB（$10^6$ bytes）而內文引述原始 `ncu` 的二進位 MiB/GiB（$500.74\text{ MiB} = 525.1\text{ MB}$）。
  4. **Sec 4.4**：新增 Eq. (10)（$H=\{2,4,8,16\}$ 之 MAPE 定義）與校準端點範圍說明；新增 **Table 5**（4 形狀幾何平均：Fixed $P{=}8$ vs Model $P^*$ vs Empirical Best $P^*$）；誠實說明 summary CSV 僅存 10 次計時中位數、無逐次紀錄，因此對 `15.41 vs 15.48 ms` 與 `30.18 vs 30.20 ms` 改寫為 `no substantial performance improvement was observed`。
  5. **Sec 4.5**：明確定義 $\text{OverlapRatio} = |C \cap G| / \min(|C|, |G|)$，說明 `0.16 ms` real DMA 與 `9.52 ms` delay kernel 因區間交疊與捨入而不具嚴格可加性（聯集重疊 `9.67 ms`）。
- **修改依據**：`results/ablation.csv`、`results/chunk_sensitivity.csv`、`results/comm/chunk_model_summary.csv`、`scripts/plot_figures.py` 與 `scripts/parse_nsys_overlap.py`。

### 6. Section 5 (Related Work) & Section 6 (Extensibility, Limitations, Conclusion)
- **原有問題**：Table 6 使用簡化的 `×` 標記；缺少 Truncation、Tensor Core 替代方案與硬體可移植性討論。
- **修改方式與新增內容**：重寫 **Table 6** 為範圍與機制比較表（不再使用武斷的 `×`）；在 Sec 6 前新增 **Extensibility: Fixed-Point Truncation, Tensor Cores, and Portability** 与緊湊 **Limitations** 段落（涵蓋 12 項邊界），並平衡重寫 **Conclusion**。

---

## C. Review Response Table

| 審稿意見 / 問題（Weaknesses & Q1–Q12） | 處理狀態 | 具體回應與對應章節 |
| :--- | :---: | :--- |
| W1: 僅評估單一算子、無完整神經網路與 Truncation | Clarified as a limitation | Sec 1、Sec 2、Sec 6（Extensibility & Limitations）明確界定範圍並討論 Truncation 整合需求 |
| W2: 雙 GPU 屬同節點邏輯參與方、無真實跨節點 NIC 測試 | Clarified as a limitation | Sec 2、Sec 4.1、Sec 6 明確標註同節點設置與 GPU-timer 模擬 LAN 的邊界 |
| W3: Threat Model 缺少 Metadata 公開假設與 Triple 來源說明 | Resolved by revision | Sec 2 補入公開 Metadata 假設、Timing Side-Channel 範圍外聲明與偽隨機測試 Triple 說明 |
| W4: MPC-Pipe 與 CryptGPU 描述不準確、Table 過度簡化 | Resolved by revision | Sec 1、Sec 5、Table 6 修正為精確技術描述，移除未經證實的 `×` 標記 |
| W5: 缺少 V2 通訊複雜度、理想上限與空間分析 | Resolved by revision | Sec 3.2 新增 Table 1、Eq. (9) 理想兩階段上限與 `d_E_pack_send` $8KN$ 空間分析 |
| Q1–Q3: 軸向選擇與總通訊量、Chunk 粒度模型與誤差來源 | Resolved by revision | Sec 3.2 區分 $V_{\text{init}}$ 與 $V_{\text{total}}$，補充 4 項模型假設與誤差來源 |
| Q4–Q5: 模型選 $P^*$ 相較固定 $P{=}8$ 的實測收益與驗證口徑 | Addressed using existing experimental data | Sec 4.4 新增 Eq. (10) 與 **Table 5**（4 形狀離線評估：V2 P2P $0.76\times \to 1.01\times$；V3 P2P $2.07\times \to 3.07\times$） |
| Q6: Host 模式與 Strided DMA vs Packing 空間與統計顯著性 | Resolved by revision | Sec 3.2 量化 $S_{\text{pack}}=8KN$；Sec 4.4 誠實說明僅存中位數、無統計顯著差異聲明 |
| Q7–Q8: 固定 $P{=}8$ 在 NVLink 退化與 GPU 術語統一 | Resolved by revision | Sec 3.1/3.2/4.2/4.4 統一 `SM coverage` / `grid underutilization` 並正面保留與解釋 $0.62\times$ 退化 |
| Q9: `ncu` 單位一致性與 `nsys` 重疊率定義 | Resolved by revision | Sec 4.3 對齊 decimal MB 與 binary MiB；Sec 4.5 明確定義 $\text{OverlapRatio}$ 與非嚴格可加性 |
| Q10: Tensor Core 替代方案與硬體可移植性 | Clarified as a limitation | Sec 6 新增 Extensibility 段落說明 Tensor Core 分解開銷與 H100 專屬參數邊界 |
| Q11: Sanitizer 与正確性驗證範圍 | Resolved by revision | Sec 4.1 明確區分 `PASS_FULL`、`PASS_SAMPLE` 與代表性 Sanitizer 配置 |
| Q12: 真實跨節點 NCCL / Runtime 自動選 $P^*$ | Not addressed; requires future experiments | Sec 3.2 與 Sec 6 明確列為未來工作，未虛構實驗 |

---

## D. 数据分析来源

- **Table 5（Model-Selected $P^*$ vs Fixed $P{=}8$）**：
  - 來源：`results/ablation.csv`（V0 `median_ms`）、`results/chunk_sensitivity.csv`（V2/V3 各 $P \in \{1,2,4,8,16,32\}$ 之 `median_ms`）、`results/comm/chunk_model_summary.csv`（`p_star_model`, `p_star_emp`）。
  - 口徑：對 4 個共同形狀 `{2048^3, 4096^3, 128x4096x4096, 512x4096x4096}` 分別計算 `Speedup = T_V0 / T_variant(P)` 後取幾何平均（`exp(mean(log(Speedup)))`）。
- **Table 1 & Packing 空間**：
  - 來源：`src/pipeline_comm.cu`（`d_E_pack_send[p]` 配置邏輯、`exchange_contiguous_async` 與 `run_pipelined_online` 訊息排程）。
- **`nsys` Overlap 口徑**：
  - 來源：`scripts/parse_nsys_overlap.py`（lines 220–247：`total_ns` 區間並集、`intersect_ns` 交集、`ov_min_pct = 100 * ov_ns / min(comm_ns, comp_ns)`）與 `results/comm/nsys_overlap_summary.csv`。
- **`ncu` 單位轉換**：
  - 來源：`scripts/plot_figures.py`（lines 468–469：`/ 1e6` 轉為十進位 MB）與 `results/comp/summary_comp.md`（二進位 MiB/GiB）。

---

## E. 文献核查结果

14 篇文獻皆已核查正式出版資訊並以 `\cite{}` 自動編號引用（0 篇未引用、0 篇缺失）：
1. `anastasiadis2021cocopelia`（ISPASS '21）：修正作者順序為 `Petros Anastasiadis, Nikela Papadopoulou, Georgios I. Goumas, Nectarios Koziris`，補齊頁碼 `36–47` 與 DOI `10.1109/ISPASS51385.2021.00015`。
2. `anastasiadis2024uncut`（CLUSTER '24）：補齊頁碼 `143–154` 與 DOI `10.1109/CLUSTER59578.2024.00020`。
3. `beaver1991`（CRYPTO '91 / LNCS 576, 1992）：補齊 DOI `10.1007/3-540-46766-1_34`。
4. `chang2024flux`（arXiv:2406.06858, 2024）：核對 12 位完整作者列表與 arXiv URL。
5. `huang2022cheetah`（USENIX Security '22）：核對 `Zhicong Huang, Wen-jie Lu, Cheng Hong, Jiansheng Ding`，pp. `809–826`。
6. `knott2021crypten`（NeurIPS '21, Vol. 34）：核對 6 位作者與頁碼 `4961–4973`。
7. `mohassel2017secureml`（IEEE S&P '17）：核對作者、頁碼 `19–38` 與 DOI `10.1109/SP.2017.12`。
8. `mpcpipe2024`（ASPLOS '24, Vol. 4）：修正為 `Volume 4`, pp. `203–219`, DOI `10.1145/3622781.3674177`（作者 `Yongqin Wang, Rachit Rajat, Murali Annavaram`）。
9. `nvidia2023gemm`、`nvidia2024cuda`（Release 12.4）、`nvidia2024nsys`：補齊官方文件 URL 與 `Accessed: 2026-12-02`。
10. `osama2023streamk`（PPoPP '23）：核對 pp. `429–431` 與 DOI `10.1145/3572848.3577479`。
11. `tan2021cryptgpu`（IEEE S&P '21）：補齊 DOI `10.1109/SP40001.2021.00098` 並修正正文對其 multi-limb FP64 支援 $\mathbb{Z}_{2^{64}}$ 機制的描述。
12. `watson2022piranha`（USENIX Security '22）：核對作者與頁碼 `827–844`。

---

## F. 未解决问题

1. **無逐次 Iteration 統計紀錄**：`ablation.csv`、`chunk_sensitivity.csv` 與消融 CSV 僅保存 10 次計時的中位數、min/max 與 mean（無逐次 raw samples），無法事後補算 IQR、標準差或顯著性檢定（已於 Sec 4.4 如實說明）。
2. **模型簡化假設**：Eq. (8) 仍將 `host` 三階段流水線近似為兩階段，且 $B_{\text{comm}}$、$T_{\text{launch}}$、$T_{\text{wave}}$ 需針對配置校準，無法跨 GPU 架構或未見形狀免校準推論。
3. **需未來實驗項目**：真實跨節點 NIC / RDMA / NCCL 實驗、Runtime C++ 自動 $P^*$ 調度、Secure Fixed-Point Truncation 整合、Tensor Core 分解方案對比、以及非 H100 GPU（如 A100/RTX）跨架構驗證。

---

## G. 最终验收结果

- **PDF 實際頁數**：**9 頁**（含參考文獻，嚴格符合 $\le 10$ 頁要求）。
- **LaTeX 編譯狀態**：`tectonic main.tex` 編譯成功（`paper/main_revised_v2.pdf`，`357 KB`）。
- **引用與交叉引用狀態**：14/14 篇文獻全部解析正確（`[1]–[14]`），0 個 `??` 未解析交叉引用。
- **圖表與排版檢查**：全 9 頁視覺檢查通過（7 張圖 + 6 張表），已修復第 3 頁 `cudaMemcpy3DPeerAsync` / `cudaStreamCreateWithPriority` 與第 6 頁公式行寬溢出。
- **原始碼與數據完整性**：`src/`、`Makefile`、`scripts/` 與所有原始實驗 CSV 皆 **0 更動**。
