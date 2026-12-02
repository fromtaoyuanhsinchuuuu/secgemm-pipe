#!/usr/bin/env python3
"""
Generate PPoPP-ready PDF figures from standardized CSV results produced by
`build/beaver_bench`, `scripts/run_sweep.sh`, Track A (`results/comp/`),
and Track B (`results/comm/`).

Supported figures:
  - Fig. 1 : 2x2 Ablation Latency & Speedup (`ablation.csv`)
  - Fig. 3 : Single-GPU Kernel Speedup (`kernel_only.csv`)
  - Fig. 3b: 5-Stage Compute Optimization Waterfall (`compute_ablation.csv`)
  - Fig. 3c: Nsight Compute (ncu) DRAM Read/Write Traffic & Efficiency
             (`ncu_summary.csv` or raw `ncu_v0_*.csv` / `ncu_v1_*.csv`)
  - Fig. 4 : Chunk-Size Sensitivity (`chunk_sensitivity.csv`)

Usage:
  python3 scripts/plot_figures.py --results-dir results --out-dir results/figures
"""

import argparse
import csv
import io
import math
import re
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker as mticker
    import numpy as np
except ImportError as exc:
    raise SystemExit(
        f"Missing plotting dependency ({exc}). Install with: pip install matplotlib numpy"
    )


# PPoPP two-column publication styling (embedded TrueType fonts, colorblind-safe palette)
plt.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.size": 8.5,
    "axes.titlesize": 9.2,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

PALETTE = {
    "v0": "#4C78A8",
    "v1": "#F58518",
    "v2": "#54A24B",
    "v3": "#E45756",
    "read": "#4C78A8",
    "write": "#F58518",
    "l2": "#54A24B",
    "occ": "#B279A2",
}


def load_csv(path: Optional[Path]) -> List[dict]:
    if path is None or not path.exists():
        return []
    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def find_first_existing(candidates: List[Path]) -> Optional[Path]:
    for p in candidates:
        if p.exists():
            return p
    return None


def shape_label(row: dict) -> str:
    m, k, n = int(row["M"]), int(row["K"]), int(row["N"])
    if m == k == n:
        return f"{m}³"
    return f"{m}×{k}×{n}"


def shape_safe(label: str) -> str:
    return label.replace("×", "x").replace("³", "cubed").replace("^3", "cubed")


def comm_label(row: dict) -> str:
    mode = row["comm_mode"]
    if mode == "delay":
        return f"LAN {float(row['bw_gbps']):g}G/{float(row['latency_us']):g}us"
    return mode.upper()


# -----------------------------------------------------------------------------
# Fig. 1: 2x2 Ablation Study (V0 / V1 / V2 / V3)
# -----------------------------------------------------------------------------
def plot_ablation(rows: List[dict], out_dir: Path) -> None:
    if not rows:
        print("[plot] Skipping Fig. 1 (no ablation.csv rows found)")
        return

    by_comm = defaultdict(list)
    for r in rows:
        if r.get("mode", "online") != "online":
            continue
        by_comm[comm_label(r)].append(r)

    versions = ["v0", "v1", "v2", "v3"]
    ver_labels = {
        "v0": "V0 (Unfused + Seq)",
        "v1": "V1 (Fused + Seq)",
        "v2": "V2 (Unfused + Pipe)",
        "v3": "V3 (Fused + Pipe)",
    }

    for comm_name, c_rows in by_comm.items():
        shapes = []
        seen = set()
        table = defaultdict(dict)
        for r in c_rows:
            s = shape_label(r)
            if s not in seen:
                seen.add(s)
                shapes.append(s)
            table[s][r["version"]] = float(r["median_ms"])

        x = np.arange(len(shapes))
        width = 0.19

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.95))

        for idx, v in enumerate(versions):
            lat = [table[s].get(v, np.nan) for s in shapes]
            ax1.bar(x + (idx - 1.5) * width, lat, width, color=PALETTE[v], label=ver_labels[v])

            spd = [
                (table[s]["v0"] / table[s][v])
                if ("v0" in table[s] and v in table[s] and table[s][v] > 0)
                else np.nan
                for s in shapes
            ]
            bars = ax2.bar(x + (idx - 1.5) * width, spd, width, color=PALETTE[v], label=ver_labels[v])
            if v == "v3":
                for bar, val in zip(bars, spd):
                    if not math.isnan(val):
                        ax2.text(
                            bar.get_x() + bar.get_width() / 2,
                            val + 0.04,
                            f"{val:.1f}×",
                            ha="center",
                            va="bottom",
                            fontsize=6.6,
                            fontweight="bold",
                        )

        ax1.set_title(f"End-to-End Latency ({comm_name})")
        ax1.set_ylabel("Median Latency (ms)")
        ax1.set_xticks(x)
        ax1.set_xticklabels(shapes, rotation=24, ha="right")
        ax1.grid(axis="y", linestyle="--", alpha=0.35)

        ax2.set_title(f"Speedup vs. V0 ({comm_name})")
        ax2.set_ylabel("Speedup (×)")
        ax2.axhline(1.0, color="black", linewidth=0.8, linestyle=":")
        ax2.set_xticks(x)
        ax2.set_xticklabels(shapes, rotation=24, ha="right")
        ax2.grid(axis="y", linestyle="--", alpha=0.35)
        ax2.margins(y=0.14)

        handles, labels = ax1.get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False,
                   bbox_to_anchor=(0.5, 1.03), fontsize=7.4)
        fig.tight_layout(rect=[0, 0, 1, 0.93])
        safe = comm_name.lower().replace(" ", "_").replace("/", "_")
        out_path = out_dir / f"fig1_ablation_{safe}.pdf"
        fig.savefig(out_path, bbox_inches="tight", pad_inches=0.04)
        plt.close(fig)
        print(f"[plot] Wrote {out_path}")


# -----------------------------------------------------------------------------
# Fig. 3: Single-GPU Kernel Speedup (V0 vs V1)
# -----------------------------------------------------------------------------
def plot_kernel_only(rows: List[dict], out_dir: Path) -> None:
    if not rows:
        print("[plot] Skipping Fig. 3 kernel speedup (no kernel_only.csv rows found)")
        return

    table_p0 = defaultdict(dict)
    table_p1 = defaultdict(dict)
    shapes = []
    seen = set()
    for r in rows:
        mode = r.get("mode", "")
        if mode not in ("kernel_p0", "kernel_p1"):
            continue
        s = shape_label(r)
        if s not in seen:
            seen.add(s)
            shapes.append(s)
        if mode == "kernel_p0":
            table_p0[s][r["version"]] = float(r["median_ms"])
        else:
            table_p1[s][r["version"]] = float(r["median_ms"])

    if not shapes:
        return

    has_p1 = any("v0" in table_p1[s] and "v1" in table_p1[s] for s in shapes)
    x = np.arange(len(shapes))

    def get_spd(tbl):
        return [
            (tbl[s]["v0"] / tbl[s]["v1"])
            if ("v0" in tbl[s] and "v1" in tbl[s] and tbl[s]["v1"] > 0)
            else np.nan
            for s in shapes
        ]

    fig, ax = plt.subplots(figsize=(5.6, 2.9))
    if has_p1:
        w = 0.36
        s0 = get_spd(table_p0)
        s1 = get_spd(table_p1)
        b0 = ax.bar(x - w / 2, s0, w, color=PALETTE["v1"], label="Party 0 (3→2 mul factored)")
        b1 = ax.bar(x + w / 2, s1, w, color=PALETTE["v0"], label="Party 1 (2 mul fused)")
        for bars in (b0, b1):
            for bar in bars:
                val = bar.get_height()
                if not math.isnan(val):
                    ax.text(bar.get_x() + bar.get_width() / 2, val + 0.06,
                            f"{val:.1f}×", ha="center", va="bottom", fontsize=6.6)
        ax.legend(frameon=False, loc="upper right")
    else:
        s0 = get_spd(table_p0)
        b0 = ax.bar(x, s0, 0.52, color=PALETTE["v1"])
        for bar, val in zip(b0, s0):
            if not math.isnan(val):
                ax.text(bar.get_x() + bar.get_width() / 2, val + 0.06,
                        f"{val:.1f}×", ha="center", va="bottom", fontsize=7.0)

    ax.axhline(1.0, color="black", linewidth=0.8, linestyle=":")
    ax.set_xticks(x)
    ax.set_xticklabels(shapes, rotation=24, ha="right")
    ax.set_ylabel("Kernel Speedup (V0 / V1)")
    ax.set_title("Single-GPU Beaver Compute Kernel Speedup")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.margins(y=0.14)
    fig.tight_layout()

    out_path = out_dir / "fig3_kernel_speedup.pdf"
    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print(f"[plot] Wrote {out_path}")


# -----------------------------------------------------------------------------
# Fig. 3b: 5-Stage Compute Optimization Waterfall (`compute_ablation.csv`)
# -----------------------------------------------------------------------------
def _clean_variant_label(raw: str) -> str:
    """Wrap long variant names cleanly across 2 lines for narrow PPoPP columns."""
    lbl = raw.replace("_", " ").strip()
    if len(lbl) <= 13:
        return lbl
    words = lbl.split()
    if len(words) >= 2:
        mid = len(words) // 2
        return " ".join(words[:mid]) + "\n" + " ".join(words[mid:])
    return lbl


def plot_compute_waterfall(rows: List[dict], out_dir: Path) -> None:
    if not rows:
        print("[plot] Skipping Fig. 3b (no compute_ablation.csv rows found)")
        return

    # Prefer kernel_p0 if present (Party 0 is the critical path with D*E term)
    has_p0 = any(r.get("mode") == "kernel_p0" for r in rows)
    filtered = [r for r in rows if (not has_p0 or r.get("mode") == "kernel_p0")]

    by_shape: Dict[str, List[Tuple[str, float]]] = defaultdict(list)
    shape_order: List[str] = []
    for r in filtered:
        s = shape_label(r)
        if s not in by_shape:
            shape_order.append(s)
        var = r.get("variant") or r.get("version", "stage")
        by_shape[s].append((var, float(r["median_ms"])))

    stage_colors = ["#4C78A8", "#72B7B2", "#54A24B", "#F58518", "#E45756", "#B279A2"]

    for s in shape_order:
        stages = by_shape[s]
        if len(stages) < 2:
            continue
        names = [_clean_variant_label(v) for v, _ in stages]
        lats = [t for _, t in stages]
        base = lats[0]
        x = np.arange(len(stages))

        fig, ax = plt.subplots(figsize=(5.6, 3.0))

        for i, lat in enumerate(lats):
            col = stage_colors[min(i, len(stage_colors) - 1)]
            ax.bar(i, lat, width=0.56, color=col, edgecolor="#222222", linewidth=0.5, zorder=3)

            # Draw shaded drop connector from previous stage -> current stage
            if i > 0:
                prev_lat = lats[i - 1]
                delta = prev_lat - lat
                ax.plot([i - 0.28, i + 0.28], [prev_lat, prev_lat],
                        color="#666666", linestyle=":", linewidth=0.9, zorder=2)
                if delta > 0:
                    ax.bar(i, delta, bottom=lat, width=0.56,
                           color="#D9D9D9", edgecolor="#888888",
                           linestyle="--", linewidth=0.6, alpha=0.45, zorder=2)

            spd = base / lat if lat > 0 else 1.0
            top_y = max(lat, lats[i - 1]) if i > 0 else lat
            label_y = lat + max(lats) * 0.025
            # Place latency + cumulative speedup cleanly above the solid bar
            if i > 0 and (lats[i - 1] - lat) < max(lats) * 0.14:
                label_y = top_y + max(lats) * 0.025
            ax.text(
                i,
                label_y,
                f"{lat:.2f} ms\n({spd:.2f}×)",
                ha="center",
                va="bottom",
                fontsize=7.0,
                fontweight="bold" if i == len(lats) - 1 else "normal",
            )

        ax.set_xticks(x)
        ax.set_xticklabels(names, fontsize=7.4)
        ax.set_ylabel("Median Kernel Latency (ms)")
        ax.set_title(f"Compute Optimization Waterfall — {s} (Party 0)")
        ax.grid(axis="y", linestyle="--", alpha=0.35, zorder=0)
        ax.margins(y=0.22)
        fig.tight_layout()

        out_path = out_dir / f"fig3b_compute_waterfall_{shape_safe(s)}.pdf"
        fig.savefig(out_path, bbox_inches="tight", pad_inches=0.04)
        plt.close(fig)
        print(f"[plot] Wrote {out_path}")

    # Combined multi-shape speedup progression summary (if >=2 shapes)
    if len(shape_order) >= 2:
        fig, ax = plt.subplots(figsize=(6.2, 3.0))
        markers = ["o", "s", "^", "D", "v"]
        first_names = [_clean_variant_label(v) for v, _ in by_shape[shape_order[0]]]
        for idx, s in enumerate(shape_order):
            stages = by_shape[s]
            base = stages[0][1]
            spds = [base / t if t > 0 else np.nan for _, t in stages]
            ax.plot(
                np.arange(len(spds)),
                spds,
                marker=markers[idx % len(markers)],
                linewidth=1.9,
                markersize=5.5,
                label=s,
            )
        ax.set_xticks(np.arange(len(first_names)))
        ax.set_xticklabels(first_names, fontsize=7.4)
        ax.set_ylabel("Cumulative Speedup vs. Naive (×)")
        ax.set_title("5-Stage Compute Optimization Progression Across Shapes")
        ax.axhline(1.0, color="black", linewidth=0.8, linestyle=":")
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(frameon=False, ncol=min(4, len(shape_order)), loc="upper left", fontsize=7.4)
        fig.tight_layout()
        out_path = out_dir / "fig3b_compute_waterfall_summary.pdf"
        fig.savefig(out_path, bbox_inches="tight", pad_inches=0.04)
        plt.close(fig)
        print(f"[plot] Wrote {out_path}")


# -----------------------------------------------------------------------------
# Fig. 3c: Nsight Compute (ncu) DRAM Read/Write Traffic & Efficiency
# -----------------------------------------------------------------------------
def _unit_to_bytes(val: float, unit: str) -> float:
    u = unit.strip().lower()
    if u in ("b", "byte", "bytes"):
        return val
    if u in ("kb", "kbyte", "kbytes"):
        return val * 1e3
    if u in ("mb", "mbyte", "mbytes"):
        return val * 1e6
    if u in ("gb", "gbyte", "gbytes"):
        return val * 1e9
    return val


def _parse_float(raw: str) -> Optional[float]:
    if raw is None:
        return None
    s = raw.strip().replace(",", "")
    if not s or s.lower() in ("n/a", "nan", "none"):
        return None
    try:
        return float(s)
    except ValueError:
        return None


def parse_raw_ncu_csv(path: Path) -> Optional[dict]:
    """
    Parse raw `ncu --metrics ... --csv` output into per-iteration DRAM read/write MB,
    L2 hit rate (%), and SM active warp occupancy (%).
    """
    lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
    header_idx = None
    for idx, line in enumerate(lines):
        if '"ID"' in line and "Metric Name" in line:
            header_idx = idx
            break
    if header_idx is None:
        return None

    reader = csv.DictReader(io.StringIO("\n".join(lines[header_idx:])))
    # Group metrics by kernel invocation ID
    by_id: Dict[str, Dict[str, float]] = defaultdict(dict)
    kernel_names: Dict[str, str] = {}

    for row in reader:
        kid = (row.get("ID") or "").strip()
        if not kid or not kid.isdigit():
            continue
        kname = (row.get("Kernel Name") or "").strip()
        if kname:
            kernel_names[kid] = kname
        mname = (row.get("Metric Name") or "").strip()
        munit = (row.get("Metric Unit") or "").strip()
        mval = _parse_float(row.get("Metric Value"))
        if mval is None:
            continue
        if "dram__bytes_read" in mname:
            by_id[kid]["dram_read_bytes"] = _unit_to_bytes(mval, munit)
        elif "dram__bytes_write" in mname:
            by_id[kid]["dram_write_bytes"] = _unit_to_bytes(mval, munit)
        elif "lts__t_sector_hit_rate" in mname:
            by_id[kid]["l2_hit_pct"] = mval
        elif "sm__warps_active" in mname:
            by_id[kid]["sm_occ_pct"] = mval

    if not by_id:
        return None

    # Normalize across repeated (warmup + iters) runs by counting epilogue/fused invocations
    epilogue_hits = sum(1 for k in kernel_names.values() if "epilogue" in k.lower())
    num_iters = epilogue_hits if epilogue_hits > 0 else len(by_id)
    # If all kernels share one name (fused V1), each invocation is 1 iteration
    unique_names = set(kernel_names.values())
    if len(unique_names) == 1:
        num_iters = len(by_id)
    num_iters = max(1, num_iters)

    tot_read = sum(v.get("dram_read_bytes", 0.0) for v in by_id.values()) / num_iters
    tot_write = sum(v.get("dram_write_bytes", 0.0) for v in by_id.values()) / num_iters
    l2_vals = [v["l2_hit_pct"] for v in by_id.values() if "l2_hit_pct" in v]
    occ_vals = [v["sm_occ_pct"] for v in by_id.values() if "sm_occ_pct" in v]

    return {
        "dram_read_mb": tot_read / 1e6,
        "dram_write_mb": tot_write / 1e6,
        "l2_hit_pct": float(np.mean(l2_vals)) if l2_vals else np.nan,
        "sm_occ_pct": float(np.mean(occ_vals)) if occ_vals else np.nan,
    }


def load_ncu_records(results_dir: Path) -> List[dict]:
    """Load ncu comparison records from ncu_summary.csv or raw ncu_v0_*.csv / ncu_v1_*.csv."""
    summary_path = find_first_existing([
        results_dir / "comp" / "ncu_summary.csv",
        results_dir / "ncu_summary.csv",
    ])
    if summary_path is not None:
        out = []
        for r in load_csv(summary_path):
            read_mb = _parse_float(r.get("dram_read_mb"))
            write_mb = _parse_float(r.get("dram_write_mb"))
            if read_mb is None and "dram_bytes_read" in r:
                rb = _parse_float(r.get("dram_bytes_read"))
                read_mb = (rb / 1e6) if rb is not None else 0.0
            if write_mb is None and "dram_bytes_write" in r:
                wb = _parse_float(r.get("dram_bytes_write"))
                write_mb = (wb / 1e6) if wb is not None else 0.0
            out.append({
                "label": r.get("label") or r.get("shape") or "2048³",
                "version": r.get("version", "v0").lower(),
                "dram_read_mb": read_mb or 0.0,
                "dram_write_mb": write_mb or 0.0,
                "l2_hit_pct": _parse_float(r.get("l2_hit_pct")) or np.nan,
                "sm_occ_pct": _parse_float(r.get("sm_occ_pct") or r.get("sm_occupancy_pct")) or np.nan,
            })
        if out:
            return out

    # Auto-discover raw ncu_v{0,1}_*.csv files
    records = []
    for search_dir in (results_dir / "comp", results_dir):
        if not search_dir.exists():
            continue
        for p in sorted(search_dir.glob("ncu_v*.csv")):
            m = re.match(r"ncu_(v[01])_(.+)\.csv$", p.name, re.IGNORECASE)
            if not m:
                continue
            ver, tag = m.group(1).lower(), m.group(2)
            parsed = parse_raw_ncu_csv(p)
            if parsed is None:
                continue
            tag_map = {
                "2048": "2048³\n(P0)",
                "2048_p1": "2048³\n(P1)",
                "skinny_128x4096x4096": "128×4096²\n(P0)",
                "tiled_unfused_2048": "2048³\n(Unfused)",
            }
            if tag in tag_map:
                lbl = tag_map[tag]
            else:
                lbl = f"{tag}³" if tag.isdigit() else tag.replace("_", " ")
            parsed["version"] = ver
            parsed["label"] = lbl
            records.append(parsed)
    return records


def plot_ncu_dram(results_dir: Path, out_dir: Path) -> None:
    records = load_ncu_records(results_dir)
    if not records:
        print("[plot] Skipping Fig. 3c (no ncu_summary.csv or raw ncu_v0/v1_*.csv found)")
        return

    grouped: Dict[str, Dict[str, dict]] = defaultdict(dict)
    labels: List[str] = []
    for rec in records:
        lbl = rec["label"]
        if lbl not in grouped:
            labels.append(lbl)
        grouped[lbl][rec["version"]] = rec

    has_eff = any(
        not math.isnan(rec.get("l2_hit_pct", np.nan)) or not math.isnan(rec.get("sm_occ_pct", np.nan))
        for rec in records
    )

    ncols = 2 if has_eff else 1
    fig, axes = plt.subplots(1, ncols, figsize=(7.2 if has_eff else 4.2, 3.0))
    ax_dram = axes[0] if has_eff else axes

    x = np.arange(len(labels))
    w = 0.34

    for idx, ver in enumerate(("v0", "v1")):
        reads = [grouped[l].get(ver, {}).get("dram_read_mb", 0.0) for l in labels]
        writes = [grouped[l].get(ver, {}).get("dram_write_mb", 0.0) for l in labels]
        pos = x + (idx - 0.5) * w
        hatch = None if ver == "v1" else "//"
        ax_dram.bar(pos, reads, w, color=PALETTE["read"], hatch=hatch,
                    edgecolor="#222222", linewidth=0.5,
                    label=f"{ver.upper()} DRAM Read" if idx == 0 else None)
        ax_dram.bar(pos, writes, w, bottom=reads, color=PALETTE["write"], hatch=hatch,
                    edgecolor="#222222", linewidth=0.5,
                    label=f"{ver.upper()} DRAM Write" if idx == 0 else None)

        for xi, r_mb, w_mb, lbl in zip(pos, reads, writes, labels):
            tot = r_mb + w_mb
            if tot <= 0:
                continue
            if ver == "v1" and "unfused" in lbl.lower():
                note = f"{tot:.0f} MB\n(Tiled)"
            elif ver == "v1" and "v0" in grouped[lbl]:
                v0_tot = grouped[lbl]["v0"]["dram_read_mb"] + grouped[lbl]["v0"]["dram_write_mb"]
                if v0_tot > 0:
                    red = (1.0 - tot / v0_tot) * 100.0
                    note = f"{tot:.0f} MB\n(-{red:.0f}%)"
                else:
                    note = f"{tot:.0f} MB"
            else:
                note = f"{ver.upper()}\n{tot:.0f} MB"
            ax_dram.text(xi + (0.04 if ver == "v1" and "v0" in grouped[lbl] else 0.0),
                         tot + max(1.0, tot * 0.03), note,
                         ha="center", va="bottom", fontsize=6.4,
                         fontweight="bold" if (ver == "v1" and "unfused" not in lbl.lower()) else "normal")

    # Clean custom legend for Read/Write + V0 hatched vs V1 solid
    from matplotlib.patches import Patch
    dram_handles = [
        Patch(facecolor=PALETTE["read"], edgecolor="#222222", label="DRAM Read"),
        Patch(facecolor=PALETTE["write"], edgecolor="#222222", label="DRAM Write"),
        Patch(facecolor="#CCCCCC", edgecolor="#222222", hatch="//", label="V0 (Unfused)"),
        Patch(facecolor="#CCCCCC", edgecolor="#222222", label="V1 (Fused)"),
    ]
    ax_dram.set_xticks(x)
    ax_dram.set_xticklabels(labels, fontsize=7.0)
    ax_dram.set_ylabel("HBM Traffic per Iteration (MB)")
    ax_dram.set_title("HBM DRAM Read / Write Traffic (ncu)")
    ax_dram.grid(axis="y", linestyle="--", alpha=0.35)
    ax_dram.margins(y=0.22)
    ax_dram.legend(handles=dram_handles, frameon=False, ncol=2, fontsize=6.8, loc="upper right")

    if has_eff:
        ax_eff = axes[1]
        w2 = 0.18
        for idx, (ver, metric, col, lbl_m) in enumerate([
            ("v0", "l2_hit_pct", PALETTE["l2"], "V0 L2 Hit %"),
            ("v1", "l2_hit_pct", "#2E7D32", "V1 L2 Hit %"),
            ("v0", "sm_occ_pct", PALETTE["occ"], "V0 SM Occ %"),
            ("v1", "sm_occ_pct", "#6A1B9A", "V1 SM Occ %"),
        ]):
            vals = [grouped[l].get(ver, {}).get(metric, np.nan) for l in labels]
            pos = x + (idx - 1.5) * w2
            bars = ax_eff.bar(pos, vals, w2, color=col,
                              hatch="//" if ver == "v0" else None,
                              edgecolor="#222222", linewidth=0.4, label=lbl_m)
            for b, v in zip(bars, vals):
                if not math.isnan(v):
                    ax_eff.text(b.get_x() + b.get_width() / 2, v + 1.2,
                                f"{v:.0f}%", ha="center", va="bottom", fontsize=6.4)
        ax_eff.set_xticks(x)
        ax_eff.set_xticklabels(labels, fontsize=7.0)
        ax_eff.set_ylabel("Percentage (%)")
        ax_eff.set_ylim(0, 112)
        ax_eff.set_title("L2 Hit Rate & SM Occupancy (ncu)")
        ax_eff.grid(axis="y", linestyle="--", alpha=0.35)
        ax_eff.legend(frameon=False, ncol=2, fontsize=6.8, loc="upper right")

    fig.tight_layout()
    out_path = out_dir / "fig3c_ncu_dram_traffic.pdf"
    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print(f"[plot] Wrote {out_path}")


# -----------------------------------------------------------------------------
# Fig. 4: Chunk-Size Sensitivity Sweep (P = 1..32)
# -----------------------------------------------------------------------------
def plot_chunk_sensitivity(rows: List[dict], out_dir: Path) -> None:
    if not rows:
        print("[plot] Skipping Fig. 4 (no chunk_sensitivity.csv rows found)")
        return

    groups = defaultdict(lambda: defaultdict(list))
    for r in rows:
        key = (shape_label(r), comm_label(r), int(r["M"]), int(r["K"]), int(r["N"]))
        groups[key][r["version"]].append((int(r["chunks"]), float(r["median_ms"])))

    for (s_lbl, c_lbl, M, K, N), ver_map in groups.items():
        fig, ax = plt.subplots(figsize=(4.6, 3.0))
        for ver, pts in sorted(ver_map.items()):
            pts = sorted(pts)
            ps = [p for p, _ in pts]
            ms = [t for _, t in pts]
            col = PALETTE.get(ver, "#333333")
            ax.plot(ps, ms, marker="o", linewidth=1.9, markersize=5, color=col,
                    label=f"{ver.upper()} measured")

            best_i = int(np.argmin(ms))
            ax.scatter([ps[best_i]], [ms[best_i]], s=75, color=col, edgecolor="black",
                       zorder=5, label=f"{ver.upper()} best P*={ps[best_i]} ({ms[best_i]:.2f} ms)")

        ax.set_xscale("log", base=2)
        ax.set_xticks([1, 2, 4, 8, 16, 32])
        ax.get_xaxis().set_major_formatter(mticker.ScalarFormatter())
        ax.set_xlabel("Number of Chunks (P)")
        ax.set_ylabel("Median End-to-End Latency (ms)")
        ax.set_title(f"Chunk Sensitivity: {s_lbl} ({c_lbl})")
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(frameon=False, fontsize=7.2)
        fig.tight_layout()

        safe_s = shape_safe(s_lbl)
        safe_c = c_lbl.lower().replace(" ", "_").replace("/", "_")
        out_path = out_dir / f"fig4_chunks_{safe_s}_{safe_c}.pdf"
        fig.savefig(out_path, bbox_inches="tight", pad_inches=0.04)
        plt.close(fig)
        print(f"[plot] Wrote {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate PPoPP PDF figures from CSV/ncu outputs.")
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--out-dir", type=Path, default=Path("results/figures"))
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    plot_ablation(load_csv(args.results_dir / "ablation.csv"), args.out_dir)
    plot_kernel_only(load_csv(args.results_dir / "kernel_only.csv"), args.out_dir)

    compute_abl_path = find_first_existing([
        args.results_dir / "comp" / "compute_ablation.csv",
        args.results_dir / "compute_ablation.csv",
    ])
    plot_compute_waterfall(load_csv(compute_abl_path), args.out_dir)
    plot_ncu_dram(args.results_dir, args.out_dir)
    plot_chunk_sensitivity(load_csv(args.results_dir / "chunk_sensitivity.csv"), args.out_dir)


if __name__ == "__main__":
    main()
