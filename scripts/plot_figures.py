#!/usr/bin/env python3
"""
Generate PPoPP-ready PDF figures from standardized CSV results produced by
`build/beaver_bench` and `scripts/run_sweep.sh`.

Usage:
  python3 scripts/plot_figures.py --results-dir results --out-dir results/figures
"""

import argparse
import csv
import math
import os
from collections import defaultdict
from pathlib import Path

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
except ImportError as exc:
    raise SystemExit(
        f"Missing plotting dependency ({exc}). Install with: pip install matplotlib numpy"
    )


def load_csv(path: Path):
    if not path.exists():
        return []
    with path.open("r", newline="") as f:
        return list(csv.DictReader(f))


def shape_label(row):
    m, k, n = int(row["M"]), int(row["K"]), int(row["N"])
    if m == k == n:
        return f"{m}³"
    return f"{m}×{k}×{n}"


def comm_label(row):
    mode = row["comm_mode"]
    if mode == "delay":
        return f"LAN {float(row['bw_gbps']):g}G/{float(row['latency_us']):g}us"
    return mode.upper()


def plot_ablation(rows, out_dir: Path):
    if not rows:
        print("[plot] Skipping Fig. 1 (no ablation.csv rows found)")
        return

    # Group by comm environment
    by_comm = defaultdict(list)
    for r in rows:
        if r["mode"] != "online":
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

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.2))

        for idx, v in enumerate(versions):
            lat = [table[s].get(v, np.nan) for s in shapes]
            ax1.bar(x + (idx - 1.5) * width, lat, width, label=ver_labels[v])

            spd = [
                (table[s]["v0"] / table[s][v])
                if ("v0" in table[s] and v in table[s] and table[s][v] > 0)
                else np.nan
                for s in shapes
            ]
            ax2.bar(x + (idx - 1.5) * width, spd, width, label=ver_labels[v])

        ax1.set_title(f"End-to-End Latency ({comm_name})")
        ax1.set_ylabel("Median Latency (ms)")
        ax1.set_xticks(x)
        ax1.set_xticklabels(shapes, rotation=25, ha="right")
        ax1.grid(axis="y", linestyle="--", alpha=0.4)
        ax1.legend(fontsize=8)

        ax2.set_title(f"Speedup vs. V0 ({comm_name})")
        ax2.set_ylabel("Speedup (×)")
        ax2.axhline(1.0, color="black", linewidth=0.8, linestyle=":")
        ax2.set_xticks(x)
        ax2.set_xticklabels(shapes, rotation=25, ha="right")
        ax2.grid(axis="y", linestyle="--", alpha=0.4)

        fig.tight_layout()
        safe = comm_name.lower().replace(" ", "_").replace("/", "_")
        out_path = out_dir / f"fig1_ablation_{safe}.pdf"
        fig.savefig(out_path, bbox_inches="tight")
        plt.close(fig)
        print(f"[plot] Wrote {out_path}")


def plot_chunk_sensitivity(rows, out_dir: Path):
    if not rows:
        print("[plot] Skipping Fig. 4 (no chunk_sensitivity.csv rows found)")
        return

    # Group by (shape, comm_label)
    groups = defaultdict(lambda: defaultdict(list))
    for r in rows:
        key = (shape_label(r), comm_label(r), int(r["M"]), int(r["K"]), int(r["N"]))
        groups[key][r["version"]].append((int(r["chunks"]), float(r["median_ms"])))

    for (s_lbl, c_lbl, M, K, N), ver_map in groups.items():
        fig, ax = plt.subplots(figsize=(5.5, 3.8))
        for ver, pts in sorted(ver_map.items()):
            pts = sorted(pts)
            ps = [p for p, _ in pts]
            ms = [t for _, t in pts]
            ax.plot(ps, ms, marker="o", linewidth=2, label=f"{ver.upper()} measured")

            # Highlight empirical optimal P*
            best_i = int(np.argmin(ms))
            ax.scatter([ps[best_i]], [ms[best_i]], s=90, zorder=5,
                       label=f"{ver.upper()} best P*={ps[best_i]} ({ms[best_i]:.2f} ms)")

        ax.set_xscale("log", base=2)
        ax.set_xticks([1, 2, 4, 8, 16, 32])
        ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
        ax.set_xlabel("Number of Chunks (P)")
        ax.set_ylabel("Median End-to-End Latency (ms)")
        ax.set_title(f"Chunk Sensitivity: {s_lbl} ({c_lbl})")
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend(fontsize=8)
        fig.tight_layout()

        safe_s = s_lbl.replace("×", "x").replace("³", "cubed")
        safe_c = c_lbl.lower().replace(" ", "_").replace("/", "_")
        out_path = out_dir / f"fig4_chunks_{safe_s}_{safe_c}.pdf"
        fig.savefig(out_path, bbox_inches="tight")
        plt.close(fig)
        print(f"[plot] Wrote {out_path}")


def plot_kernel_only(rows, out_dir: Path):
    if not rows:
        print("[plot] Skipping Fig. 3 kernel speedup (no kernel_only.csv rows found)")
        return

    # Plot Party 0 V0 vs V1 kernel latency & speedup
    table = defaultdict(dict)
    shapes = []
    seen = set()
    for r in rows:
        if r["mode"] != "kernel_p0":
            continue
        s = shape_label(r)
        if s not in seen:
            seen.add(s)
            shapes.append(s)
        table[s][r["version"]] = float(r["median_ms"])

    if not shapes:
        return

    x = np.arange(len(shapes))
    speedups = [
        (table[s]["v0"] / table[s]["v1"])
        if ("v0" in table[s] and "v1" in table[s] and table[s]["v1"] > 0)
        else np.nan
        for s in shapes
    ]

    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    bars = ax.bar(x, speedups, width=0.55)
    for bar, val in zip(bars, speedups):
        if not math.isnan(val):
            ax.text(bar.get_x() + bar.get_width() / 2, val + 0.05,
                    f"{val:.2f}×", ha="center", va="bottom", fontsize=8)

    ax.axhline(1.0, color="black", linewidth=0.8, linestyle=":")
    ax.set_xticks(x)
    ax.set_xticklabels(shapes, rotation=25, ha="right")
    ax.set_ylabel("Kernel Speedup (V0 / V1)")
    ax.set_title("Single-GPU Beaver Compute Kernel Speedup (Party 0)")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()

    out_path = out_dir / "fig3_kernel_speedup.pdf"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"[plot] Wrote {out_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--out-dir", type=Path, default=Path("results/figures"))
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    plot_ablation(load_csv(args.results_dir / "ablation.csv"), args.out_dir)
    plot_chunk_sensitivity(load_csv(args.results_dir / "chunk_sensitivity.csv"), args.out_dir)
    plot_kernel_only(load_csv(args.results_dir / "kernel_only.csv"), args.out_dir)


if __name__ == "__main__":
    main()
