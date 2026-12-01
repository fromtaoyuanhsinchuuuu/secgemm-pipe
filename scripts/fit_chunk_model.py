#!/usr/bin/env python3
"""
Analytical Chunk Cost Model Fitter & Validator for Track B (Section 3.2 & 4.3).

Model (for 2-party Beaver-Triple online MatMul over Z_{2^64}):
  T_init       = T_lat + (8 * K * min(M, N)) / B_comm
  t_comm(P)    = T_lat + (8 * K * max(M, N)) / (P * B_comm)
  t_comp(P)    = T_comp / P + T_launch
  T(P)         = T_init + min(t_comm(P), t_comp(P)) + P * max(t_comm(P), t_comp(P))

Fits (B_comm, T_lat, T_launch, T_comp) per (version, shape, comm_mode) group,
predicts P* = argmin_{P in candidates} T(P), validates against empirical P*,
prints a summary table, and optionally overlays the analytical curve on Fig. 4.

Usage:
  python3 scripts/fit_chunk_model.py \
      --chunk-csv results/comm/chunk_sweep_v2.csv \
      --baseline-csv results/comm/v0_baseline.csv \
      --out-dir results/comm
"""

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np


def load_csv(path: Optional[Path]) -> List[dict]:
    if path is None or not path.exists():
        return []
    with path.open("r", newline="") as f:
        return list(csv.DictReader(f))


def shape_label(M: int, K: int, N: int) -> str:
    if M == K == N:
        return f"{M}^3"
    return f"{M}x{K}x{N}"


def comm_label(mode: str, bw_gbps: float, latency_us: float) -> str:
    if mode == "delay":
        return f"LAN_{bw_gbps:g}G_{latency_us:g}us"
    return mode.upper()


def predict_latency_ms(
    P: np.ndarray,
    M: int,
    K: int,
    N: int,
    bw_bytes_per_ms: float,
    t_lat_ms: float,
    t_launch_ms: float,
    t_comp_ms: float,
) -> np.ndarray:
    """Evaluate analytical makespan T(P) in milliseconds."""
    bytes_small = 8.0 * K * min(M, N)
    bytes_large = 8.0 * K * max(M, N)
    t_init = t_lat_ms + bytes_small / bw_bytes_per_ms
    t_comm = t_lat_ms + bytes_large / (P * bw_bytes_per_ms)
    t_comp = t_comp_ms / P + t_launch_ms
    return t_init + np.minimum(t_comm, t_comp) + P * np.maximum(t_comm, t_comp)


def fit_group_params(
    ps: np.ndarray,
    ys: np.ndarray,
    M: int,
    K: int,
    N: int,
    v0_comm_ms: Optional[float] = None,
    v0_comp_ms: Optional[float] = None,
) -> Tuple[float, float, float, float]:
    """
    Derivative-free coordinate search in log-parameter space (no scipy required).
    Returns (bw_bytes_per_ms, t_lat_ms, t_launch_ms, t_comp_ms).
    """
    total_bytes = 8.0 * K * (M + N)
    y_p1 = float(ys[int(np.argmin(ps))])

    # Initial guesses from V0 phase breakdown if available, else heuristics from P=1
    if v0_comp_ms is not None and v0_comp_ms > 0.0:
        comp0 = v0_comp_ms
    else:
        comp0 = max(0.05, 0.55 * y_p1)

    if v0_comm_ms is not None and v0_comm_ms > 0.0:
        bw0 = max(1e3, total_bytes / v0_comm_ms)
    else:
        bw0 = max(1e3, total_bytes / max(0.05, 0.45 * y_p1))

    lat0 = 0.02     # 20 us
    launch0 = 0.015 # 15 us

    # Log-space vector: [log(bw), log(t_lat), log(t_launch), log(t_comp)]
    x = np.log(np.array([bw0, lat0, launch0, comp0], dtype=np.float64))

    def loss(vec: np.ndarray) -> float:
        bw, t_lat, t_launch, t_comp = np.exp(vec)
        pred = predict_latency_ms(ps, M, K, N, bw, t_lat, t_launch, t_comp)
        rel = (pred - ys) / np.maximum(ys, 1e-6)
        return float(np.mean(rel * rel))

    best_x = x.copy()
    best_l = loss(best_x)

    # Multi-start over comp/comm split ratios to avoid local minima
    for frac in (0.2, 0.4, 0.6, 0.8):
        cand_comp = max(0.01, frac * y_p1)
        cand_bw = max(1e3, total_bytes / max(0.01, (1.0 - frac) * y_p1))
        for cand_lat in (0.005, 0.02, 0.08):
            cand = np.log(np.array([cand_bw, cand_lat, launch0, cand_comp], dtype=np.float64))
            l = loss(cand)
            if l < best_l:
                best_l = l
                best_x = cand

    # Pattern / coordinate descent refinement
    steps = np.array([0.8, 0.8, 0.8, 0.8], dtype=np.float64)
    lo_bound = np.log(np.array([1e2, 1e-4, 1e-4, 1e-3], dtype=np.float64))
    hi_bound = np.log(np.array([1e10, 50.0, 50.0, 1e5], dtype=np.float64))

    for _ in range(180):
        improved = False
        for d in range(4):
            for sign in (-1.0, 1.0):
                trial = best_x.copy()
                trial[d] = float(np.clip(trial[d] + sign * steps[d], lo_bound[d], hi_bound[d]))
                l = loss(trial)
                if l < best_l:
                    best_l = l
                    best_x = trial
                    improved = True
        if not improved:
            steps *= 0.5
            if np.max(steps) < 1e-4:
                break

    bw, t_lat, t_launch, t_comp = np.exp(best_x)
    return float(bw), float(t_lat), float(t_launch), float(t_comp)


def main() -> None:
    parser = argparse.ArgumentParser(description="Fit and validate Track B analytical chunk model.")
    parser.add_argument("--chunk-csv", type=Path, required=True, help="CSV from chunk sweep (V2/V3)")
    parser.add_argument("--baseline-csv", type=Path, default=None, help="Optional V0 CSV with comm_ms/comp_ms")
    parser.add_argument("--out-dir", type=Path, default=Path("results/comm"), help="Directory for summary & plots")
    parser.add_argument("--no-plot", action="store_true", help="Skip PDF plot generation")
    args = parser.parse_args()

    chunk_rows = load_csv(args.chunk_csv)
    if not chunk_rows:
        raise SystemExit(f"No rows found in {args.chunk_csv}")

    base_map: Dict[Tuple[int, int, int, str, float, float], Tuple[float, float]] = {}
    for r in load_csv(args.baseline_csv):
        if r.get("mode") != "online":
            continue
        key = (
            int(r["M"]),
            int(r["K"]),
            int(r["N"]),
            r["comm_mode"],
            float(r["bw_gbps"]),
            float(r["latency_us"]),
        )
        comm_ms = float(r.get("comm_ms", -1.0))
        comp_ms = float(r.get("comp_ms", -1.0))
        if comm_ms > 0.0 and comp_ms > 0.0:
            base_map[key] = (comm_ms, comp_ms)

    groups = defaultdict(list)
    for r in chunk_rows:
        if r.get("mode", "online") != "online":
            continue
        key = (
            r["version"],
            int(r["M"]),
            int(r["K"]),
            int(r["N"]),
            r["comm_mode"],
            float(r["bw_gbps"]),
            float(r["latency_us"]),
        )
        groups[key].append((int(r["chunks"]), float(r["median_ms"]), r.get("axis", "auto")))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = args.out_dir / "chunk_model_summary.csv"

    have_mpl = False
    if not args.no_plot:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            have_mpl = True
        except ImportError:
            print("[fit_chunk_model] matplotlib not installed; skipping PDF plots.")

    summary_rows = []
    print(
        f"{'Ver':<4} {'Shape':<14} {'Comm':<16} {'Axis':<4} "
        f"{'P*_emp':>6} {'P*_mod':>6} {'T(P1)':>8} {'T(P*)':>8} "
        f"{'Gain':>6} {'MAPE%':>7} {'B_eff(GB/s)':>11}"
    )
    print("-" * 102)

    for key, pts in sorted(groups.items()):
        ver, M, K, N, cmode, bw_cfg, lat_cfg = key
        pts = sorted(pts, key=lambda t: t[0])
        ps = np.array([p for p, _, _ in pts], dtype=np.float64)
        ys = np.array([y for _, y, _ in pts], dtype=np.float64)
        axis_str = pts[0][2]

        base_key = (M, K, N, cmode, bw_cfg, lat_cfg)
        v0_comm, v0_comp = base_map.get(base_key, (None, None))

        bw_bpms, t_lat, t_launch, t_comp = fit_group_params(
            ps, ys, M, K, N, v0_comm_ms=v0_comm, v0_comp_ms=v0_comp
        )
        preds = predict_latency_ms(ps, M, K, N, bw_bpms, t_lat, t_launch, t_comp)

        emp_idx = int(np.argmin(ys))
        mod_idx = int(np.argmin(preds))
        p_emp = int(ps[emp_idx])
        p_mod = int(ps[mod_idx])
        t_p1 = float(ys[0])
        t_best = float(ys[emp_idx])
        gain = t_p1 / t_best if t_best > 0 else 1.0
        mape = float(np.mean(np.abs(preds - ys) / np.maximum(ys, 1e-9)) * 100.0)
        bw_gbs = (bw_bpms * 1000.0) / 1e9  # bytes/ms -> GB/s

        s_lbl = shape_label(M, K, N)
        c_lbl = comm_label(cmode, bw_cfg, lat_cfg)
        print(
            f"{ver:<4} {s_lbl:<14} {c_lbl:<16} {axis_str:<4} "
            f"{p_emp:>6d} {p_mod:>6d} {t_p1:>8.2f} {t_best:>8.2f} "
            f"{gain:>5.2f}x {mape:>6.2f}% {bw_gbs:>11.2f}"
        )

        summary_rows.append({
            "version": ver,
            "M": M,
            "K": K,
            "N": N,
            "comm_mode": cmode,
            "bw_gbps": bw_cfg,
            "latency_us": lat_cfg,
            "axis": axis_str,
            "p_star_emp": p_emp,
            "p_star_model": p_mod,
            "t_p1_ms": round(t_p1, 4),
            "t_best_ms": round(t_best, 4),
            "speedup_vs_p1": round(gain, 4),
            "mape_pct": round(mape, 3),
            "fit_bw_gbs": round(bw_gbs, 4),
            "fit_t_lat_us": round(t_lat * 1000.0, 3),
            "fit_t_launch_us": round(t_launch * 1000.0, 3),
            "fit_t_comp_ms": round(t_comp, 4),
        })

        if have_mpl:
            fig, ax = plt.subplots(figsize=(5.6, 3.8))
            p_dense = np.geomspace(float(ps.min()), float(ps.max()), 120)
            y_dense = predict_latency_ms(p_dense, M, K, N, bw_bpms, t_lat, t_launch, t_comp)

            ax.plot(ps, ys, "o-", linewidth=2.0, label=f"{ver.upper()} measured (P*={p_emp})")
            ax.plot(p_dense, y_dense, "--", linewidth=1.8,
                    label=f"Analytical model (P*={p_mod}, MAPE={mape:.1f}%)")
            ax.scatter([p_emp], [t_best], s=90, zorder=5)

            ax.set_xscale("log", base=2)
            ax.set_xticks([int(p) for p in ps])
            ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
            ax.set_xlabel("Number of Chunks (P)")
            ax.set_ylabel("Median End-to-End Latency (ms)")
            ax.set_title(f"Chunk Model Fit: {ver.upper()} {s_lbl} ({c_lbl}, axis={axis_str})")
            ax.grid(True, linestyle="--", alpha=0.4)
            ax.legend(fontsize=8)
            fig.tight_layout()

            safe_s = s_lbl.replace("^3", "cubed")
            out_pdf = args.out_dir / f"fig4_model_{ver}_{safe_s}_{c_lbl.lower()}.pdf"
            fig.savefig(out_pdf, bbox_inches="tight")
            plt.close(fig)

    with summary_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)
    print(f"\n[fit_chunk_model] Wrote summary table to {summary_path}")


if __name__ == "__main__":
    main()
