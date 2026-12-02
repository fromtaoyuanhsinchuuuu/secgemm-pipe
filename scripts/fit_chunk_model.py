#!/usr/bin/env python3
"""
Analytical Chunk Cost Model — Out-of-Sample Calibrator & Validator (Section 3.2 & 4.3).

Model (for 2-party Beaver-Triple online MatMul over Z_{2^64}):
  T_init       = T_lat + (8 * K * min(M, N)) / B_comm
  t_comm(P)    = T_lat + (8 * K * max(M, N)) / (P * B_comm)
  t_comp(P)    = max(T_comp / P, T_wave) + T_launch
  T(P)         = T_init + min(t_comm(P), t_comp(P)) + P * max(t_comm(P), t_comp(P))

where T_wave captures the GPU SM-wave / under-occupancy latency floor once
per-chunk work drops below full-GPU saturation.

Strict Out-of-Sample Protocol (avoids circular in-sample fitting):
  - When V0/V1 baseline phase timings (comm_ms, comp_ms) are supplied via --baseline-csv:
      * Physical parameters (B_comm, T_comp) are fixed from the independent baseline run,
        and T_lat is set from the physical interconnect (latency_us for LAN, 15 us for P2P/Host).
      * Only the two small overhead parameters (T_launch, T_wave) are calibrated on
        endpoint chunk counts (default: P in {1, 32}).
      * All intermediate chunk counts (P in {2, 4, 8, 16}) are held out for strict
        out-of-sample validation (Val-MAPE, predicted P*, and latency penalty at P*).
  - Without --baseline-csv:
      * Calibrates all parameters on --fallback-fit-chunks (default: 1,2,32) and
        validates out-of-sample on the remaining held-out P values ({4, 8, 16}).

Usage:
  python3 scripts/fit_chunk_model.py \
      --chunk-csv results/comm/chunk_sweep_v2.csv \
      --baseline-csv results/comm/v0_baseline.csv \
      --out-dir results/comm
"""

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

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
    t_wave_ms: float = 0.0,
) -> np.ndarray:
    """Evaluate analytical makespan T(P) in milliseconds."""
    bytes_small = 8.0 * K * min(M, N)
    bytes_large = 8.0 * K * max(M, N)
    t_init = t_lat_ms + bytes_small / bw_bytes_per_ms
    t_comm = t_lat_ms + bytes_large / (P * bw_bytes_per_ms)
    t_comp = np.maximum(t_comp_ms / P, t_wave_ms) + t_launch_ms
    return t_init + np.minimum(t_comm, t_comp) + P * np.maximum(t_comm, t_comp)


def calibrate_overheads_from_v0(
    ps_fit: np.ndarray,
    ys_fit: np.ndarray,
    M: int,
    K: int,
    N: int,
    v0_comm_ms: float,
    v0_comp_ms: float,
    comm_mode: str = "p2p",
    latency_us: float = 0.0,
) -> Tuple[float, float, float, float, float]:
    """
    Fix physical parameters (B_comm, T_comp, T_lat) from independent baseline
    and calibrate ONLY (T_launch, T_wave) on the endpoint calibration points.
    """
    total_bytes = 8.0 * K * (M + N)
    bw_fixed = max(1e3, total_bytes / max(v0_comm_ms, 1e-6))
    comp_fixed = max(1e-3, v0_comp_ms)
    t_lat_fixed = max(0.01, latency_us / 1000.0) if comm_mode == "delay" else 0.015

    def loss(vec: np.ndarray) -> float:
        t_launch, t_wave = np.exp(vec)
        pred = predict_latency_ms(
            ps_fit, M, K, N, bw_fixed, t_lat_fixed, t_launch, comp_fixed, t_wave
        )
        rel = (pred - ys_fit) / np.maximum(ys_fit, 1e-6)
        return float(np.mean(rel * rel))

    best_x = np.log(np.array([0.05, 0.5], dtype=np.float64))
    best_l = loss(best_x)

    for launch0 in np.geomspace(0.01, 0.5, 16):
        for wave0 in np.geomspace(0.02, 2.5, 24):
            cand = np.log(np.array([launch0, wave0], dtype=np.float64))
            l = loss(cand)
            if l < best_l:
                best_l = l
                best_x = cand

    steps = np.array([0.5, 0.5], dtype=np.float64)
    lo = np.log(np.array([0.005, 0.01], dtype=np.float64))
    hi = np.log(np.array([0.8, 5.0], dtype=np.float64))

    for _ in range(160):
        improved = False
        for d in range(2):
            for sign in (-1.0, 1.0):
                trial = best_x.copy()
                trial[d] = float(np.clip(trial[d] + sign * steps[d], lo[d], hi[d]))
                l = loss(trial)
                if l < best_l:
                    best_l = l
                    best_x = trial
                    improved = True
        if not improved:
            steps *= 0.5
            if np.max(steps) < 1e-4:
                break

    t_launch, t_wave = np.exp(best_x)
    return float(bw_fixed), float(t_lat_fixed), float(t_launch), float(comp_fixed), float(t_wave)


def calibrate_all_from_subset(
    ps_fit: np.ndarray,
    ys_fit: np.ndarray,
    M: int,
    K: int,
    N: int,
) -> Tuple[float, float, float, float, float]:
    """Fallback calibration on subset ps_fit when baseline CSV is unavailable."""
    total_bytes = 8.0 * K * (M + N)
    y_p1 = float(ys_fit[int(np.argmin(ps_fit))])

    def loss(vec: np.ndarray) -> float:
        bw, t_lat, t_launch, t_comp, t_wave = np.exp(vec)
        pred = predict_latency_ms(ps_fit, M, K, N, bw, t_lat, t_launch, t_comp, t_wave)
        rel = (pred - ys_fit) / np.maximum(ys_fit, 1e-6)
        return float(np.mean(rel * rel))

    best_x = np.log(np.array([total_bytes / max(0.05, 0.5 * y_p1), 0.02, 0.05, 0.5 * y_p1, 0.5]))
    best_l = loss(best_x)

    for frac in (0.2, 0.4, 0.6, 0.8):
        cand_comp = max(0.01, frac * y_p1)
        cand_bw = max(1e3, total_bytes / max(0.01, (1.0 - frac) * y_p1))
        for cand_lat in (0.01, 0.05):
            for cand_wave in (0.05, 0.5, 1.5):
                cand = np.log(np.array([cand_bw, cand_lat, 0.05, cand_comp, cand_wave], dtype=np.float64))
                l = loss(cand)
                if l < best_l:
                    best_l = l
                    best_x = cand

    steps = np.array([0.8, 0.8, 0.8, 0.8, 0.8], dtype=np.float64)
    lo = np.log(np.array([1e2, 1e-3, 1e-3, 1e-3, 1e-2], dtype=np.float64))
    hi = np.log(np.array([1e10, 5.0, 2.0, 1e5, 10.0], dtype=np.float64))

    for _ in range(180):
        improved = False
        for d in range(5):
            for sign in (-1.0, 1.0):
                trial = best_x.copy()
                trial[d] = float(np.clip(trial[d] + sign * steps[d], lo[d], hi[d]))
                l = loss(trial)
                if l < best_l:
                    best_l = l
                    best_x = trial
                    improved = True
        if not improved:
            steps *= 0.5
            if np.max(steps) < 1e-4:
                break

    bw, t_lat, t_launch, t_comp, t_wave = np.exp(best_x)
    return float(bw), float(t_lat), float(t_launch), float(t_comp), float(t_wave)


def parse_int_set(csv_str: str) -> Set[int]:
    return {int(tok.strip()) for tok in csv_str.split(",") if tok.strip()}


def main() -> None:
    parser = argparse.ArgumentParser(description="Out-of-sample Track B analytical chunk model validator.")
    parser.add_argument("--chunk-csv", type=Path, required=True, help="CSV from chunk sweep (V2/V3)")
    parser.add_argument("--baseline-csv", type=Path, default=None, help="V0 CSV with comm_ms/comp_ms")
    parser.add_argument("--fit-chunks", type=str, default="1,32",
                        help="Endpoint P values used for (T_lat, T_launch) calibration when V0 is provided")
    parser.add_argument("--fallback-fit-chunks", type=str, default="1,2,32",
                        help="Subset of P values used for calibration when V0 baseline is absent")
    parser.add_argument("--out-dir", type=Path, default=Path("results/comm"), help="Directory for summary & plots")
    parser.add_argument("--no-plot", action="store_true", help="Skip PDF plot generation")
    args = parser.parse_args()

    chunk_rows = load_csv(args.chunk_csv)
    if not chunk_rows:
        raise SystemExit(f"ERROR: No rows found in {args.chunk_csv}")

    fit_set_v0 = parse_int_set(args.fit_chunks)
    fit_set_fb = parse_int_set(args.fallback_fit_chunks)

    base_map: Dict[Tuple[str, int, int, int, str, float, float], Tuple[float, float]] = {}
    for r in load_csv(args.baseline_csv):
        if r.get("mode") != "online":
            continue
        bver = r.get("version", "v0").lower()
        key = (
            bver,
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
        f"{'Ver':<4} {'Shape':<14} {'Comm':<15} {'Axis':<4} {'Mode':<17} "
        f"{'P*_e':>4} {'P*_m':>4} {'Pen%':>6} {'ValMAPE%':>9} {'AllMAPE%':>9}"
    )
    print("-" * 100)

    for key, pts in sorted(groups.items()):
        ver, M, K, N, cmode, bw_cfg, lat_cfg = key
        pts = sorted(pts, key=lambda t: t[0])
        ps = np.array([p for p, _, _ in pts], dtype=np.float64)
        ys = np.array([y for _, y, _ in pts], dtype=np.float64)
        axis_str = pts[0][2]

        # Match V2 -> V0 sequential baseline, V3 -> V1 sequential baseline (never mix V0 unfused with V3 fused!)
        seq_ver = "v1" if ver.lower() == "v3" else "v0"
        base_key = (seq_ver, M, K, N, cmode, bw_cfg, lat_cfg)
        seq_comm, seq_comp = base_map.get(base_key, (None, None))

        if seq_comm is not None and seq_comp is not None:
            cal_mode = f"{seq_ver}_plus_endpoints"
            fit_mask = np.array([int(p) in fit_set_v0 for p in ps], dtype=bool)
            if fit_mask.sum() < 1:
                fit_mask[0] = True
                fit_mask[-1] = True
            bw_bpms, t_lat, t_launch, t_comp, t_wave = calibrate_overheads_from_v0(
                ps[fit_mask], ys[fit_mask], M, K, N, seq_comm, seq_comp,
                comm_mode=cmode, latency_us=lat_cfg,
            )
        else:
            cal_mode = "subset_only"
            fit_mask = np.array([int(p) in fit_set_fb for p in ps], dtype=bool)
            if fit_mask.sum() < 2:
                fit_mask[0] = True
                fit_mask[-1] = True
            bw_bpms, t_lat, t_launch, t_comp, t_wave = calibrate_all_from_subset(
                ps[fit_mask], ys[fit_mask], M, K, N
            )

        val_mask = ~fit_mask
        preds = predict_latency_ms(ps, M, K, N, bw_bpms, t_lat, t_launch, t_comp, t_wave)

        emp_idx = int(np.argmin(ys))
        mod_idx = int(np.argmin(preds))
        p_emp = int(ps[emp_idx])
        p_mod = int(ps[mod_idx])
        t_p1 = float(ys[0])
        t_best = float(ys[emp_idx])
        t_at_mod = float(ys[mod_idx])
        gain = t_p1 / t_best if t_best > 0 else 1.0
        penalty_pct = ((t_at_mod - t_best) / max(t_best, 1e-9)) * 100.0

        all_mape = float(np.mean(np.abs(preds - ys) / np.maximum(ys, 1e-9)) * 100.0)
        val_mape = (
            float(np.mean(np.abs(preds[val_mask] - ys[val_mask]) / np.maximum(ys[val_mask], 1e-9)) * 100.0)
            if np.any(val_mask)
            else all_mape
        )
        bw_gbs = (bw_bpms * 1000.0) / 1e9

        s_lbl = shape_label(M, K, N)
        c_lbl = comm_label(cmode, bw_cfg, lat_cfg)
        print(
            f"{ver:<4} {s_lbl:<14} {c_lbl:<15} {axis_str:<4} {cal_mode:<17} "
            f"{p_emp:>4d} {p_mod:>4d} {penalty_pct:>5.2f}% {val_mape:>8.2f}% {all_mape:>8.2f}%"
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
            "calibration_mode": cal_mode,
            "fit_ps": ";".join(str(int(p)) for p in ps[fit_mask]),
            "val_ps": ";".join(str(int(p)) for p in ps[val_mask]),
            "p_star_emp": p_emp,
            "p_star_model": p_mod,
            "p_star_penalty_pct": round(penalty_pct, 3),
            "t_p1_ms": round(t_p1, 4),
            "t_best_ms": round(t_best, 4),
            "speedup_vs_p1": round(gain, 4),
            "val_mape_pct": round(val_mape, 3),
            "all_mape_pct": round(all_mape, 3),
            "fit_bw_gbs": round(bw_gbs, 4),
            "fit_t_lat_us": round(t_lat * 1000.0, 3),
            "fit_t_launch_us": round(t_launch * 1000.0, 3),
            "fit_t_comp_ms": round(t_comp, 4),
            "fit_t_wave_ms": round(t_wave, 4),
        })

        if have_mpl:
            fig, ax = plt.subplots(figsize=(5.8, 3.9))
            p_dense = np.geomspace(float(ps.min()), float(ps.max()), 120)
            y_dense = predict_latency_ms(p_dense, M, K, N, bw_bpms, t_lat, t_launch, t_comp, t_wave)

            ax.plot(p_dense, y_dense, "--", linewidth=1.8, color="#E45756",
                    label=f"Analytical model (P*={p_mod}, Val-MAPE={val_mape:.1f}%)")
            ax.scatter(ps[fit_mask], ys[fit_mask], marker="s", s=55, color="#4C78A8", zorder=4,
                       label="Calibration points")
            if np.any(val_mask):
                ax.scatter(ps[val_mask], ys[val_mask], marker="o", s=65, color="#54A24B", zorder=5,
                           label="Held-out validation points")
            ax.plot(ps, ys, "-", linewidth=1.2, alpha=0.5, color="#333333")

            ax.set_xscale("log", base=2)
            ax.set_xticks([int(p) for p in ps])
            ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
            ax.set_xlabel("Number of Chunks (P)")
            ax.set_ylabel("Median End-to-End Latency (ms)")
            ax.set_title(f"Out-of-Sample Chunk Model: {ver.upper()} {s_lbl} ({c_lbl}, axis={axis_str})")
            ax.grid(True, linestyle="--", alpha=0.4)
            ax.legend(fontsize=7.8)
            fig.tight_layout()

            safe_s = s_lbl.replace("^3", "cubed")
            out_pdf = args.out_dir / f"fig4_model_{ver}_{safe_s}_{c_lbl.lower()}.pdf"
            fig.savefig(out_pdf, bbox_inches="tight")
            plt.close(fig)

    with summary_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)
    print(f"\n[fit_chunk_model] Wrote out-of-sample summary to {summary_path}")


if __name__ == "__main__":
    main()
