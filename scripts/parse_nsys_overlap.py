#!/usr/bin/env python3
"""
Nsight Systems (nsys) SQLite Overlap Analyzer & Publication Fig. 2 Generator.

Key rigor guarantees:
  1. Uses exact NVTX range boundaries (`beaver_online_iter` in `NVTX_EVENTS`)
     to isolate the last steady-state online iteration, excluding warmup runs
     and excluding initial H2D input uploads / final D2H output downloads.
     (Falls back to gap clustering only if NVTX_EVENTS is missing, with warning.)
  2. Reports GPU 0, GPU 1, AND joint dual-GPU makespan separately.
  3. Separates REAL Memcpy (P2P / Host DMA) overlap from SIMULATED LAN delay
     (`comm_delay_kernel`) overlap.
  4. Reports BOTH Overlap % AND actual End-to-End Makespan Speedup (V0 / V2).

Usage:
  python3 scripts/parse_nsys_overlap.py \
      --v0-sqlite results/comm/nsys_v0_seq.sqlite \
      --v2-sqlite results/comm/nsys_v2_pipe.sqlite \
      --p2p-sqlite results/comm/nsys_v2_p2p.sqlite \
      --out-dir results/comm
"""

import argparse
import csv
import sqlite3
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple


Interval = Tuple[int, int]  # (start_ns, end_ns)
Event = Tuple[int, int, int, str, str]  # (start_ns, end_ns, device_id, lane, category)


def merge_intervals(intervals: List[Interval]) -> List[Interval]:
    if not intervals:
        return []
    ordered = sorted(intervals)
    merged = [ordered[0]]
    for s, e in ordered[1:]:
        ps, pe = merged[-1]
        if s <= pe:
            if e > pe:
                merged[-1] = (ps, e)
        else:
            merged.append((s, e))
    return merged


def total_ns(intervals: List[Interval]) -> int:
    return sum(e - s for s, e in merge_intervals(intervals))


def intersect_ns(a: List[Interval], b: List[Interval]) -> int:
    ma = merge_intervals(a)
    mb = merge_intervals(b)
    i = j = 0
    acc = 0
    while i < len(ma) and j < len(mb):
        s = max(ma[i][0], mb[j][0])
        e = min(ma[i][1], mb[j][1])
        if e > s:
            acc += e - s
        if ma[i][1] < mb[j][1]:
            i += 1
        else:
            j += 1
    return acc


def classify_kernel(name: str) -> Tuple[str, str]:
    low = name.lower()
    if "comm_delay" in low:
        return ("comm", "comm_delay")
    if "mask_sub" in low:
        return ("compute", "mask")
    if "reconstruct_add" in low:
        return ("compute", "reconstruct")
    return ("compute", "gemm")


def load_nvtx_iter_windows(
    cur: sqlite3.Cursor, tables: set, strings: Dict[int, str], range_name: str
) -> List[Interval]:
    """Return sorted [(start_ns, end_ns), ...] for NVTX ranges matching range_name."""
    if "NVTX_EVENTS" not in tables:
        return []

    cols = {row[1] for row in cur.execute("PRAGMA table_info(NVTX_EVENTS)").fetchall()}
    if "start" not in cols or "end" not in cols:
        return []

    windows: List[Interval] = []
    has_text = "text" in cols
    has_text_id = "textId" in cols

    if has_text and has_text_id:
        rows = cur.execute("SELECT start, end, text, textId FROM NVTX_EVENTS WHERE end > start").fetchall()
        for s, e, txt, tid in rows:
            label = txt if txt else (strings.get(tid, "") if tid is not None else "")
            if label == range_name:
                windows.append((int(s), int(e)))
    elif has_text:
        rows = cur.execute("SELECT start, end, text FROM NVTX_EVENTS WHERE end > start").fetchall()
        for s, e, txt in rows:
            if txt == range_name:
                windows.append((int(s), int(e)))
    elif has_text_id:
        rows = cur.execute("SELECT start, end, textId FROM NVTX_EVENTS WHERE end > start").fetchall()
        for s, e, tid in rows:
            if strings.get(tid, "") == range_name:
                windows.append((int(s), int(e)))

    windows.sort()
    return windows


def load_nsys_trace(sqlite_path: Path, range_name: str) -> Tuple[List[Event], Optional[Interval], str]:
    """
    Load GPU kernel + memcpy events and extract the last steady-state iteration.
    Returns (events_in_iter, nvtx_window_or_none, boundary_source).
    """
    conn = sqlite3.connect(str(sqlite_path))
    cur = conn.cursor()

    tables = {
        row[0]
        for row in cur.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
    }

    strings: Dict[int, str] = {}
    if "StringIds" in tables:
        for sid, val in cur.execute("SELECT id, value FROM StringIds"):
            strings[sid] = val or ""

    nvtx_windows = load_nvtx_iter_windows(cur, tables, strings, range_name)

    all_events: List[Event] = []
    if "CUPTI_ACTIVITY_KIND_KERNEL" in tables:
        cols = {
            row[1]
            for row in cur.execute("PRAGMA table_info(CUPTI_ACTIVITY_KIND_KERNEL)").fetchall()
        }
        name_col = "shortName" if "shortName" in cols else "demangledName"
        dev_col = "deviceId" if "deviceId" in cols else "0"
        q = f"SELECT start, end, {dev_col}, {name_col} FROM CUPTI_ACTIVITY_KIND_KERNEL"
        for start, end, dev_id, name_id in cur.execute(q):
            if end <= start:
                continue
            kname = strings.get(name_id, str(name_id)) if isinstance(name_id, int) else str(name_id)
            lane, cat = classify_kernel(kname)
            all_events.append((int(start), int(end), int(dev_id), lane, cat))

    if "CUPTI_ACTIVITY_KIND_MEMCPY" in tables:
        cols = {
            row[1]
            for row in cur.execute("PRAGMA table_info(CUPTI_ACTIVITY_KIND_MEMCPY)").fetchall()
        }
        dev_col = "deviceId" if "deviceId" in cols else "0"
        q = f"SELECT start, end, {dev_col} FROM CUPTI_ACTIVITY_KIND_MEMCPY"
        for start, end, dev_id in cur.execute(q):
            if end <= start:
                continue
            all_events.append((int(start), int(end), int(dev_id), "comm", "memcpy"))

    conn.close()
    all_events.sort(key=lambda ev: ev[0])

    if nvtx_windows:
        # Select the last NVTX iteration window (steady state; excludes warmup & upload/download).
        w_start, w_end = nvtx_windows[-1]
        selected = [ev for ev in all_events if ev[0] >= w_start and ev[1] <= w_end]
        if selected:
            return selected, (w_start, w_end), f"nvtx:{range_name} ({len(nvtx_windows)} iters)"

    # Fallback: gap clustering (only if NVTX was unavailable)
    print(
        f"[WARNING] NVTX range '{range_name}' not found in {sqlite_path.name}; "
        "falling back to gap-based clustering (less reliable for low-BW traces).",
        file=sys.stderr,
    )
    if not all_events:
        return [], None, "empty"

    gap_ns = int(2.0 * 1e6)
    clusters: List[List[Event]] = []
    cur_c: List[Event] = [all_events[0]]
    cur_end = all_events[0][1]
    for ev in all_events[1:]:
        if ev[0] - cur_end > gap_ns:
            clusters.append(cur_c)
            cur_c = [ev]
            cur_end = ev[1]
        else:
            cur_c.append(ev)
            if ev[1] > cur_end:
                cur_end = ev[1]
    clusters.append(cur_c)
    iter_clusters = [c for c in clusters if any(ev[4] == "gemm" for ev in c)]
    chosen = iter_clusters[-1] if iter_clusters else clusters[-1]
    return chosen, None, "fallback_gap"


def compute_gpu_stats(evs: List[Event]) -> dict:
    if not evs:
        return {
            "events": 0,
            "makespan_ms": 0.0,
            "comm_ms": 0.0,
            "memcpy_ms": 0.0,
            "delay_ms": 0.0,
            "comp_ms": 0.0,
            "overlap_ms": 0.0,
            "overlap_memcpy_ms": 0.0,
            "overlap_delay_ms": 0.0,
            "ov_comm_pct": 0.0,
            "ov_min_pct": 0.0,
        }

    t_min = min(ev[0] for ev in evs)
    t_max = max(ev[1] for ev in evs)
    comm_iv = [(ev[0], ev[1]) for ev in evs if ev[3] == "comm"]
    memcpy_iv = [(ev[0], ev[1]) for ev in evs if ev[4] == "memcpy"]
    delay_iv = [(ev[0], ev[1]) for ev in evs if ev[4] == "comm_delay"]
    comp_iv = [(ev[0], ev[1]) for ev in evs if ev[3] == "compute"]

    comm_ns = total_ns(comm_iv)
    memcpy_ns = total_ns(memcpy_iv)
    delay_ns = total_ns(delay_iv)
    comp_ns = total_ns(comp_iv)
    ov_ns = intersect_ns(comm_iv, comp_iv)
    ov_memcpy_ns = intersect_ns(memcpy_iv, comp_iv)
    ov_delay_ns = intersect_ns(delay_iv, comp_iv)

    min_cc = min(comm_ns, comp_ns)
    return {
        "events": len(evs),
        "makespan_ms": round((t_max - t_min) / 1e6, 3),
        "comm_ms": round(comm_ns / 1e6, 3),
        "memcpy_ms": round(memcpy_ns / 1e6, 3),
        "delay_ms": round(delay_ns / 1e6, 3),
        "comp_ms": round(comp_ns / 1e6, 3),
        "overlap_ms": round(ov_ns / 1e6, 3),
        "overlap_memcpy_ms": round(ov_memcpy_ns / 1e6, 3),
        "overlap_delay_ms": round(ov_delay_ns / 1e6, 3),
        "ov_comm_pct": round((100.0 * ov_ns / comm_ns) if comm_ns > 0 else 0.0, 2),
        "ov_min_pct": round((100.0 * ov_ns / min_cc) if min_cc > 0 else 0.0, 2),
    }


def analyze_trace(label: str, sqlite_path: Path, range_name: str) -> Tuple[dict, List[Event]]:
    iter_events, nvtx_win, boundary_src = load_nsys_trace(sqlite_path, range_name)
    if not iter_events:
        raise RuntimeError(f"No GPU events found in {sqlite_path}")

    gpu0 = [ev for ev in iter_events if ev[2] == 0]
    gpu1 = [ev for ev in iter_events if ev[2] == 1]

    s0 = compute_gpu_stats(gpu0)
    s1 = compute_gpu_stats(gpu1)

    joint_start = min(ev[0] for ev in iter_events)
    joint_end = max(ev[1] for ev in iter_events)
    joint_ms = round((joint_end - joint_start) / 1e6, 3)
    nvtx_ms = round((nvtx_win[1] - nvtx_win[0]) / 1e6, 3) if nvtx_win else joint_ms

    row = {
        "trace": label,
        "sqlite": sqlite_path.name,
        "boundary": boundary_src,
        "joint_makespan_ms": joint_ms,
        "nvtx_wall_ms": nvtx_ms,
        "gpu0_comm_ms": s0["comm_ms"],
        "gpu0_memcpy_ms": s0["memcpy_ms"],
        "gpu0_delay_ms": s0["delay_ms"],
        "gpu0_comp_ms": s0["comp_ms"],
        "gpu0_overlap_ms": s0["overlap_ms"],
        "gpu0_ov_memcpy_ms": s0["overlap_memcpy_ms"],
        "gpu0_ov_delay_ms": s0["overlap_delay_ms"],
        "gpu0_ov_min_pct": s0["ov_min_pct"],
        "gpu1_comm_ms": s1["comm_ms"],
        "gpu1_memcpy_ms": s1["memcpy_ms"],
        "gpu1_delay_ms": s1["delay_ms"],
        "gpu1_comp_ms": s1["comp_ms"],
        "gpu1_overlap_ms": s1["overlap_ms"],
        "gpu1_ov_memcpy_ms": s1["overlap_memcpy_ms"],
        "gpu1_ov_delay_ms": s1["overlap_delay_ms"],
        "gpu1_ov_min_pct": s1["ov_min_pct"],
    }
    return row, iter_events


def plot_timeline_comparison(
    v0_info: Tuple[dict, List[Event]],
    v2_info: Tuple[dict, List[Event]],
    out_pdf: Path,
) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.patches import Patch
    except ImportError:
        print("[parse_nsys_overlap] matplotlib not installed; skipping Fig. 2 PDF.")
        return

    colors = {
        "mask": "#4C78A8",
        "reconstruct": "#72B7B2",
        "gemm": "#F58518",
        "memcpy": "#54A24B",
        "comm_delay": "#E45756",
    }
    labels = {
        "mask": "Mask ($D_p, E_p$)",
        "reconstruct": "Reconstruct ($D, E$)",
        "gemm": "Beaver GEMM",
        "memcpy": "Real DMA / P2P Memcpy",
        "comm_delay": "Simulated LAN Delay",
    }

    has_gpu1 = any(ev[2] == 1 for ev in v2_info[1])
    max_ms = max(v0_info[0]["joint_makespan_ms"], v2_info[0]["joint_makespan_ms"]) * 1.04
    speedup = (
        v0_info[0]["joint_makespan_ms"] / v2_info[0]["joint_makespan_ms"]
        if v2_info[0]["joint_makespan_ms"] > 0
        else 1.0
    )

    fig_h = 5.0 if has_gpu1 else 4.0
    fig, axes = plt.subplots(2, 1, figsize=(8.6, fig_h), sharex=True)
    panels = [
        (axes[0], "V0 (Sequential Baseline)", v0_info[0], v0_info[1]),
        (axes[1], f"V2 (Dual-Stream Pipeline, {speedup:.2f}x speedup)", v2_info[0], v2_info[1]),
    ]

    for ax, title, stats, evs in panels:
        t0 = min(ev[0] for ev in evs)
        for s, e, dev, lane, cat in evs:
            if has_gpu1:
                # 4 lanes: GPU0 Comp (0), GPU0 Comm (1), GPU1 Comp (2.3), GPU1 Comm (3.3)
                base_y = 0.0 if dev == 0 else 2.3
                y = base_y + (1.0 if lane == "comm" else 0.0)
            else:
                if dev != 0:
                    continue
                y = 1.0 if lane == "comm" else 0.0
            start_ms = (s - t0) / 1e6
            dur_ms = max((e - s) / 1e6, max_ms * 0.0015)
            ax.broken_barh([(start_ms, dur_ms)], (y - 0.32, 0.64),
                           facecolors=colors.get(cat, "#888888"),
                           edgecolors="none", alpha=0.92)

        if has_gpu1:
            ax.set_yticks([0.0, 1.0, 2.3, 3.3])
            ax.set_yticklabels(["GPU0 Comp", "GPU0 Comm", "GPU1 Comp", "GPU1 Comm"], fontsize=8.0)
            ax.set_ylim(-0.55, 3.85)
        else:
            ax.set_yticks([0.0, 1.0])
            ax.set_yticklabels(["Compute\nStream", "Comm\nStream"], fontsize=8.5)
            ax.set_ylim(-0.55, 1.55)

        ax.set_xlim(0.0, max_ms)
        ax.grid(axis="x", linestyle="--", alpha=0.35)
        ax.set_title(
            f"{title} — Joint Makespan: {stats['joint_makespan_ms']:.2f} ms | "
            f"GPU0 Ov: {stats['gpu0_overlap_ms']:.2f} ms ({stats['gpu0_ov_min_pct']:.1f}%) "
            f"[Memcpy: {stats['gpu0_ov_memcpy_ms']:.2f} ms, Delay: {stats['gpu0_ov_delay_ms']:.2f} ms]",
            fontsize=8.6,
        )

    axes[1].set_xlabel("Elapsed Time Inside Steady-State Online Iteration (ms)", fontsize=9)
    handles = [Patch(facecolor=colors[k], label=labels[k]) for k in colors]
    fig.legend(handles=handles, loc="upper center", ncol=5, fontsize=7.6,
               bbox_to_anchor=(0.5, 1.02), frameon=False)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)
    print(f"[parse_nsys_overlap] Wrote Fig. 2 vector timeline to {out_pdf}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Parse nsys SQLite traces using NVTX boundaries.")
    parser.add_argument("--v0-sqlite", type=Path, default=None, help="V0 sequential .sqlite trace")
    parser.add_argument("--v2-sqlite", type=Path, default=None, help="V2 pipelined .sqlite trace")
    parser.add_argument("--p2p-sqlite", type=Path, default=None, help="Optional native P2P V2 .sqlite trace")
    parser.add_argument("--nvtx-range", type=str, default="beaver_online_iter", help="NVTX range name")
    parser.add_argument("--out-dir", type=Path, default=Path("results/comm"), help="Output directory")
    parser.add_argument("--no-plot", action="store_true", help="Skip Fig. 2 PDF generation")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    summaries: List[dict] = []
    v0_info = None
    v2_info = None

    if args.v0_sqlite and args.v0_sqlite.exists():
        v0_info = analyze_trace("v0_seq", args.v0_sqlite, args.nvtx_range)
        summaries.append(v0_info[0])
    if args.v2_sqlite and args.v2_sqlite.exists():
        v2_info = analyze_trace("v2_pipe", args.v2_sqlite, args.nvtx_range)
        summaries.append(v2_info[0])
    if args.p2p_sqlite and args.p2p_sqlite.exists():
        p2p_info = analyze_trace("v2_p2p", args.p2p_sqlite, args.nvtx_range)
        summaries.append(p2p_info[0])

    if not summaries:
        raise SystemExit("ERROR: No existing .sqlite trace files found.")

    print(
        f"{'Trace':<9} {'Joint(ms)':>9} {'G0_Comm':>8} {'G0_Comp':>8} {'G0_Ov':>7} "
        f"{'G0_Ov%':>7} {'G0_MemOv':>8} {'G1_Ov':>7} {'G1_Ov%':>7} {'Boundary'}"
    )
    print("-" * 105)
    for s in summaries:
        print(
            f"{s['trace']:<9} {s['joint_makespan_ms']:>9.3f} {s['gpu0_comm_ms']:>8.3f} "
            f"{s['gpu0_comp_ms']:>8.3f} {s['gpu0_overlap_ms']:>7.3f} {s['gpu0_ov_min_pct']:>6.1f}% "
            f"{s['gpu0_ov_memcpy_ms']:>8.3f} {s['gpu1_overlap_ms']:>7.3f} "
            f"{s['gpu1_ov_min_pct']:>6.1f}% {s['boundary']}"
        )

    if v0_info is not None and v2_info is not None:
        spd = v0_info[0]["joint_makespan_ms"] / max(v2_info[0]["joint_makespan_ms"], 1e-6)
        print(f"\n[parse_nsys_overlap] End-to-End Makespan Speedup (V0 / V2): {spd:.3f}x")

    csv_out = args.out_dir / "nsys_overlap_summary.csv"
    with csv_out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summaries[0].keys()))
        w.writeheader()
        w.writerows(summaries)
    print(f"[parse_nsys_overlap] Wrote overlap metrics to {csv_out}")

    if not args.no_plot and v0_info is not None and v2_info is not None:
        plot_timeline_comparison(v0_info, v2_info, args.out_dir / "fig2_nsys_timeline.pdf")


if __name__ == "__main__":
    main()
