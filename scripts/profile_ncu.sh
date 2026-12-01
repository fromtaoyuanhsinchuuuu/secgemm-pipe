#!/usr/bin/env bash
#SBATCH --job-name=beaver-comp-ncu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=00:30:00
#SBATCH --output=slurm-beaver-comp-%j.out
# NOTE: On Nano5, add your partition / account flags before submitting, e.g.:
#   sbatch --account=<YOUR_PROJECT_ID> --partition=<PARTITION> scripts/profile_ncu.sh
# You can also run locally: bash scripts/profile_ncu.sh

set -euo pipefail

if [[ -n "${SLURM_SUBMIT_DIR:-}" && -f "${SLURM_SUBMIT_DIR}/Makefile" ]]; then
    ROOT_DIR="$SLURM_SUBMIT_DIR"
else
    ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
fi
cd "$ROOT_DIR"

ARCH="${ARCH:-native}"
BIN="${BIN:-./build/beaver_bench}"
OUT_DIR="${OUT_DIR:-results/comp}"
WARMUP="${WARMUP:-3}"
ITERS="${ITERS:-10}"
VERIFY="${VERIFY:-sample}"
RUN_NCU="${RUN_NCU:-auto}"
RUN_ABLATION="${RUN_ABLATION:-1}"
REBUILD="${REBUILD:-0}"

case "$RUN_NCU" in
    auto|1|0) ;;
    *)
        echo "[profile_ncu] Error: RUN_NCU must be one of auto|1|0 (got '$RUN_NCU')" >&2
        exit 1
        ;;
esac

case "$RUN_ABLATION" in
    0|1) ;;
    *)
        echo "[profile_ncu] Error: RUN_ABLATION must be 0 or 1 (got '$RUN_ABLATION')" >&2
        exit 1
        ;;
esac

mkdir -p "$OUT_DIR"

if [[ "$REBUILD" == "1" || ! -x "$BIN" ]]; then
    echo "[profile_ncu] Building $BIN (ARCH=$ARCH, REBUILD=$REBUILD)..."
    if [[ "$REBUILD" == "1" ]]; then
        make clean
    fi
    make ARCH="$ARCH"
fi

if [[ ! -x "$BIN" ]]; then
    echo "[profile_ncu] Error: benchmark binary not executable at '$BIN'" >&2
    exit 1
fi

echo "[profile_ncu] Recording environment to $OUT_DIR/env_comp.txt..."
{
    echo "=== Date (UTC) ==="
    LC_ALL=C date -u
    echo "=== Hostname ==="
    hostname
    echo "=== Build ARCH ==="
    echo "$ARCH"
    echo "=== NVCC ==="
    nvcc --version || true
    echo "=== GPU List ==="
    nvidia-smi -L || true
    echo "=== Nsight Compute ==="
    if command -v ncu >/dev/null 2>&1; then
        ncu --version || true
    else
        echo "ncu: not found in PATH"
    fi
} > "$OUT_DIR/env_comp.txt"

echo "[profile_ncu] Running V1 bit-exact sanity check (131x97x137, party 0 & 1, verify=full)..."
for party in 0 1; do
    BEAVER_FUSED_VARIANT=opt "$BIN" --ver v1 --kernel-only --party "$party" \
        --M 131 --K 97 --N 137 \
        --warmup 0 --iters 1 --verify full > /dev/null
done
echo "[profile_ncu] Sanity check PASSED (131x97x137, party 0 & 1)."

KERNEL_CSV="$OUT_DIR/kernel_v0_v1.csv"
KERNEL_PLOT_CSV="$OUT_DIR/kernel_only.csv"
rm -f "$KERNEL_CSV"

SHAPES=(
    "1024 1024 1024"
    "2048 2048 2048"
    "4096 4096 4096"
    "32 4096 4096"
    "128 4096 4096"
    "512 4096 4096"
    "128 4096 11008"
)

echo "[profile_ncu] Sweeping 7 Track A shapes (V0 vs V1, party 0 & 1, warmup=$WARMUP, iters=$ITERS, verify=$VERIFY)..."
for shape in "${SHAPES[@]}"; do
    read -r M K N <<< "$shape"
    for ver in v0 v1; do
        for party in 0 1; do
            echo "[profile_ncu]   ${M}x${K}x${N} ver=$ver party=$party"
            if [[ "$ver" == "v1" ]]; then
                BEAVER_FUSED_VARIANT=opt "$BIN" --ver "$ver" --kernel-only --party "$party" \
                    --M "$M" --K "$K" --N "$N" \
                    --warmup "$WARMUP" --iters "$ITERS" \
                    --verify "$VERIFY" --no-header --csv "$KERNEL_CSV" > /dev/null
            else
                env -u BEAVER_FUSED_VARIANT "$BIN" --ver "$ver" --kernel-only --party "$party" \
                    --M "$M" --K "$K" --N "$N" \
                    --warmup "$WARMUP" --iters "$ITERS" \
                    --verify "$VERIFY" --no-header --csv "$KERNEL_CSV" > /dev/null
            fi
        done
    done
done

cp "$KERNEL_CSV" "$KERNEL_PLOT_CSV"
echo "[profile_ncu] Benchmark CSV written to $KERNEL_CSV (copied to $KERNEL_PLOT_CSV)."

ABLATION_CSV="$OUT_DIR/compute_ablation.csv"
ABLATION_STATUS_NOTE=""

ABLATION_SHAPES=(
    "2048 2048 2048"
    "4096 4096 4096"
    "32 4096 4096"
    "128 4096 4096"
    "128 4096 11008"
)

# Format: "variant_label cli_ver env_fused_variant"
ABLATION_VARIANTS=(
    "v0_naive v0 -"
    "v1_tiled_unfused v1 tiled_unfused"
    "v1_fused_nofactor v1 fused_nofactor"
    "v1_fused_base v1 fused_base"
    "v1_opt v1 opt"
)

tmp_ablation_row=""
ncu_err_tmp=""
cleanup_tmp() {
    if [[ -n "${tmp_ablation_row:-}" ]]; then
        rm -f "$tmp_ablation_row"
    fi
    if [[ -n "${ncu_err_tmp:-}" ]]; then
        rm -f "$ncu_err_tmp"
    fi
}
trap cleanup_tmp EXIT

if [[ "$RUN_ABLATION" == "1" ]]; then
    rm -f "$ABLATION_CSV"
    tmp_ablation_row="$(mktemp)"
    ablation_header_written=0

    echo "[profile_ncu] Running 5-stage compute waterfall ablation (5 shapes x 5 variants x 2 parties, warmup=$WARMUP, iters=$ITERS, verify=$VERIFY)..."
    for shape in "${ABLATION_SHAPES[@]}"; do
        read -r M K N <<< "$shape"
        for spec in "${ABLATION_VARIANTS[@]}"; do
            read -r var_name cli_ver fused_var <<< "$spec"
            for party in 0 1; do
                echo "[profile_ncu]   ablation: ${M}x${K}x${N} variant=$var_name party=$party"
                : > "$tmp_ablation_row"
                if [[ "$fused_var" == "-" ]]; then
                    env -u BEAVER_FUSED_VARIANT "$BIN" --ver "$cli_ver" --kernel-only --party "$party" \
                        --M "$M" --K "$K" --N "$N" \
                        --warmup "$WARMUP" --iters "$ITERS" \
                        --verify "$VERIFY" --no-header --csv "$tmp_ablation_row" > /dev/null
                else
                    BEAVER_FUSED_VARIANT="$fused_var" "$BIN" --ver "$cli_ver" --kernel-only --party "$party" \
                        --M "$M" --K "$K" --N "$N" \
                        --warmup "$WARMUP" --iters "$ITERS" \
                        --verify "$VERIFY" --no-header --csv "$tmp_ablation_row" > /dev/null
                fi

                if [[ $ablation_header_written -eq 0 ]]; then
                    hdr_line="$(sed -n '1p' "$tmp_ablation_row")"
                    if [[ -z "$hdr_line" ]]; then
                        echo "[profile_ncu] Error: empty CSV header from $BIN during ablation" >&2
                        exit 1
                    fi
                    printf 'variant,%s\n' "$hdr_line" > "$ABLATION_CSV"
                    ablation_header_written=1
                fi
                data_line="$(sed -n '2p' "$tmp_ablation_row")"
                if [[ -z "$data_line" ]]; then
                    echo "[profile_ncu] Error: missing CSV row from $BIN for $var_name (${M}x${K}x${N}, party=$party)" >&2
                    exit 1
                fi
                printf '%s,%s\n' "$var_name" "$data_line" >> "$ABLATION_CSV"
            done
        done
    done
    rm -f "$tmp_ablation_row"
    tmp_ablation_row=""
    echo "[profile_ncu] Compute ablation CSV written to $ABLATION_CSV."
else
    ABLATION_STATUS_NOTE="Skipped (RUN_ABLATION=0)."
    echo "[profile_ncu] $ABLATION_STATUS_NOTE"
fi

NCU_METRICS="dram__bytes_read.sum,dram__bytes_write.sum,lts__t_sector_hit_rate.pct,sm__warps_active.avg.pct_of_peak_sustained_active"
NCU_STATUS_NOTE=""

if [[ "$RUN_NCU" == "0" ]]; then
    NCU_STATUS_NOTE="Skipped (RUN_NCU=0)."
    echo "[profile_ncu] $NCU_STATUS_NOTE"
elif ! command -v ncu >/dev/null 2>&1; then
    if [[ "$RUN_NCU" == "1" ]]; then
        echo "[profile_ncu] Error: RUN_NCU=1, but 'ncu' was not found in PATH." >&2
        exit 1
    fi
    NCU_STATUS_NOTE="Skipped ('ncu' not found in PATH; RUN_NCU=auto)."
    echo "[profile_ncu] WARNING: $NCU_STATUS_NOTE" >&2
else
    NCU_CASES=(
        "ncu_v0_2048.csv v0 0 2048 2048 2048 -"
        "ncu_v1_2048.csv v1 0 2048 2048 2048 opt"
        "ncu_v1_tiled_unfused_2048.csv v1 0 2048 2048 2048 tiled_unfused"
        "ncu_v0_2048_p1.csv v0 1 2048 2048 2048 -"
        "ncu_v1_2048_p1.csv v1 1 2048 2048 2048 opt"
        "ncu_v0_skinny_128x4096x4096.csv v0 0 128 4096 4096 -"
        "ncu_v1_skinny_128x4096x4096.csv v1 0 128 4096 4096 opt"
    )
    echo "[profile_ncu] Running Nsight Compute (ncu) profiling..."
    ncu_ok_count=0
    for spec in "${NCU_CASES[@]}"; do
        read -r out_file ver party M K N fused_var <<< "$spec"
        ncu_csv="$OUT_DIR/$out_file"
        rm -f "$ncu_csv"
        ncu_err_tmp="$(mktemp)"
        echo "[profile_ncu]   ncu: $out_file (ver=$ver party=$party ${M}x${K}x${N} variant=${fused_var})"
        set +e
        if [[ "$fused_var" == "-" ]]; then
            env -u BEAVER_FUSED_VARIANT ncu --metrics "$NCU_METRICS" \
                --csv --log-file "$ncu_csv" \
                "$BIN" --ver "$ver" --kernel-only --party "$party" \
                --M "$M" --K "$K" --N "$N" \
                --warmup 0 --iters 1 --verify none > /dev/null 2> "$ncu_err_tmp"
        else
            BEAVER_FUSED_VARIANT="$fused_var" ncu --metrics "$NCU_METRICS" \
                --csv --log-file "$ncu_csv" \
                "$BIN" --ver "$ver" --kernel-only --party "$party" \
                --M "$M" --K "$K" --N "$N" \
                --warmup 0 --iters 1 --verify none > /dev/null 2> "$ncu_err_tmp"
        fi
        ncu_rc=$?
        set -e

        has_perm_err=0
        if grep -q "ERR_NVGPUCTRPERM" "$ncu_csv" "$ncu_err_tmp" 2>/dev/null; then
            has_perm_err=1
        fi

        if [[ $ncu_rc -ne 0 || $has_perm_err -eq 1 ]]; then
            err_msg="$(cat "$ncu_csv" "$ncu_err_tmp" 2>/dev/null | grep -E "ERROR|ERR_" | head -n 3 | tr '\n' ' ' || true)"
            if [[ -z "$err_msg" ]]; then
                err_msg="$(head -n 3 "$ncu_csv" "$ncu_err_tmp" 2>/dev/null | tr '\n' ' ' || true)"
            fi
            rm -f "$ncu_csv" "$ncu_err_tmp"
            ncu_err_tmp=""
            if [[ $has_perm_err -eq 1 ]]; then
                NCU_STATUS_NOTE="Unavailable (ERR_NVGPUCTRPERM: GPU performance counter access denied on $(hostname))."
            else
                NCU_STATUS_NOTE="Failed on $out_file (exit=$ncu_rc: $err_msg)."
            fi
            if [[ "$RUN_NCU" == "1" ]]; then
                echo "[profile_ncu] Error: ncu profiling failed ($NCU_STATUS_NOTE)" >&2
                exit 1
            fi
            echo "[profile_ncu] WARNING: $NCU_STATUS_NOTE Continuing without ncu metrics (benchmark CSVs succeeded)." >&2
            break
        fi
        rm -f "$ncu_err_tmp"
        ncu_err_tmp=""

        if ! grep -qE "Metric Name|dram__bytes_read\.sum" "$ncu_csv" 2>/dev/null; then
            err_msg="$(head -n 3 "$ncu_csv" 2>/dev/null | tr '\n' ' ' || true)"
            rm -f "$ncu_csv"
            NCU_STATUS_NOTE="Incomplete ($out_file did not contain CSV metric columns: $err_msg)."
            if [[ "$RUN_NCU" == "1" ]]; then
                echo "[profile_ncu] Error: $NCU_STATUS_NOTE" >&2
                exit 1
            fi
            echo "[profile_ncu] WARNING: $NCU_STATUS_NOTE Continuing without remaining ncu runs." >&2
            break
        fi

        ncu_ok_count=$((ncu_ok_count + 1))
    done

    if [[ -z "$NCU_STATUS_NOTE" ]]; then
        NCU_STATUS_NOTE="Collected $ncu_ok_count ncu profile(s)."
    fi
fi

SUMMARY_MD="$OUT_DIR/summary_comp.md"
python3 - "$OUT_DIR" "$KERNEL_CSV" "$ABLATION_CSV" "$SUMMARY_MD" "$NCU_STATUS_NOTE" "$ABLATION_STATUS_NOTE" << 'PYEOF'
import csv
import datetime
import math
import re
import sys
from collections import defaultdict
from pathlib import Path


def to_float(val, default=math.nan):
    if val is None:
        return default
    s = str(val).strip().replace(",", "")
    if not s or s.lower() in {"nan", "n/a", "none"}:
        return default
    try:
        return float(s)
    except ValueError:
        return default


def unit_to_bytes(val, unit):
    if math.isnan(val):
        return math.nan
    u = (unit or "").strip().lower()
    factors = {
        "": 1.0,
        "b": 1.0,
        "byte": 1.0,
        "bytes": 1.0,
        "kb": 1e3,
        "kbyte": 1e3,
        "kbytes": 1e3,
        "mb": 1e6,
        "mbyte": 1e6,
        "mbytes": 1e6,
        "gb": 1e9,
        "gbyte": 1e9,
        "gbytes": 1e9,
        "tb": 1e12,
        "tbyte": 1e12,
        "tbytes": 1e12,
        "kib": 1024.0,
        "mib": 1024.0 ** 2,
        "gib": 1024.0 ** 3,
        "tib": 1024.0 ** 4,
    }
    return val * factors.get(u, 1.0)


def fmt_bytes(b):
    if math.isnan(b):
        return "-"
    if b >= 1024.0 ** 3:
        return f"{b / (1024.0 ** 3):.2f} GiB"
    if b >= 1024.0 ** 2:
        return f"{b / (1024.0 ** 2):.2f} MiB"
    if b >= 1024.0:
        return f"{b / 1024.0:.2f} KiB"
    return f"{b:.0f} B"


def fmt_num(x, digits=3, suffix=""):
    if x is None or math.isnan(x):
        return "-"
    return f"{x:.{digits}f}{suffix}"


def fmt_ratio(num, den, digits=2):
    if num is None or den is None or math.isnan(num) or math.isnan(den) or den <= 0.0:
        return "-"
    return f"{num / den:.{digits}f}x"


def parse_ncu_csv(path: Path):
    """Parse ncu --csv output in either long (details) or wide (raw) format."""
    try:
        raw_lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return None

    csv_lines = []
    started = False
    for line in raw_lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("=="):
            continue
        if not started:
            # Skip any stray non-CSV preamble lines before the header
            if "," in stripped and (
                "Metric Name" in stripped
                or "dram__bytes_read.sum" in stripped
                or '"ID"' in stripped
                or stripped.startswith("ID,")
            ):
                started = True
            else:
                continue
        csv_lines.append(line)

    if not csv_lines:
        return None

    rows = list(csv.reader(csv_lines))
    if len(rows) < 2:
        return None

    header = [h.strip() for h in rows[0]]
    col_idx = {name: idx for idx, name in enumerate(header)}

    dram_read_total = 0.0
    dram_write_total = 0.0
    has_read = False
    has_write = False
    l2_vals = []
    occ_vals = []
    launches = set()

    if "Metric Name" in col_idx and "Metric Value" in col_idx:
        # Default ncu --csv (--page details) long format
        m_name_i = col_idx["Metric Name"]
        m_val_i = col_idx["Metric Value"]
        m_unit_i = col_idx.get("Metric Unit")
        id_i = col_idx.get("ID")
        kname_i = col_idx.get("Kernel Name")

        for r_idx, row in enumerate(rows[1:]):
            if len(row) <= max(m_name_i, m_val_i):
                continue
            metric = row[m_name_i].strip()
            val = to_float(row[m_val_i])
            unit = row[m_unit_i].strip() if (m_unit_i is not None and m_unit_i < len(row)) else ""
            if math.isnan(val):
                continue

            lid = row[id_i].strip() if (id_i is not None and id_i < len(row)) else str(r_idx)
            kname = row[kname_i].strip() if (kname_i is not None and kname_i < len(row)) else ""
            launches.add((lid, kname))

            if metric == "dram__bytes_read.sum":
                dram_read_total += unit_to_bytes(val, unit)
                has_read = True
            elif metric == "dram__bytes_write.sum":
                dram_write_total += unit_to_bytes(val, unit)
                has_write = True
            elif metric == "lts__t_sector_hit_rate.pct":
                l2_vals.append(val)
            elif metric == "sm__warps_active.avg.pct_of_peak_sustained_active":
                occ_vals.append(val)
    else:
        # Wide format (--page raw --csv)
        target_metrics = (
            "dram__bytes_read.sum",
            "dram__bytes_write.sum",
            "lts__t_sector_hit_rate.pct",
            "sm__warps_active.avg.pct_of_peak_sustained_active",
        )
        if not any(m in col_idx for m in target_metrics):
            return None

        data_rows = rows[1:]
        unit_map = {}
        # Detect optional units row immediately following header
        if data_rows:
            probe = data_rows[0]
            r_col = col_idx.get("dram__bytes_read.sum")
            if r_col is not None and r_col < len(probe) and math.isnan(to_float(probe[r_col])):
                for m in target_metrics:
                    if m in col_idx and col_idx[m] < len(probe):
                        unit_map[m] = probe[col_idx[m]].strip()
                data_rows = data_rows[1:]

        id_i = col_idx.get("ID")
        kname_i = col_idx.get("Kernel Name")
        for r_idx, row in enumerate(data_rows):
            if not any(cell.strip() for cell in row):
                continue
            lid = row[id_i].strip() if (id_i is not None and id_i < len(row)) else str(r_idx)
            kname = row[kname_i].strip() if (kname_i is not None and kname_i < len(row)) else ""
            launches.add((lid, kname))

            if "dram__bytes_read.sum" in col_idx and col_idx["dram__bytes_read.sum"] < len(row):
                v = to_float(row[col_idx["dram__bytes_read.sum"]])
                if not math.isnan(v):
                    dram_read_total += unit_to_bytes(v, unit_map.get("dram__bytes_read.sum", "byte"))
                    has_read = True
            if "dram__bytes_write.sum" in col_idx and col_idx["dram__bytes_write.sum"] < len(row):
                v = to_float(row[col_idx["dram__bytes_write.sum"]])
                if not math.isnan(v):
                    dram_write_total += unit_to_bytes(v, unit_map.get("dram__bytes_write.sum", "byte"))
                    has_write = True
            if "lts__t_sector_hit_rate.pct" in col_idx and col_idx["lts__t_sector_hit_rate.pct"] < len(row):
                v = to_float(row[col_idx["lts__t_sector_hit_rate.pct"]])
                if not math.isnan(v):
                    l2_vals.append(v)
            if "sm__warps_active.avg.pct_of_peak_sustained_active" in col_idx and col_idx["sm__warps_active.avg.pct_of_peak_sustained_active"] < len(row):
                v = to_float(row[col_idx["sm__warps_active.avg.pct_of_peak_sustained_active"]])
                if not math.isnan(v):
                    occ_vals.append(v)

    if not (has_read or has_write or l2_vals or occ_vals):
        return None

    return {
        "launches": len(launches),
        "dram_read_bytes": dram_read_total if has_read else math.nan,
        "dram_write_bytes": dram_write_total if has_write else math.nan,
        "l2_hit_pct": (sum(l2_vals) / len(l2_vals)) if l2_vals else math.nan,
        "sm_occ_pct": (sum(occ_vals) / len(occ_vals)) if occ_vals else math.nan,
    }


WATERFALL_STAGES = [
    ("v0_naive", "1. V0 Naive"),
    ("v1_tiled_unfused", "2. +SMEM Tiling"),
    ("v1_fused_nofactor", "3. +Epilogue Fusion"),
    ("v1_fused_base", "4. +D(B+E) Factoring"),
    ("v1_opt", "5. +DoubleBuffer/Vec128"),
]


def valid_pos(x):
    return x is not None and not math.isnan(x) and x > 0.0


def fmt_mult(x, digits=2):
    if not valid_pos(x):
        return "-"
    return f"{x:.{digits}f}x"


def geomean(vals):
    pos = [v for v in vals if valid_pos(v)]
    if not pos:
        return math.nan
    return math.exp(sum(math.log(v) for v in pos) / len(pos))


def rollup_verified(entries):
    verifies = [entry.get("verified") for entry in entries if entry.get("verified")]
    if not verifies:
        return "-"
    if any(v == "FAIL" for v in verifies):
        return "FAIL"
    if len(set(verifies)) == 1:
        return verifies[0]
    return "/".join(sorted(set(verifies)))


def load_csv_rows(path: Path):
    if not path.exists():
        return []
    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def classify_ncu_filename(filename: str):
    stem = filename[:-4] if filename.endswith(".csv") else filename
    var_m = re.search(
        r"_(v\d+_(?:tiled_unfused|fused_nofactor|fused_base|opt))(?:_|$)", stem
    )
    if var_m:
        ver = var_m.group(1)
    else:
        ver_m = re.search(r"_(v\d+)(?:_|$)", stem)
        ver = ver_m.group(1) if ver_m else "-"
    party = "p1" if "_p1" in stem else "p0"
    shape_m = re.search(r"(\d+x\d+x\d+)", stem)
    if shape_m:
        shape = shape_m.group(1)
    elif "_2048" in stem:
        shape = "2048x2048x2048"
    else:
        shape = stem
    return shape, party, ver


def shape_sort_key(shape: str):
    m = re.fullmatch(r"(\d+)x(\d+)x(\d+)", shape)
    if m:
        return (0, int(m.group(1)), int(m.group(2)), int(m.group(3)), shape)
    return (1, 0, 0, 0, shape)


def ver_sort_key(ver: str):
    order = {
        "v0": 0,
        "v0_naive": 0,
        "v1_tiled_unfused": 1,
        "v1_fused_nofactor": 2,
        "v1_fused_base": 3,
        "v1_opt": 4,
        "v1": 4,
    }
    return (order.get(ver, 5), ver)


def main():
    out_dir = Path(sys.argv[1])
    kernel_csv = Path(sys.argv[2])
    ablation_csv = Path(sys.argv[3])
    summary_md = Path(sys.argv[4])
    ncu_status = sys.argv[5] if len(sys.argv) > 5 else ""
    ablation_status = sys.argv[6] if len(sys.argv) > 6 else ""

    rows = load_csv_rows(kernel_csv)
    ablation_rows = load_csv_rows(ablation_csv)

    shapes = []
    seen_shapes = set()
    table = defaultdict(dict)
    gpu_names = []
    warmup_val = "-"
    iters_val = "-"

    for r in rows:
        shape = (int(r["M"]), int(r["K"]), int(r["N"]))
        if shape not in seen_shapes:
            seen_shapes.add(shape)
            shapes.append(shape)
        mode = r.get("mode", "")
        party = "0" if mode == "kernel_p0" else ("1" if mode == "kernel_p1" else mode)
        ver = r.get("version", "")
        table[shape][(ver, party)] = {
            "median_ms": to_float(r.get("median_ms")),
            "effective_gops": to_float(r.get("effective_gops")),
            "verified": r.get("verified", "-"),
        }
        gname = r.get("gpu_name", "")
        if gname and gname not in gpu_names:
            gpu_names.append(gname)
        warmup_val = r.get("warmup", warmup_val)
        iters_val = r.get("iters", iters_val)

    ablation_shapes = []
    seen_ab_shapes = set()
    ablation_table = defaultdict(dict)
    seen_variants = []
    seen_variant_set = set()

    for r in ablation_rows:
        shape = (int(r["M"]), int(r["K"]), int(r["N"]))
        if shape not in seen_ab_shapes:
            seen_ab_shapes.add(shape)
            ablation_shapes.append(shape)
        var = (r.get("variant") or r.get("version") or "").strip()
        if var and var not in seen_variant_set:
            seen_variant_set.add(var)
            seen_variants.append(var)
        mode = r.get("mode", "")
        party = "0" if mode == "kernel_p0" else ("1" if mode == "kernel_p1" else mode)
        ablation_table[shape][(var, party)] = {
            "median_ms": to_float(r.get("median_ms")),
            "effective_gops": to_float(r.get("effective_gops")),
            "verified": r.get("verified", "-"),
        }
        gname = r.get("gpu_name", "")
        if gname and gname not in gpu_names:
            gpu_names.append(gname)
        if warmup_val == "-":
            warmup_val = r.get("warmup", warmup_val)
        if iters_val == "-":
            iters_val = r.get("iters", iters_val)

    lines = []
    lines.append("# Track A Computation Summary (V0 vs V1, Kernel-Only)")
    lines.append("")
    lines.append(f"- Generated (UTC): `{datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}`")
    lines.append(f"- GPU: `{', '.join(gpu_names) if gpu_names else 'unknown'}`")
    lines.append(f"- Timing config: `warmup={warmup_val}`, `iters={iters_val}`")
    lines.append(f"- Kernel CSV: `{kernel_csv}`")
    lines.append(f"- Ablation CSV: `{ablation_csv}`" + (f" ({ablation_status})" if ablation_status else ""))
    lines.append("")
    lines.append("## 1. Kernel Latency, Speedup & Party Balance (V0 vs V1)")
    lines.append("")

    if not shapes:
        lines.append("_No rows found in kernel CSV._")
    else:
        lines.append(
            "| Shape (M×K×N) | P0 V0 (ms) | P0 V1 (ms) | P0 Speedup | P0 V0 GOPS | P0 V1 GOPS | "
            "P1 V0 (ms) | P1 V1 (ms) | P1 Speedup | P1 V0 GOPS | P1 V1 GOPS | "
            "Party 0/1 (V0) | Party 0/1 (V1) | Verified |"
        )
        lines.append(
            "| :--- | ---: | ---: | ---: | ---: | ---: | "
            "---: | ---: | ---: | ---: | ---: | "
            "---: | ---: | :--- |"
        )
        for M, K, N in shapes:
            d = table[(M, K, N)]
            v0p0 = d.get(("v0", "0"), {})
            v1p0 = d.get(("v1", "0"), {})
            v0p1 = d.get(("v0", "1"), {})
            v1p1 = d.get(("v1", "1"), {})

            v0p0_ms = v0p0.get("median_ms", math.nan)
            v1p0_ms = v1p0.get("median_ms", math.nan)
            v0p1_ms = v0p1.get("median_ms", math.nan)
            v1p1_ms = v1p1.get("median_ms", math.nan)

            v0p0_gops = v0p0.get("effective_gops", math.nan)
            v1p0_gops = v1p0.get("effective_gops", math.nan)
            v0p1_gops = v0p1.get("effective_gops", math.nan)
            v1p1_gops = v1p1.get("effective_gops", math.nan)

            ver_str = rollup_verified((v0p0, v1p0, v0p1, v1p1))

            lines.append(
                f"| {M}x{K}x{N} | "
                f"{fmt_num(v0p0_ms)} | {fmt_num(v1p0_ms)} | {fmt_ratio(v0p0_ms, v1p0_ms)} | "
                f"{fmt_num(v0p0_gops, 1)} | {fmt_num(v1p0_gops, 1)} | "
                f"{fmt_num(v0p1_ms)} | {fmt_num(v1p1_ms)} | {fmt_ratio(v0p1_ms, v1p1_ms)} | "
                f"{fmt_num(v0p1_gops, 1)} | {fmt_num(v1p1_gops, 1)} | "
                f"{fmt_ratio(v0p0_ms, v0p1_ms)} | {fmt_ratio(v1p0_ms, v1p1_ms)} | {ver_str} |"
            )

    lines.append("")
    lines.append("## 2. 5-Stage Compute Optimization Waterfall")
    lines.append("")
    if ablation_status:
        lines.append(f"- Ablation status: {ablation_status}")
        lines.append("")

    if not ablation_shapes:
        lines.append("_No rows found in compute ablation CSV._")
    else:
        stage_label_map = dict(WATERFALL_STAGES)
        known_variants = [v for v, _ in WATERFALL_STAGES]
        extra_variants = [v for v in seen_variants if v not in stage_label_map]
        all_stages = known_variants + extra_variants

        lines.append(
            "| Shape (M×K×N) | Stage | Variant | P0 (ms) | P0 vs V0 | P0 Step | P0 GOPS | "
            "P1 (ms) | P1 vs V0 | P1 Step | P1 GOPS | P0/P1 | Verified |"
        )
        lines.append(
            "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | "
            "---: | ---: | ---: | ---: | ---: | :--- |"
        )

        gm_p0_cum = defaultdict(list)
        gm_p0_step = defaultdict(list)
        gm_p1_cum = defaultdict(list)
        gm_p1_step = defaultdict(list)
        gm_p0_p1 = defaultdict(list)
        present_stages = []
        present_stage_set = set()

        for M, K, N in ablation_shapes:
            sd = ablation_table[(M, K, N)]
            v0_p0_ms = sd.get(("v0_naive", "0"), {}).get("median_ms", math.nan)
            v0_p1_ms = sd.get(("v0_naive", "1"), {}).get("median_ms", math.nan)

            for idx, var in enumerate(all_stages):
                p0_entry = sd.get((var, "0"), {})
                p1_entry = sd.get((var, "1"), {})
                if not p0_entry and not p1_entry:
                    continue

                if var not in present_stage_set:
                    present_stage_set.add(var)
                    present_stages.append(var)

                stage_label = stage_label_map.get(var, var)
                p0_ms = p0_entry.get("median_ms", math.nan)
                p1_ms = p1_entry.get("median_ms", math.nan)
                p0_gops = p0_entry.get("effective_gops", math.nan)
                p1_gops = p1_entry.get("effective_gops", math.nan)

                p0_cum_val = (v0_p0_ms / p0_ms) if (valid_pos(v0_p0_ms) and valid_pos(p0_ms)) else math.nan
                p1_cum_val = (v0_p1_ms / p1_ms) if (valid_pos(v0_p1_ms) and valid_pos(p1_ms)) else math.nan

                if idx == 0:
                    p0_step_val = math.nan
                    p1_step_val = math.nan
                else:
                    prev_var = all_stages[idx - 1]
                    prev_p0_ms = sd.get((prev_var, "0"), {}).get("median_ms", math.nan)
                    prev_p1_ms = sd.get((prev_var, "1"), {}).get("median_ms", math.nan)
                    p0_step_val = (prev_p0_ms / p0_ms) if (valid_pos(prev_p0_ms) and valid_pos(p0_ms)) else math.nan
                    p1_step_val = (prev_p1_ms / p1_ms) if (valid_pos(prev_p1_ms) and valid_pos(p1_ms)) else math.nan

                p0_p1_val = (p0_ms / p1_ms) if (valid_pos(p0_ms) and valid_pos(p1_ms)) else math.nan

                if valid_pos(p0_cum_val):
                    gm_p0_cum[var].append(p0_cum_val)
                if valid_pos(p0_step_val):
                    gm_p0_step[var].append(p0_step_val)
                if valid_pos(p1_cum_val):
                    gm_p1_cum[var].append(p1_cum_val)
                if valid_pos(p1_step_val):
                    gm_p1_step[var].append(p1_step_val)
                if valid_pos(p0_p1_val):
                    gm_p0_p1[var].append(p0_p1_val)

                ver_str = rollup_verified((p0_entry, p1_entry))
                lines.append(
                    f"| {M}x{K}x{N} | {stage_label} | `{var}` | "
                    f"{fmt_num(p0_ms)} | {fmt_mult(p0_cum_val)} | {fmt_mult(p0_step_val)} | {fmt_num(p0_gops, 1)} | "
                    f"{fmt_num(p1_ms)} | {fmt_mult(p1_cum_val)} | {fmt_mult(p1_step_val)} | {fmt_num(p1_gops, 1)} | "
                    f"{fmt_mult(p0_p1_val)} | {ver_str} |"
                )

        if present_stages:
            lines.append("")
            lines.append(f"### Waterfall Geomean Across {len(ablation_shapes)} Shapes")
            lines.append("")
            lines.append("| Stage | Variant | P0 vs V0 | P0 Step | P1 vs V0 | P1 Step | P0/P1 |")
            lines.append("| :--- | :--- | ---: | ---: | ---: | ---: | ---: |")
            for var in all_stages:
                if var not in present_stage_set:
                    continue
                stage_label = stage_label_map.get(var, var)
                lines.append(
                    f"| {stage_label} | `{var}` | "
                    f"{fmt_mult(geomean(gm_p0_cum[var]))} | {fmt_mult(geomean(gm_p0_step[var]))} | "
                    f"{fmt_mult(geomean(gm_p1_cum[var]))} | {fmt_mult(geomean(gm_p1_step[var]))} | "
                    f"{fmt_mult(geomean(gm_p0_p1[var]))} |"
                )

    lines.append("")
    lines.append("## 3. Nsight Compute (`ncu`) Hardware Metrics")
    lines.append("")
    if ncu_status:
        lines.append(f"- NCU status: {ncu_status}")
        lines.append("")

    ncu_entries = []
    skipped_files = []
    for p in sorted(out_dir.glob("ncu_*.csv")):
        parsed = parse_ncu_csv(p)
        if parsed is None:
            skipped_files.append(p.name)
            continue
        shape, party, ver = classify_ncu_filename(p.name)
        ncu_entries.append((p.name, shape, party, ver, parsed))

    ncu_entries.sort(key=lambda item: (shape_sort_key(item[1]), item[2], ver_sort_key(item[3]), item[0]))

    if skipped_files:
        lines.append(f"- Ignored non-CSV/incomplete NCU files: `{', '.join(skipped_files)}`")
        lines.append("")

    if not ncu_entries:
        lines.append("_No valid `ncu_*.csv` metrics found._")
    else:
        lines.append(
            "| File | Shape | Party | Ver | Launches | DRAM Read | DRAM Write | Total DRAM | L2 Hit Rate | SM Occupancy |"
        )
        lines.append(
            "| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |"
        )
        grouped = defaultdict(dict)
        for fname, shape, party, ver, m in ncu_entries:
            r_b = m["dram_read_bytes"]
            w_b = m["dram_write_bytes"]
            tot_b = (r_b + w_b) if (not math.isnan(r_b) and not math.isnan(w_b)) else math.nan
            lines.append(
                f"| `{fname}` | {shape} | {party} | {ver} | {m['launches']} | "
                f"{fmt_bytes(r_b)} | {fmt_bytes(w_b)} | {fmt_bytes(tot_b)} | "
                f"{fmt_num(m['l2_hit_pct'], 2, '%')} | {fmt_num(m['sm_occ_pct'], 2, '%')} |"
            )
            grouped[(shape, party)][ver] = (r_b, w_b, tot_b, m["l2_hit_pct"], m["sm_occ_pct"])

        paired = []
        three_way = []
        for (shape, party), vmap in grouped.items():
            v1_key = "v1" if "v1" in vmap else ("v1_opt" if "v1_opt" in vmap else None)
            if "v0" in vmap and v1_key is not None:
                paired.append(((shape, party), vmap["v0"][2], vmap[v1_key][2]))
            if "v1_tiled_unfused" in vmap and ("v0" in vmap or v1_key is not None):
                v0_tot = vmap["v0"][2] if "v0" in vmap else math.nan
                tiled_tot = vmap["v1_tiled_unfused"][2]
                v1_tot = vmap[v1_key][2] if v1_key is not None else math.nan
                three_way.append(((shape, party), v0_tot, tiled_tot, v1_tot))

        if paired:
            lines.append("")
            lines.append("### V0 vs V1 DRAM Traffic Comparison")
            lines.append("")
            lines.append("| Shape | Party | V0 DRAM Total | V1 DRAM Total | DRAM Traffic Reduction (V0/V1) |")
            lines.append("| :--- | :--- | ---: | ---: | ---: |")
            for (shape, party), v0_tot, v1_tot in paired:
                lines.append(
                    f"| {shape} | {party} | {fmt_bytes(v0_tot)} | {fmt_bytes(v1_tot)} | {fmt_ratio(v0_tot, v1_tot)} |"
                )

        if three_way:
            lines.append("")
            lines.append("### V0 Naive vs Unfused Tiled vs Fused V1 DRAM Traffic Contrast")
            lines.append("")
            lines.append(
                "| Shape | Party | V0 Naive DRAM | V1 Tiled-Unfused DRAM | V1 Fused DRAM | "
                "Tiling Reduction (V0/Tiled) | Fusion Reduction (Tiled/Fused) | Total Reduction (V0/Fused) |"
            )
            lines.append("| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |")
            for (shape, party), v0_tot, tiled_tot, v1_tot in three_way:
                lines.append(
                    f"| {shape} | {party} | {fmt_bytes(v0_tot)} | {fmt_bytes(tiled_tot)} | {fmt_bytes(v1_tot)} | "
                    f"{fmt_ratio(v0_tot, tiled_tot)} | {fmt_ratio(tiled_tot, v1_tot)} | {fmt_ratio(v0_tot, v1_tot)} |"
                )

    content = "\n".join(lines) + "\n"
    summary_md.write_text(content, encoding="utf-8")
    print("")
    print(content, end="")


if __name__ == "__main__":
    main()
PYEOF

echo "[profile_ncu] Done! Summary written to $SUMMARY_MD"
