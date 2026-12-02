#!/usr/bin/env bash
#SBATCH --job-name=beaver-trackb
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=8
#SBATCH --time=00:35:00
#SBATCH --output=slurm-trackb-%j.out
#
# Track B (V2 Communication & Fine-Grained Pipeline) strict verification,
# topology capture, Nsight Systems (nsys) NVTX timeline profiling,
# chunk-size sensitivity sweep, and controlled V2 ablations.
#
# Strictness:
#   - Never swallows failures in memcheck, nsys export, or Python analysis.
#   - Verifies zero FAIL rows across all generated CSVs.
#   - Set REQUIRE_SANITIZER=0 or REQUIRE_NSYS=0 only on dev machines lacking tools.
#
# Usage:
#   MODE=quick bash scripts/profile_nsys.sh   # Fast check: build + topo + tests + memcheck + nsys
#   bash scripts/profile_nsys.sh              # Full Track B suite + P=1..32 sweep + V2 ablations

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

# Auto-load CUDA module on HPC clusters (e.g., Nano5) if nvcc is not yet in PATH
if ! command -v nvcc >/dev/null 2>&1; then
    [[ -f /etc/profile.d/modules.sh ]] && source /etc/profile.d/modules.sh
    if command -v module >/dev/null 2>&1; then
        module load cuda/12.4 || true
    fi
fi

ARCH="${ARCH:-sm_90}"
BIN="${BIN:-./build/beaver_bench}"
OUT_DIR="${OUT_DIR:-results/comm}"
MODE="${MODE:-full}"                  # quick | sweep | full
WARMUP="${WARMUP:-3}"
ITERS="${ITERS:-10}"
VERIFY="${VERIFY:-sample}"
REQUIRE_SANITIZER="${REQUIRE_SANITIZER:-1}"
REQUIRE_NSYS="${REQUIRE_NSYS:-1}"

mkdir -p "$OUT_DIR"

check_csv_no_fail() {
    local csv_file="$1"
    if [[ ! -s "$csv_file" ]]; then
        echo "[ERROR] Expected non-empty CSV: $csv_file" >&2
        exit 1
    fi
    if grep -q ",FAIL$" "$csv_file"; then
        echo "[ERROR] Verification FAIL detected in $csv_file!" >&2
        grep ",FAIL$" "$csv_file" >&2
        exit 1
    fi
}

echo "[trackB] 1/6: Building binary (ARCH=$ARCH)..."
make ARCH="$ARCH"

if [[ "$MODE" != "sweep" ]]; then
echo "[trackB] 2/6: Capturing GPU topology & environment -> $OUT_DIR/topo.txt"
{
    echo "=== Date (UTC) ==="
    date -u
    echo "=== Hostname ==="
    hostname
    echo "=== NVCC ==="
    nvcc --version
    echo "=== GPU List ==="
    nvidia-smi -L
    echo "=== GPU Topology (nvidia-smi topo -m) ==="
    nvidia-smi topo -m
} | tee "$OUT_DIR/topo.txt"

echo "[trackB] 3/6: Running bit-exact self-test + explicit (axis x comm x colpack) checks..."
"$BIN" --self-test

# Explicit verification across Row / Col / Auto and P2P / Host / Delay + ColPack 0/1
for axis in row col auto; do
    for comm in p2p host; do
        "$BIN" --ver v2 --M 37 --K 97 --N 139 --chunks 5 --axis "$axis" --comm "$comm" \
            --warmup 1 --iters 2 --verify full > /dev/null
    done
done
BEAVER_COL_PACK=0 "$BIN" --ver v2 --M 37 --K 97 --N 139 --chunks 5 --axis col --comm p2p \
    --warmup 1 --iters 2 --verify full > /dev/null
BEAVER_COL_PACK=0 "$BIN" --ver v2 --M 37 --K 97 --N 139 --chunks 5 --axis col --comm host \
    --warmup 1 --iters 2 --verify full > /dev/null
"$BIN" --ver v2 --M 128 --K 1024 --N 2048 --chunks 8 --axis auto \
    --comm delay --bw-gbps 25 --latency-us 20 --warmup 1 --iters 2 --verify sample > /dev/null
echo "[trackB] All explicit correctness checks PASSED."

if command -v compute-sanitizer >/dev/null 2>&1; then
    echo "[trackB] 4/6: Running compute-sanitizer --tool memcheck (Row, Col-Packed, Col-2D, Host)..."
    compute-sanitizer --tool memcheck --error-exitcode 1 \
        "$BIN" --ver v2 --M 131 --K 97 --N 137 --chunks 7 --axis row --comm p2p --warmup 0 --iters 1 --verify full
    compute-sanitizer --tool memcheck --error-exitcode 1 \
        "$BIN" --ver v2 --M 37 --K 97 --N 139 --chunks 5 --axis col --comm p2p --warmup 0 --iters 1 --verify full
    BEAVER_COL_PACK=0 compute-sanitizer --tool memcheck --error-exitcode 1 \
        "$BIN" --ver v2 --M 37 --K 97 --N 139 --chunks 5 --axis col --comm p2p --warmup 0 --iters 1 --verify full
    compute-sanitizer --tool memcheck --error-exitcode 1 \
        "$BIN" --ver v2 --M 37 --K 97 --N 139 --chunks 5 --axis col --comm host --warmup 0 --iters 1 --verify full
    echo "[trackB] compute-sanitizer memcheck PASSED (0 errors)."
else
    if [[ "$REQUIRE_SANITIZER" == "1" ]]; then
        echo "[ERROR] compute-sanitizer not found (set REQUIRE_SANITIZER=0 to bypass)." >&2
        exit 1
    fi
    echo "[trackB] WARNING: compute-sanitizer skipped (REQUIRE_SANITIZER=0)."
fi

if command -v nsys >/dev/null 2>&1; then
    echo "[trackB] 5/6: Capturing Nsight Systems (nsys) timelines with NVTX boundaries (Fig. 2)..."
    nsys profile -o "$OUT_DIR/nsys_v0_seq" --trace=cuda,nvtx --force-overwrite=true \
        "$BIN" --ver v0 --M 2048 --K 2048 --N 2048 \
        --comm delay --bw-gbps 25 --latency-us 20 --warmup 2 --iters 3 --verify none

    nsys profile -o "$OUT_DIR/nsys_v2_pipe" --trace=cuda,nvtx --force-overwrite=true \
        "$BIN" --ver v2 --M 2048 --K 2048 --N 2048 --chunks 8 \
        --comm delay --bw-gbps 25 --latency-us 20 --warmup 2 --iters 3 --verify none

    nsys profile -o "$OUT_DIR/nsys_v2_p2p" --trace=cuda,nvtx --force-overwrite=true \
        "$BIN" --ver v2 --M 128 --K 4096 --N 4096 --chunks 8 \
        --comm p2p --warmup 2 --iters 3 --verify none

    for tag in nsys_v0_seq nsys_v2_pipe nsys_v2_p2p; do
        nsys stats --force-export=true --report cuda_gpu_kern_sum,cuda_gpu_mem_time_sum \
            "$OUT_DIR/${tag}.nsys-rep" > "$OUT_DIR/${tag}_stats.txt"
        nsys export --type=sqlite --force-overwrite=true \
            -o "$OUT_DIR/${tag}.sqlite" "$OUT_DIR/${tag}.nsys-rep"
    done

    python3 scripts/parse_nsys_overlap.py \
        --v0-sqlite "$OUT_DIR/nsys_v0_seq.sqlite" \
        --v2-sqlite "$OUT_DIR/nsys_v2_pipe.sqlite" \
        --p2p-sqlite "$OUT_DIR/nsys_v2_p2p.sqlite" \
        --out-dir "$OUT_DIR"
else
    if [[ "$REQUIRE_NSYS" == "1" ]]; then
        echo "[ERROR] nsys not found (set REQUIRE_NSYS=0 to bypass)." >&2
        exit 1
    fi
    echo "[trackB] WARNING: nsys skipped (REQUIRE_NSYS=0)."
fi
fi

if [[ "$MODE" == "quick" ]]; then
    echo "[trackB] MODE=quick PASSED! Run full mode for chunk sweep & V2 ablations."
    exit 0
fi

echo "[trackB] 6/6: Running V0 baseline, V2 chunk sweep (P=1..32), and V2 ablations..."
V0_CSV="$OUT_DIR/v0_baseline.csv"
CHUNK_CSV="$OUT_DIR/chunk_sweep_v2.csv"
AXIS_CSV="$OUT_DIR/ablation_axis.csv"
PACK_CSV="$OUT_DIR/ablation_colpack.csv"
PRIO_CSV="$OUT_DIR/ablation_prio.csv"
rm -f "$V0_CSV" "$CHUNK_CSV" "$AXIS_CSV" "$PACK_CSV" "$PRIO_CSV"

COMM_SPECS=(
    "p2p 0 0"
    "host 0 0"
    "delay 100 20"
    "delay 25 20"
)
SHAPES=(
    "2048 2048 2048"
    "4096 4096 4096"
    "128 4096 4096"
    "512 4096 4096"
)
CHUNK_COUNTS=(1 2 4 8 16 32)

for comm_spec in "${COMM_SPECS[@]}"; do
    read -r COMM BW LAT <<< "$comm_spec"
    for shape in "${SHAPES[@]}"; do
        read -r M K N <<< "$shape"

        "$BIN" --ver v0 --M "$M" --K "$K" --N "$N" --chunks 1 \
            --comm "$COMM" --bw-gbps "$BW" --latency-us "$LAT" --axis auto \
            --warmup "$WARMUP" --iters "$ITERS" --verify "$VERIFY" \
            --no-header --csv "$V0_CSV" > /dev/null

        for P in "${CHUNK_COUNTS[@]}"; do
            "$BIN" --ver v2 --M "$M" --K "$K" --N "$N" --chunks "$P" \
                --comm "$COMM" --bw-gbps "$BW" --latency-us "$LAT" --axis auto \
                --warmup "$WARMUP" --iters "$ITERS" --verify "$VERIFY" \
                --no-header --csv "$CHUNK_CSV" > /dev/null
        done
    done
done

# Controlled Ablation A: Row vs Col vs Auto on skinny shapes (M < N)
for comm_spec in "p2p 0 0" "host 0 0" "delay 25 20"; do
    read -r COMM BW LAT <<< "$comm_spec"
    for shape in "128 4096 4096" "512 4096 4096"; do
        read -r M K N <<< "$shape"
        for axis in row col auto; do
            "$BIN" --ver v2 --M "$M" --K "$K" --N "$N" --chunks 8 \
                --comm "$COMM" --bw-gbps "$BW" --latency-us "$LAT" --axis "$axis" \
                --warmup "$WARMUP" --iters "$ITERS" --verify "$VERIFY" \
                --no-header --csv "$AXIS_CSV" > /dev/null
        done
    done
done

# Controlled Ablation B: Packed 1D (BEAVER_COL_PACK=1) vs Strided 2D (BEAVER_COL_PACK=0)
echo "col_pack,mode,version,M,K,N,chunks,comm_mode,bw_gbps,latency_us,axis,single_gpu_sim,p2p_enabled,gpu_name,warmup,iters,median_ms,mean_ms,min_ms,max_ms,mask_ms,comm_ms,comp_ms,effective_gops,verified" > "$PACK_CSV"
for comm_spec in "p2p 0 0" "host 0 0" "delay 25 20"; do
    read -r COMM BW LAT <<< "$comm_spec"
    for shape in "128 4096 4096" "512 4096 4096"; do
        read -r M K N <<< "$shape"
        for pack in 0 1; do
            row="$(BEAVER_COL_PACK="$pack" "$BIN" --ver v2 --M "$M" --K "$K" --N "$N" --chunks 8 \
                --comm "$COMM" --bw-gbps "$BW" --latency-us "$LAT" --axis col \
                --warmup "$WARMUP" --iters "$ITERS" --verify "$VERIFY" --no-header)"
            echo "${pack},${row}" >> "$PACK_CSV"
        done
    done
done

# Controlled Ablation C: Default vs High-Priority comm_stream
echo "high_prio,mode,version,M,K,N,chunks,comm_mode,bw_gbps,latency_us,axis,single_gpu_sim,p2p_enabled,gpu_name,warmup,iters,median_ms,mean_ms,min_ms,max_ms,mask_ms,comm_ms,comp_ms,effective_gops,verified" > "$PRIO_CSV"
for comm_spec in "p2p 0 0" "delay 25 20"; do
    read -r COMM BW LAT <<< "$comm_spec"
    for prio in 0 1; do
        row="$(BEAVER_HIGH_PRIO_COMM="$prio" "$BIN" --ver v2 --M 2048 --K 2048 --N 2048 --chunks 8 \
            --comm "$COMM" --bw-gbps "$BW" --latency-us "$LAT" --axis auto \
            --warmup "$WARMUP" --iters "$ITERS" --verify "$VERIFY" --no-header)"
        echo "${prio},${row}" >> "$PRIO_CSV"
    done
done

check_csv_no_fail "$V0_CSV"
check_csv_no_fail "$CHUNK_CSV"
check_csv_no_fail "$AXIS_CSV"
check_csv_no_fail "$PACK_CSV"
check_csv_no_fail "$PRIO_CSV"

if python3 -c "import numpy" 2>/dev/null; then
    echo "[trackB] Running out-of-sample analytical chunk cost model validation..."
    python3 scripts/fit_chunk_model.py \
        --chunk-csv "$CHUNK_CSV" \
        --baseline-csv "$V0_CSV" \
        --out-dir "$OUT_DIR"
else
    echo "[trackB] numpy not installed on compute node; run fit_chunk_model.py locally on the generated CSVs."
fi

echo "[trackB] ALL CHECKS & BENCHMARKS PASSED! Outputs in $OUT_DIR/"
