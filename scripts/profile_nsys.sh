#!/usr/bin/env bash
#SBATCH --job-name=beaver-trackb
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=8
#SBATCH --time=00:25:00
#SBATCH --output=slurm-trackb-%j.out
#
# Track B (Communication & Fine-Grained Pipeline) verification, topology capture,
# Nsight Systems (nsys) timeline profiling, and chunk-size sensitivity sweep.
#
# Usage:
#   # Quick verification + topo + nsys (minimal SU):
#   MODE=quick bash scripts/profile_nsys.sh
#
#   # Full Track B suite (topo + tests + memcheck + nsys + V0 baseline + P=1..32 sweep):
#   bash scripts/profile_nsys.sh
#
#   # Or submit on Nano5:
#   sbatch --account=<YOUR_PROJECT_ID> --partition=<PARTITION> scripts/profile_nsys.sh

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

ARCH="${ARCH:-sm_90}"
BIN="${BIN:-./build/beaver_bench}"
OUT_DIR="${OUT_DIR:-results/comm}"
MODE="${MODE:-full}"        # quick | full
WARMUP="${WARMUP:-3}"
ITERS="${ITERS:-10}"
VERIFY="${VERIFY:-sample}"

mkdir -p "$OUT_DIR"

echo "[trackB] Building binary (ARCH=$ARCH)..."
make ARCH="$ARCH"

echo "[trackB] 1/5: Capturing GPU topology & environment -> $OUT_DIR/topo.txt"
{
    echo "=== Date (UTC) ==="
    date -u
    echo "=== Hostname ==="
    hostname
    echo "=== NVCC ==="
    nvcc --version || true
    echo "=== GPU List ==="
    nvidia-smi -L || true
    echo "=== GPU Topology (nvidia-smi topo -m) ==="
    nvidia-smi topo -m || true
} | tee "$OUT_DIR/topo.txt"

echo "[trackB] 2/5: Running bit-exact self-test + explicit axis/mode checks..."
"$BIN" --self-test
"$BIN" --ver v2 --M 32  --K 256  --N 512  --chunks 4 --axis col  --comm p2p   --warmup 1 --iters 2 --verify full
"$BIN" --ver v2 --M 32  --K 256  --N 512  --chunks 4 --axis col  --comm host  --warmup 1 --iters 2 --verify full
"$BIN" --ver v2 --M 128 --K 1024 --N 2048 --chunks 8 --axis auto --comm delay --bw-gbps 25 --latency-us 20 --warmup 1 --iters 2 --verify sample

if command -v compute-sanitizer >/dev/null 2>&1; then
    echo "[trackB] 3/5: Running compute-sanitizer --tool memcheck (Row & Col, P2P & Host)..."
    compute-sanitizer --tool memcheck --error-exitcode 1 \
        "$BIN" --ver v2 --M 131 --K 97 --N 137 --chunks 7 --axis row --comm p2p --warmup 0 --iters 1 --verify full
    compute-sanitizer --tool memcheck --error-exitcode 1 \
        "$BIN" --ver v2 --M 37 --K 97 --N 139 --chunks 5 --axis col --comm p2p --warmup 0 --iters 1 --verify full
    compute-sanitizer --tool memcheck --error-exitcode 1 \
        "$BIN" --ver v2 --M 37 --K 97 --N 139 --chunks 5 --axis col --comm host --warmup 0 --iters 1 --verify full
else
    echo "[trackB] 3/5: compute-sanitizer not found in PATH; skipping memcheck."
fi

if command -v nsys >/dev/null 2>&1; then
    echo "[trackB] 4/5: Capturing Nsight Systems (nsys) timelines (Fig. 2)..."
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
        nsys stats --report cuda_gpu_kern_sum,cuda_gpu_mem_time_sum \
            "$OUT_DIR/${tag}.nsys-rep" > "$OUT_DIR/${tag}_stats.txt" 2>&1 || true
        nsys export --type=sqlite --force-overwrite=true \
            -o "$OUT_DIR/${tag}.sqlite" "$OUT_DIR/${tag}.nsys-rep" || true
    done

    if command -v python3 >/dev/null 2>&1 && [[ -f scripts/parse_nsys_overlap.py ]]; then
        echo "[trackB] Computing exact Comm-Compute Overlap % & generating Fig. 2..."
        python3 scripts/parse_nsys_overlap.py \
            --v0-sqlite "$OUT_DIR/nsys_v0_seq.sqlite" \
            --v2-sqlite "$OUT_DIR/nsys_v2_pipe.sqlite" \
            --p2p-sqlite "$OUT_DIR/nsys_v2_p2p.sqlite" \
            --out-dir "$OUT_DIR" || true
    fi
else
    echo "[trackB] 4/5: nsys not found in PATH; skipping Nsight Systems capture."
fi

if [[ "$MODE" == "quick" ]]; then
    echo "[trackB] MODE=quick finished. Skipping full chunk sweep."
    exit 0
fi

echo "[trackB] 5/5: Running V0 baseline + V2 chunk sensitivity sweep (P=1..32)..."
V0_CSV="$OUT_DIR/v0_baseline.csv"
CHUNK_CSV="$OUT_DIR/chunk_sweep_v2.csv"
rm -f "$V0_CSV" "$CHUNK_CSV"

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

        # Matching V0 baseline (gives sequential mask_ms, comm_ms, comp_ms for model fitting)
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

if command -v python3 >/dev/null 2>&1 && [[ -f scripts/fit_chunk_model.py ]]; then
    echo "[trackB] Running analytical chunk cost model fitter..."
    python3 scripts/fit_chunk_model.py \
        --chunk-csv "$CHUNK_CSV" \
        --baseline-csv "$V0_CSV" \
        --out-dir "$OUT_DIR" || true
fi

echo "[trackB] Done! Artifacts saved under $OUT_DIR/"
