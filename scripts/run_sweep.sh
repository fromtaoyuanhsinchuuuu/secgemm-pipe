#!/usr/bin/env bash
#SBATCH --job-name=beaver-sweep
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=8
#SBATCH --time=00:45:00
#SBATCH --output=slurm-beaver-sweep-%j.out
# NOTE: On Nano5, add your partition / account flags before submitting, e.g.:
#   sbatch --account=<YOUR_PROJECT_ID> --partition=<PARTITION> scripts/run_sweep.sh
# You can also run locally: bash scripts/run_sweep.sh

set -euo pipefail

if [[ -n "${SLURM_SUBMIT_DIR:-}" && -f "${SLURM_SUBMIT_DIR}/Makefile" ]]; then
    ROOT_DIR="$SLURM_SUBMIT_DIR"
else
    ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
fi
cd "$ROOT_DIR"

if ! command -v nvcc >/dev/null 2>&1; then
    [[ -f /etc/profile.d/modules.sh ]] && source /etc/profile.d/modules.sh
    if command -v module >/dev/null 2>&1; then
        module load cuda/12.4 || true
    fi
fi

ARCH="${ARCH:-native}"
BIN="${BIN:-./build/beaver_bench}"
OUT_DIR="${OUT_DIR:-results}"
WARMUP="${WARMUP:-3}"
ITERS="${ITERS:-10}"
VERIFY="${VERIFY:-sample}"

mkdir -p "$OUT_DIR"

if [[ ! -x "$BIN" ]]; then
    echo "[run_sweep] Binary not found at $BIN; building (ARCH=$ARCH)..."
    make ARCH="$ARCH"
fi

echo "[run_sweep] Capturing GPU topology & software environment..."
{
    echo "=== Date ==="
    date -u
    echo "=== Hostname ==="
    hostname
    echo "=== NVCC ==="
    nvcc --version || true
    echo "=== GPU List ==="
    nvidia-smi -L || true
    echo "=== GPU Topology (nvidia-smi topo -m) ==="
    nvidia-smi topo -m || true
} > "$OUT_DIR/topo.txt"

echo "[run_sweep] Running bit-exact self-test first..."
"$BIN" --self-test

# ----------------------------------------------------------------------------
# 1. Single-GPU Kernel-Only V0 vs V1 (Table 1)
# ----------------------------------------------------------------------------
KERNEL_CSV="$OUT_DIR/kernel_only.csv"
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

echo "[run_sweep] 1/3: Single-GPU kernel-only (V0 vs V1)..."
for shape in "${SHAPES[@]}"; do
    read -r M K N <<< "$shape"
    for ver in v0 v1; do
        for party in 0 1; do
            "$BIN" --ver "$ver" --kernel-only --party "$party" \
                --M "$M" --K "$K" --N "$N" \
                --warmup "$WARMUP" --iters "$ITERS" \
                --verify "$VERIFY" --no-header --csv "$KERNEL_CSV" > /dev/null
        done
    done
done

# ----------------------------------------------------------------------------
# 2. 2x2 Ablation Study: V0 / V1 / V2 / V3 across comm environments (Fig. 1)
# ----------------------------------------------------------------------------
ABLATION_CSV="$OUT_DIR/ablation.csv"
rm -f "$ABLATION_CSV"

# Default chunk count for V2/V3 in ablation (override via ABLATION_CHUNKS=8)
ABLATION_CHUNKS="${ABLATION_CHUNKS:-8}"

# Comm environments: "mode bw_gbps latency_us"
COMM_MODES=(
    "p2p 0 0"
    "host 0 0"
    "delay 100 20"
    "delay 25 20"
    "delay 10 50"
)

echo "[run_sweep] 2/3: 2x2 Ablation (V0..V3 across Square & Skinny shapes)..."
for comm_spec in "${COMM_MODES[@]}"; do
    read -r COMM BW LAT <<< "$comm_spec"
    for shape in "${SHAPES[@]}"; do
        read -r M K N <<< "$shape"
        for ver in v0 v1 v2 v3; do
            P=1
            if [[ "$ver" == "v2" || "$ver" == "v3" ]]; then
                P="$ABLATION_CHUNKS"
            fi
            "$BIN" --ver "$ver" --M "$M" --K "$K" --N "$N" \
                --chunks "$P" --comm "$COMM" --bw-gbps "$BW" --latency-us "$LAT" \
                --axis auto --warmup "$WARMUP" --iters "$ITERS" \
                --verify "$VERIFY" --no-header --csv "$ABLATION_CSV" > /dev/null
        done
    done
done

# ----------------------------------------------------------------------------
# 3. Chunk-Size Sensitivity Sweep: P in {1, 2, 4, 8, 16, 32} (Fig. 4)
# ----------------------------------------------------------------------------
CHUNK_CSV="$OUT_DIR/chunk_sensitivity.csv"
rm -f "$CHUNK_CSV"

CHUNK_SHAPES=(
    "2048 2048 2048"
    "4096 4096 4096"
    "128 4096 4096"
    "512 4096 4096"
)
CHUNK_COMMS=(
    "p2p 0 0"
    "host 0 0"
    "delay 25 20"
    "delay 100 20"
)
CHUNK_COUNTS=(1 2 4 8 16 32)

echo "[run_sweep] 3/3: Chunk-size sensitivity sweep (P = 1..32)..."
for comm_spec in "${CHUNK_COMMS[@]}"; do
    read -r COMM BW LAT <<< "$comm_spec"
    for shape in "${CHUNK_SHAPES[@]}"; do
        read -r M K N <<< "$shape"
        for ver in v2 v3; do
            for P in "${CHUNK_COUNTS[@]}"; do
                "$BIN" --ver "$ver" --M "$M" --K "$K" --N "$N" \
                    --chunks "$P" --comm "$COMM" --bw-gbps "$BW" --latency-us "$LAT" \
                    --axis auto --warmup "$WARMUP" --iters "$ITERS" \
                    --verify "$VERIFY" --no-header --csv "$CHUNK_CSV" > /dev/null
            done
        done
    done
done

echo "[run_sweep] Done! CSV outputs written to:"
echo "  - $OUT_DIR/topo.txt"
echo "  - $KERNEL_CSV"
echo "  - $ABLATION_CSV"
echo "  - $CHUNK_CSV"
