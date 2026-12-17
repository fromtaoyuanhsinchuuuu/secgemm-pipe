#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

usage() {
    echo "Usage: $0 [all|v0|v1|v2|v3]"
    echo "Defaults: M=2048 K=2048 N=2048 COMM=p2p CHUNKS=8 BW_GBPS=0 LATENCY_US=0"
    echo "          WARMUP=3 ITERS=10 VERIFY=sample SEED=42"
}

if (( $# > 1 )); then usage >&2; exit 2; fi
case "${1:-all}" in
    all) versions=(v0 v1 v2 v3) ;;
    v[0-3]) versions=("$1") ;;
    -h|--help) usage; exit 0 ;;
    *) usage >&2; exit 2 ;;
esac

if [[ ! -x ./build/beaver_bench ]]; then
    ./scripts/build.sh >&2
fi

# Keep the inputs, transport and timing protocol identical across variants.
header=()
for version in "${versions[@]}"; do
    chunks=1
    if [[ "$version" == v2 || "$version" == v3 ]]; then
        chunks="${CHUNKS:-8}"
    fi
    ./build/beaver_bench --ver "$version" --chunks "$chunks" --axis auto \
        --M "${M:-2048}" --K "${K:-2048}" --N "${N:-2048}" \
        --comm "${COMM:-p2p}" --bw-gbps "${BW_GBPS:-0}" --latency-us "${LATENCY_US:-0}" \
        --warmup "${WARMUP:-3}" --iters "${ITERS:-10}" \
        --verify "${VERIFY:-sample}" --seed "${SEED:-42}" "${header[@]}"
    header=(--no-header)
done
