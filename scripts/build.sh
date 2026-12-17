#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

if ! command -v "${NVCC:-nvcc}" >/dev/null; then
    echo "CUDA compiler not found. Load the CUDA toolkit or set NVCC to the nvcc path." >&2
    exit 1
fi

# The object names do not encode ARCH. Rebuild when switching GPUs or toolkits.
exec make -B ARCH="${ARCH:-native}" all
