#!/bin/bash
#SBATCH --job-name=hrb_cpu_stream
#SBATCH --partition=demoq
#SBATCH --account=marwan
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=48
#SBATCH --time=00:10:00
#SBATCH --output=/home/%u/logs/%x_%j.out
#SBATCH --error=/home/%u/logs/%x_%j.err

set -euo pipefail

module purge
module load foss/2025a
module load CMake 2>/dev/null || true

REPO_DIR="$HOME/src/hetero-roofline-bench"
BUILD_DIR="$REPO_DIR/build_cpu"
OUT_CSV="$REPO_DIR/results/cpu_stream_numa.csv"

mkdir -p "$REPO_DIR/results"

NODE=$(hostname)
CPU_MODEL=$(lscpu | awk -F: '/Model name:/ {gsub(/^[ \t]+/, "", $2); print $2; exit}')
COMPILER=$(g++ --version | head -n 1)
FLAGS="-O3 -march=native -fopenmp"
GIT_SHA=$(git -C "$REPO_DIR" rev-parse --short HEAD 2>/dev/null || echo "unknown")

echo "=== Node: $NODE | CPU: $CPU_MODEL | Git: $GIT_SHA | Date: $(date) ==="
lscpu | grep -E "Model name:|Socket\(s\):|Core\(s\) per socket:|NUMA"

# Build on the compute node so -march=native targets the exact compute CPU
cmake -S "$REPO_DIR" -B "$BUILD_DIR" -DCMAKE_BUILD_TYPE=Release
cmake --build "$BUILD_DIR" -j 4

# Fresh CSV header for reproducible figures
echo "timestamp,git_sha,node,cpu_model,compiler,flags,kernel,omp_bind,N,bytes_total,threads,first_touch,iters,best_sec,median_sec,bandwidth_gbs,gflops,checksum" > "$OUT_CSV"

N=128000000
ITERS=30

run_case() {
    local threads="$1"
    local bind="$2"
    local extra_flag="${3:-}"
    local ts metrics

    ts=$(date -u +"%Y-%m-%dT%H:%M:%SZ")
    export OMP_NUM_THREADS="$threads"
    export OMP_PLACES=cores
    export OMP_PROC_BIND="$bind"

    if [ -n "$extra_flag" ]; then
        metrics=$("$BUILD_DIR/stream_triad" "$N" "$ITERS" "$extra_flag" --csv)
    else
        metrics=$("$BUILD_DIR/stream_triad" "$N" "$ITERS" --csv)
    fi

    echo "${ts},${GIT_SHA},${NODE},\"${CPU_MODEL}\",\"${COMPILER}\",\"${FLAGS}\",stream_triad,${bind},${metrics}" >> "$OUT_CSV"
    echo "[threads=${threads} bind=${bind} ${extra_flag:-parallel-init}] -> ${metrics}"
}

# 1. Thread scaling with parallel first-touch + spread across sockets
for t in 1 2 4 8 12 24 36 48; do
    run_case "$t" "spread"
done

# 2. Compare close vs spread (especially dramatic at 24 threads: 1 socket vs 2 sockets!)
for t in 12 24 48; do
    run_case "$t" "close"
done

# 3. Demonstrate NUMA first-touch penalty (serial init traps all pages on Socket 0)
for t in 24 48; do
    run_case "$t" "spread" "--serial-init"
done

echo "=== Saved results to $OUT_CSV ==="
