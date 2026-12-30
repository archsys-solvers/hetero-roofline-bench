#!/bin/bash
#SBATCH --job-name=hrb_cpu_roofline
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
module load shared slurm
module load foss/2025a
module load CMake 2>/dev/null || true

REPO_DIR="$HOME/src/hetero-roofline-bench"
BUILD_DIR="$REPO_DIR/build_cpu_roofline"
OUT_CSV="$REPO_DIR/results/cpu_fp64_roofline.csv"

mkdir -p "$REPO_DIR/results"

NODE=$(hostname)
CPU_MODEL=$(lscpu | awk -F: '/Model name:/ {gsub(/^[ \t]+/, "", $2); print $2; exit}')
COMPILER=$(g++ --version | head -n 1)
FLAGS="-O3 -march=native -mprefer-vector-width=512 -fopenmp"
GIT_SHA=$(git -C "$REPO_DIR" rev-parse --short HEAD 2>/dev/null || echo "unknown")

echo "=== Node: $NODE | CPU: $CPU_MODEL | Git: $GIT_SHA | Date: $(date) ==="

# Build on compute node so -march=native emits native AVX-512 FMA instructions
cmake -S "$REPO_DIR" -B "$BUILD_DIR" -DCMAKE_BUILD_TYPE=Release
cmake --build "$BUILD_DIR" --target fp64_roofline -j 4

echo "timestamp,git_sha,node,cpu_model,compiler,flags,omp_bind,regime,N,fma_per_elem,oi_flop_per_byte,threads,iters,best_sec,median_sec,gflops,bandwidth_gbs,checksum" > "$OUT_CSV"

export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export OMP_PLACES=cores
export OMP_PROC_BIND=close

TS=$(date -u +"%Y-%m-%dT%H:%M:%SZ")

"$BUILD_DIR/fp64_roofline" 64000000 12 --csv | while IFS= read -r line; do
    echo "${TS},${GIT_SHA},${NODE},\"${CPU_MODEL}\",\"${COMPILER}\",\"${FLAGS}\",close,${line}" >> "$OUT_CSV"
    echo "[48t close] ${line}"
done

echo "=== Saved results to $OUT_CSV ==="
