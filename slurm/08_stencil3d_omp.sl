#!/bin/bash
#SBATCH --job-name=hrb_stencil_omp
#SBATCH --partition=demoq
#SBATCH --account=marwan
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=48
#SBATCH --time=00:15:00
#SBATCH --output=/home/%u/logs/%x_%j.out
#SBATCH --error=/home/%u/logs/%x_%j.err

set -euo pipefail

module purge
module load shared slurm
module load foss/2025a
module load CMake 2>/dev/null || true

REPO_DIR="$HOME/src/hetero-roofline-bench"
BUILD_DIR="$REPO_DIR/build_stencil_omp"
OUT_CSV="$REPO_DIR/results/stencil3d_omp.csv"

mkdir -p "$REPO_DIR/results"

NODE=$(hostname)
CPU_MODEL=$(lscpu | awk -F: '/Model name:/ {gsub(/^[ \t]+/, "", $2); print $2; exit}')
COMPILER=$(g++ --version | head -n 1)
GIT_SHA=$(git -C "$REPO_DIR" rev-parse --short HEAD 2>/dev/null || echo "unknown")

echo "=== Node: $NODE | CPU: $CPU_MODEL | Git: $GIT_SHA | Date: $(date) ==="

cmake -S "$REPO_DIR" -B "$BUILD_DIR" -DCMAKE_BUILD_TYPE=Release
cmake --build "$BUILD_DIR" --target stencil3d_omp -j 4

echo "timestamp,git_sha,node,cpu_model,compiler,omp_bind,kernel,nx,ny,nz,bytes_alloc,steps,threads,ty,elapsed_sec,gcells_s,gflops,eff_bw_gbs,l2_err" > "$OUT_CSV"

export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export OMP_PLACES=cores
export OMP_PROC_BIND=close

run_case() {
    local kernel="$1" n="$2" steps="$3" ty="$4"
    local ts metrics
    ts=$(date -u +"%Y-%m-%dT%H:%M:%SZ")
    metrics=$("$BUILD_DIR/stencil3d_omp" --n "$n" --steps "$steps" --kernel "$kernel" --ty "$ty" --csv)
    echo "${ts},${GIT_SHA},${NODE},\"${CPU_MODEL}\",\"${COMPILER}\",close,${metrics}" >> "$OUT_CSV"
    echo "[${kernel} N=${n} ty=${ty}] -> ${metrics}"
}

# Sweep from L3-resident (128^3 = 33 MB) up to DRAM-bound (512^3 = 2.15 GB)
for n in 128 256 384 512; do
    steps=40
    [ "$n" -ge 384 ] && steps=25
    run_case "naive" "$n" "$steps" 16
    run_case "tiled" "$n" "$steps" 16
done

# Compare Y-tile sizes on the large 512^3 DRAM-bound grid
for ty in 8 32; do
    run_case "tiled" 512 25 "$ty"
done

echo "=== Saved results to $OUT_CSV ==="
