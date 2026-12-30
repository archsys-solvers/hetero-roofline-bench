#!/bin/bash
#SBATCH --job-name=hrb_mpi_pingpong
#SBATCH --partition=demoq
#SBATCH --account=marwan
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=2
#SBATCH --cpus-per-task=1
#SBATCH --time=00:10:00
#SBATCH --output=/home/%u/logs/%x_%j.out
#SBATCH --error=/home/%u/logs/%x_%j.err

set -euo pipefail

module purge
module load shared slurm
module load foss/2025a
module load CMake 2>/dev/null || true

REPO_DIR="$HOME/src/hetero-roofline-bench"
BUILD_DIR="$REPO_DIR/build_mpi"
OUT_CSV="$REPO_DIR/results/mpi_pingpong.csv"

mkdir -p "$REPO_DIR/results"

GIT_SHA=$(git -C "$REPO_DIR" rev-parse --short HEAD 2>/dev/null || echo "unknown")
MPI_STACK=$(mpirun --version | head -n 1)
COMPILER=$(g++ --version | head -n 1)

echo "=== Nodes: $SLURM_JOB_NODELIST | MPI: $MPI_STACK | Git: $GIT_SHA | Date: $(date) ==="

# Build on the compute node so -march=native matches the target CPU
cmake -S "$REPO_DIR" -B "$BUILD_DIR" -DCMAKE_BUILD_TYPE=Release
cmake --build "$BUILD_DIR" --target mpi_pingpong -j 4

echo "timestamp,git_sha,mpi_stack,compiler,placement,rank0_host,rank1_host,msg_bytes,iters,latency_us,bandwidth_gbs" > "$OUT_CSV"

run_sweep() {
    local placement="$1"
    local map_opt="$2"
    local ts
    ts=$(date -u +"%Y-%m-%dT%H:%M:%SZ")

    echo "--- Running placement=${placement} (${map_opt}) ---"
    mpirun -np 2 --map-by "$map_opt" --bind-to core "$BUILD_DIR/mpi_pingpong" --csv | while IFS= read -r line; do
        echo "${ts},${GIT_SHA},\"${MPI_STACK}\",\"${COMPILER}\",${placement},${line}" >> "$OUT_CSV"
        echo "[${placement}] ${line}"
    done
}

# 1. Intra-node (shared memory on 1 node)
run_sweep "intra_node" "ppr:2:node"

# 2. Inter-node (across 2 nodes over 100G Omni-Path RDMA)
run_sweep "inter_node" "ppr:1:node"

echo "=== Saved results to $OUT_CSV ==="
