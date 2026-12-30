#!/bin/bash
#SBATCH --job-name=hrb_mpi_allreduce
#SBATCH --partition=demoq
#SBATCH --account=marwan
#SBATCH --qos=mpi
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=48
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
BUILD_DIR="$REPO_DIR/build_mpi_allreduce"
OUT_CSV="$REPO_DIR/results/mpi_allreduce.csv"

mkdir -p "$REPO_DIR/results"

GIT_SHA=$(git -C "$REPO_DIR" rev-parse --short HEAD 2>/dev/null || echo "unknown")
MPI_STACK=$(mpirun --version | head -n 1)
COMPILER=$(g++ --version | head -n 1)

echo "=== Nodes: $SLURM_JOB_NODELIST | MPI: $MPI_STACK | Git: $GIT_SHA | Date: $(date) ==="

cmake -S "$REPO_DIR" -B "$BUILD_DIR" -DCMAKE_BUILD_TYPE=Release
cmake --build "$BUILD_DIR" --target mpi_allreduce -j 4

echo "timestamp,git_sha,mpi_stack,compiler,placement,ranks,nodes,msg_bytes,iters,latency_us,bus_bw_gbs,checksum" > "$OUT_CSV"

run_case() {
    local placement="$1"
    local np="$2"
    local map_opt="$3"
    local ts
    ts=$(date -u +"%Y-%m-%dT%H:%M:%SZ")

    echo "--- Running placement=${placement} np=${np} (${map_opt}) ---"
    mpirun -np "$np" --map-by "$map_opt" --bind-to core "$BUILD_DIR/mpi_allreduce" --csv | while IFS= read -r line; do
        echo "${ts},${GIT_SHA},\"${MPI_STACK}\",\"${COMPILER}\",${placement},${line}" >> "$OUT_CSV"
        echo "[${placement} np=${np}] ${line}"
    done
}

# 1. Single-node intra-node scaling (2 -> 48 cores on node 0)
for np in 2 4 8 16 24 48; do
    run_case "intra_node" "$np" "ppr:${np}:node"
done

# 2. Multi-node 100G Omni-Path scaling (2 -> 96 physical cores across 2 nodes)
for np in 2 4 8 16 32 48 64 96; do
    per_node=$((np / 2))
    run_case "inter_node" "$np" "ppr:${per_node}:node"
done

echo "=== Saved results to $OUT_CSV ==="

# 3. End-to-end wall-time comparison across rank counts using hyperfine (inside compute nodes)
HYPERFINE="$HOME/.local/bin/hyperfine"
if [ -x "$HYPERFINE" ]; then
    echo "=== Running hyperfine end-to-end scaling sweep (2 nodes) ==="
    "$HYPERFINE" \
        --warmup 1 \
        --runs 3 \
        --export-markdown "$REPO_DIR/results/mpi_allreduce_hyperfine.md" \
        --export-json "$REPO_DIR/results/mpi_allreduce_hyperfine.json" \
        -n "2 ranks (1/node)"  "mpirun -np 2  --map-by ppr:1:node  --bind-to core $BUILD_DIR/mpi_allreduce --csv >/dev/null" \
        -n "8 ranks (4/node)"  "mpirun -np 8  --map-by ppr:4:node  --bind-to core $BUILD_DIR/mpi_allreduce --csv >/dev/null" \
        -n "24 ranks (12/node)" "mpirun -np 24 --map-by ppr:12:node --bind-to core $BUILD_DIR/mpi_allreduce --csv >/dev/null" \
        -n "48 ranks (24/node)" "mpirun -np 48 --map-by ppr:24:node --bind-to core $BUILD_DIR/mpi_allreduce --csv >/dev/null" \
        -n "96 ranks (48/node)" "mpirun -np 96 --map-by ppr:48:node --bind-to core $BUILD_DIR/mpi_allreduce --csv >/dev/null"
    echo "=== Saved hyperfine summary to results/mpi_allreduce_hyperfine.{md,json} ==="
fi
