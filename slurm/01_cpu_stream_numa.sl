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

export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export OMP_PLACES=cores
export OMP_PROC_BIND=spread

echo "=== Node: $(hostname) | Threads: $OMP_NUM_THREADS | Date: $(date) ==="
lscpu | grep -E "Model name:|Socket\(s\):|Core\(s\) per socket:|NUMA"

# Build on the compute node so -march=native matches the exact compute CPU
cmake -S "$REPO_DIR" -B "$BUILD_DIR" -DCMAKE_BUILD_TYPE=Release
cmake --build "$BUILD_DIR" -j 4

"$BUILD_DIR/stream_triad" 128000000 40
