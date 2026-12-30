#!/bin/bash
#SBATCH --job-name=hrb_gpu_v100s
#SBATCH --partition=gpu-testq
#SBATCH --account=gpu_users
#SBATCH --qos=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:v100s:1
#SBATCH --time=00:10:00
#SBATCH --output=/home/%u/logs/%x_%j.out
#SBATCH --error=/home/%u/logs/%x_%j.err

set -euo pipefail

module purge
module load shared slurm
module load CUDA/11.4.1

REPO_DIR="$HOME/src/hetero-roofline-bench"
BUILD_DIR="$REPO_DIR/build_gpu_v100s"
OUT_CSV="$REPO_DIR/results/gpu_stream_v100s.csv"

mkdir -p "$BUILD_DIR" "$REPO_DIR/results"

NODE=$(hostname)
GIT_SHA=$(git -C "$REPO_DIR" rev-parse --short HEAD 2>/dev/null || echo "unknown")
NVCC_VER=$(nvcc --version | awk '/release/ {print $5,$6}' | tr -d ',')

echo "=== Node: $NODE | NVCC: $NVCC_VER | Git: $GIT_SHA | Date: $(date) ==="
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv

nvcc -O3 -std=c++17 \
  -gencode arch=compute_60,code=sm_60 \
  -gencode arch=compute_70,code=sm_70 \
  "$REPO_DIR/src/gpu/stream_cuda.cu" -o "$BUILD_DIR/stream_cuda"

echo "timestamp,git_sha,node,nvcc_version,gpu_model,sm_arch,sm_count,peak_bw_gbs,N,bytes_total,block_size,iters,best_sec,median_sec,bandwidth_gbs,eff_pct,gflops,checksum" > "$OUT_CSV"

run_case() {
    local n="$1"
    local blk="$2"
    local ts metrics
    ts=$(date -u +"%Y-%m-%dT%H:%M:%SZ")
    metrics=$("$BUILD_DIR/stream_cuda" "$n" 30 "$blk" --csv)
    echo "${ts},${GIT_SHA},${NODE},\"${NVCC_VER}\",${metrics}" >> "$OUT_CSV"
    echo "[N=${n} block=${blk}] -> ${metrics}"
}

# 1. Working-set scaling (L2 cache -> full HBM2 streaming, up to 3.07 GB)
for n in 1000000 4000000 16000000 64000000 128000000 256000000; do
    run_case "$n" 256
done

# 2. Block-size sweep at 128M (3.07 GB, matches CPU STREAM size)
for blk in 128 512; do
    run_case 128000000 "$blk"
done

echo "=== Saved results to $OUT_CSV ==="
