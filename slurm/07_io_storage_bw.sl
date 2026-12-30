#!/bin/bash
#SBATCH --job-name=hrb_io_storage
#SBATCH --partition=demoq
#SBATCH --account=marwan
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=00:45:00
#SBATCH --output=/home/%u/logs/%x_%j.out
#SBATCH --error=/home/%u/logs/%x_%j.err

set -euo pipefail

module purge
module load shared slurm
module load foss/2025a
module load CMake 2>/dev/null || true

REPO_DIR="$HOME/src/hetero-roofline-bench"
BUILD_DIR="$REPO_DIR/build_io"
OUT_CSV="$REPO_DIR/results/io_storage_bw.csv"

SIZE_MIB=2048        # 2 GiB for large-block tests
SMALL_SIZE_MIB=256   # 256 MiB for 64 KiB blocks (each block is a synchronous round trip)
REPS=3
META_FILES=1000
CASE_TIMEOUT=600     # seconds; a slow shared tier must not kill the whole job

# Storage tiers under test (one job-private directory per tier)
declare -A TIERS=(
    [local]="/local/$USER/hrb_io_$SLURM_JOB_ID"
    [scratch]="/scratch/users/$USER/hrb_io_$SLURM_JOB_ID"
    [data]="/data/$USER/hrb_io_$SLURM_JOB_ID"
)
TIER_ORDER=(local scratch data)

cleanup() {
    for t in "${TIER_ORDER[@]}"; do rm -rf "${TIERS[$t]}"; done
}
trap cleanup EXIT INT TERM

mkdir -p "$REPO_DIR/results"
for t in "${TIER_ORDER[@]}"; do mkdir -p "${TIERS[$t]}"; done

NODE=$(hostname)
GIT_SHA=$(git -C "$REPO_DIR" rev-parse --short HEAD 2>/dev/null || echo "unknown")

echo "=== Node: $NODE | Git: $GIT_SHA | Date: $(date) ==="
df -hT /local /scratch/users /data

cmake -S "$REPO_DIR" -B "$BUILD_DIR" -DCMAKE_BUILD_TYPE=Release
cmake --build "$BUILD_DIR" --target storage_bw -j 4

echo "timestamp,git_sha,node,tier,fs_type,test,block_bytes,streams,total_bytes,direct_io,reps,best_sec,median_sec,best_gbs,median_gbs,ops_per_sec" > "$OUT_CSV"

run_case() {
    local tier="$1"; shift
    local dir="${TIERS[$tier]}"
    local fs ts
    fs=$(stat -f -c %T "$dir")
    ts=$(date -u +"%Y-%m-%dT%H:%M:%SZ")
    timeout "$CASE_TIMEOUT" "$BUILD_DIR/storage_bw" --dir "$dir" --reps "$REPS" --csv "$@" | while IFS= read -r line; do
        echo "${ts},${GIT_SHA},${NODE},${tier},${fs},${line}" >> "$OUT_CSV"
        echo "[${tier}] ${line}"
    done || echo "[${tier}] SKIPPED (timeout ${CASE_TIMEOUT}s or error): $*"
    rm -f "$dir"/hrb_io_stream*.dat
}

for tier in "${TIER_ORDER[@]}"; do
    echo "--- Tier: $tier (${TIERS[$tier]}) ---"

    # 1. Single-stream sequential bandwidth vs. block size
    run_case "$tier" --size-mib "$SMALL_SIZE_MIB" --block-kib 64 --streams 1
    for bk in 1024 16384; do
        run_case "$tier" --size-mib "$SIZE_MIB" --block-kib "$bk" --streams 1
    done

    # 2. Multi-stream aggregate bandwidth (8 parallel writers/readers, 16 MiB blocks)
    run_case "$tier" --size-mib "$SIZE_MIB" --block-kib 16384 --streams 8

    # 3. Metadata throughput (create / stat / unlink)
    run_case "$tier" --meta-files "$META_FILES"
done

echo "=== Saved results to $OUT_CSV ==="
