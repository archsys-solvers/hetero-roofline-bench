#!/bin/bash
#SBATCH --job-name=hrb_stencil_96c
#SBATCH --partition=demoq
#SBATCH --account=marwan
#SBATCH --qos=mpi
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=48
#SBATCH --cpus-per-task=1
#SBATCH --time=00:15:00
#SBATCH --output=/home/%u/logs/%x_%j.out
#SBATCH --error=/home/%u/logs/%x_%j.err

set -euo pipefail

module purge
module load shared slurm
module load foss/2025a
module load CMake 2>/dev/null || true

REPO_DIR="$HOME/src/hetero-roofline-bench"
BUILD_DIR="$REPO_DIR/build_stencil_mpi"
OUT_CSV="$REPO_DIR/results/stencil3d_mpi_96c.csv"

mkdir -p "$REPO_DIR/results"

GIT_SHA=$(git -C "$REPO_DIR" rev-parse --short HEAD 2>/dev/null || echo "unknown")
MPI_STACK=$(mpirun --version | head -n 1)
COMPILER=$(g++ --version | head -n 1)

echo "=== Nodes: $SLURM_JOB_NODELIST | MPI: $MPI_STACK | Git: $GIT_SHA | Date: $(date) ==="

cmake -S "$REPO_DIR" -B "$BUILD_DIR" -DCMAKE_BUILD_TYPE=Release
cmake --build "$BUILD_DIR" --target stencil3d_mpi -j 4

echo "timestamp,git_sha,mpi_stack,compiler,config_label,halo,nodes,ranks,threads,total_cores,nx,ny,nz,stride_x,steps,ty,elapsed_sec,comm_sec,comm_pct,gcells_s,gflops,eff_bw_gbs,l2_err" > "$OUT_CSV"

run_case() {
    local label="$1" np="$2" threads="$3" map_opt="$4" bind_opt="$5" halo="$6" nx="$7" ny="$8" nz="$9" steps="${10}"
    local ts line
    ts=$(date -u +"%Y-%m-%dT%H:%M:%SZ")

    export OMP_NUM_THREADS="$threads"
    export OMP_PLACES=cores
    export OMP_PROC_BIND=close

    line=$(mpirun -np "$np" --map-by "$map_opt" --bind-to "$bind_opt" \
        -x OMP_NUM_THREADS -x OMP_PLACES -x OMP_PROC_BIND \
        "$BUILD_DIR/stencil3d_mpi" \
        --nx "$nx" --ny "$ny" --nz "$nz" --steps "$steps" --halo "$halo" --ty 8 --csv)

    echo "${ts},${GIT_SHA},\"${MPI_STACK}\",\"${COMPILER}\",\"${label}\",${line}" >> "$OUT_CSV"
    echo "[${label} | ${halo} | ${nx}x${ny}x${nz}] -> ${line}"
}

# =============================================================================
# 1. Strong Scaling on 512^3 (2.15 GB): 1 Node (48c) vs. 2 Nodes (96c)
#    Compare Flat MPI vs. Hybrid MPI+OpenMP AND Blocking vs. Non-Blocking Overlap
# =============================================================================
echo "--- Strong Scaling: 512x512x512 (2.15 GB, 30 steps) ---"
# 1 Node (48 cores on node 0)
run_case "1n_1r_x_48t"  1  48 "ppr:1:node"        "none" "overlap"  512 512 512 30
run_case "1n_2r_x_24t"  2  24 "ppr:1:numa:PE=24"  "core" "blocking" 512 512 512 30
run_case "1n_2r_x_24t"  2  24 "ppr:1:numa:PE=24"  "core" "overlap"  512 512 512 30
run_case "1n_48r_x_1t" 48   1 "ppr:48:node"       "core" "blocking" 512 512 512 30
run_case "1n_48r_x_1t" 48   1 "ppr:48:node"       "core" "overlap"  512 512 512 30

# 2 Nodes (96 physical cores across data31 + node30 over 100G Omni-Path)
run_case "2n_2r_x_48t"  2  48 "ppr:1:node"        "none" "blocking" 512 512 512 30
run_case "2n_2r_x_48t"  2  48 "ppr:1:node"        "none" "overlap"  512 512 512 30
run_case "2n_4r_x_24t"  4  24 "ppr:1:numa:PE=24"  "core" "blocking" 512 512 512 30
run_case "2n_4r_x_24t"  4  24 "ppr:1:numa:PE=24"  "core" "overlap"  512 512 512 30
run_case "2n_8r_x_12t"  8  12 "ppr:2:numa:PE=12"  "core" "overlap"  512 512 512 30
run_case "2n_96r_x_1t" 96   1 "ppr:48:node"       "core" "blocking" 512 512 512 30
run_case "2n_96r_x_1t" 96   1 "ppr:48:node"       "core" "overlap"  512 512 512 30

# =============================================================================
# 2. Weak Scaling / Large 2-Node Grid: 512x512x1024 (4.30 GB) on 96 cores
#    (Same work per node as 512^3 on 1 node -> tests ideal 2x aggregate throughput!)
# =============================================================================
echo "--- Weak Scaling: 512x512x1024 (4.30 GB, 25 steps) on 96 cores ---"
run_case "2n_2r_x_48t_weak"  2 48 "ppr:1:node"       "none" "overlap"  512 512 1024 25
run_case "2n_4r_x_24t_weak"  4 24 "ppr:1:numa:PE=24" "core" "blocking" 512 512 1024 25
run_case "2n_4r_x_24t_weak"  4 24 "ppr:1:numa:PE=24" "core" "overlap"  512 512 1024 25
run_case "2n_96r_x_1t_weak" 96  1 "ppr:48:node"      "core" "blocking" 512 512 1024 25
run_case "2n_96r_x_1t_weak" 96  1 "ppr:48:node"      "core" "overlap"  512 512 1024 25

echo "=== Saved results to $OUT_CSV ==="
