#!/bin/bash
#SBATCH --job-name=archsys_stream
#SBATCH --partition=defq
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=48
#SBATCH --time=00:10:00
#SBATCH --output=/home/%u/logs/%x_%j.out
#SBATCH --error=/home/%u/logs/%x_%j.err

module purge
module load foss/2025a

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export OMP_PLACES=cores
export OMP_PROC_BIND=spread

echo "Node: $(hostname) | Cores: $OMP_NUM_THREADS"
lscpu | grep -E "Model name:|Socket\(s\):|Core\(s\) per socket:|NUMA"

g++ -std=c++17 -O3 -march=native -fopenmp ~/src/archsys-bench/src/stream_triad.cpp -o ~/src/archsys-bench/stream_triad
~/src/archsys-bench/stream_triad 128000000 40
