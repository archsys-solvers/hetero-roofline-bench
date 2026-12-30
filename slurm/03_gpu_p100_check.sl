#!/bin/bash
#SBATCH --job-name=archsys_p100
#SBATCH --partition=gpu-testq
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:p100:1
#SBATCH --time=00:10:00
#SBATCH --output=/home/%u/logs/%x_%j.out
#SBATCH --error=/home/%u/logs/%x_%j.err

echo "GPU Node: $(hostname)"
nvidia-smi
