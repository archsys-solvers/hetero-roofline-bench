# hetero-roofline-bench

[![CI](https://github.com/archsys-solvers/hetero-roofline-bench/actions/workflows/ci.yml/badge.svg)](https://github.com/archsys-solvers/hetero-roofline-bench/actions/workflows/ci.yml)
[![Version](https://img.shields.io/github/v/tag/archsys-solvers/hetero-roofline-bench?label=version&color=1d4e63)](https://github.com/archsys-solvers/hetero-roofline-bench/tags)
[![License: MIT](https://img.shields.io/github/license/archsys-solvers/hetero-roofline-bench?color=3a8d8c)](LICENSE)
![C++17](https://img.shields.io/badge/C%2B%2B-17-00599C?logo=cplusplus&logoColor=white)
![MPI + OpenMP](https://img.shields.io/badge/parallel-MPI%20%2B%20OpenMP-dd8a3e)
![Slurm](https://img.shields.io/badge/scheduler-Slurm-b4472f)
[![Last commit](https://img.shields.io/github/last-commit/archsys-solvers/hetero-roofline-bench?color=8a8f98)](https://github.com/archsys-solvers/hetero-roofline-bench/commits/main)

A small set of C++ benchmarks I use to measure what an HPC cluster can actually do: memory bandwidth, network latency and bandwidth, FP64 compute, and storage speed.

Built to establish clean Roofline baselines before tuning actual solvers, with CSV outputs designed to plug into [cpu-gpu-portability-analyzer](https://github.com/archsys-solvers/cpu-gpu-portability-analyzer).

All results below come from two dual-socket Intel Xeon Gold 6240R nodes (48 cores each) connected with 100 Gbps Intel Omni-Path. Every figure is generated from the CSV file listed under it.

## Layout

```text
src/        benchmark sources (cpu, mpi, gpu, io, solvers)
slurm/      job scripts
scripts/    plotting scripts
results/    CSV data and figures
```

## Results

### Network: Allreduce

![MPI Allreduce](results/figures/mpi_allreduce.png)

The heatmaps show all 112 runs (14 rank counts by 8 message sizes). An 8-byte Allreduce over all 96 cores takes 7.2 us. Large reductions suffer when many ranks share one network card: at 16 MiB the bandwidth drops from 3.30 GB/s with 2 ranks to 0.47 GB/s with 96 ranks. Repeated runs stay within about 2% of each other.

Data: [mpi_allreduce.csv](results/mpi_allreduce.csv), [mpi_allreduce_hyperfine.json](results/mpi_allreduce_hyperfine.json)

### FP64 roofline

![FP64 roofline](results/figures/cpu_fp64_roofline.png)

The 48 cores reach 3.64 TFLOP/s with AVX-512 FMA (this needs `-mprefer-vector-width=512`, GCC uses 256-bit vectors by default). The ridge point is around 27 FLOP/byte, so stencils, sparse matrix work and most iterative solvers are limited by memory bandwidth on this machine, not by compute.

Data: [cpu_fp64_roofline.csv](results/cpu_fp64_roofline.csv)

### Memory bandwidth

![Memory bandwidth](results/figures/cpu_stream_numa.png)

STREAM Triad peaks at 159.6 GB/s with only 24 threads when they are bound with `OMP_PROC_BIND=close`. On these nodes the cores are numbered even/odd across the two sockets, so `spread` with 24 threads puts everything on one socket and stops at about 82 GB/s. Initializing the arrays from a single thread is even worse: all memory pages end up on socket 0 and 48 threads drop to 65 GB/s.

Data: [cpu_stream_numa.csv](results/cpu_stream_numa.csv)

### Network: ping-pong

![MPI ping-pong](results/figures/mpi_pingpong.png)

Small messages take 0.16 us inside a node and 1.01 us between nodes. Between nodes the bandwidth reaches 11.98 GB/s, which is about 96% of the 100 Gbps line rate. For very large messages (32 MiB) the network actually beats shared memory, because the copy inside one node no longer fits in cache.

Data: [mpi_pingpong.csv](results/mpi_pingpong.csv)

### Storage

![Storage tiers](results/figures/io_storage_bw.png)

`/scratch` (BeeGFS) is the fastest for big files, about 3.2 GB/s write. The node-local disk `/local` is by far the best for many small files (131k file creations per second). The shared `/data` NFS was slow during the test (a few MB/s to about 80 MB/s), so it is better used for keeping results than for running jobs.

Data: [io_storage_bw.csv](results/io_storage_bw.csv)

### 3D heat equation solver

![3D stencil solver](results/figures/stencil3d_mpi_96c.png)

A 7-point heat equation solver, checked against the exact solution. On two nodes, one MPI rank per socket with 24 OpenMP threads each (`4 x 24`) gives 15 GCell/s. That is 1.5x faster than plain MPI with 96 ranks, which loses about a third of its time to communication. Overlapping the halo exchange with computation brings the communication share from 14% down to 9%, and the 2-node run reaches 93% of ideal weak scaling.

Data: [stencil3d_omp.csv](results/stencil3d_omp.csv), [stencil3d_mpi_96c.csv](results/stencil3d_mpi_96c.csv)

### Extra views

![Statistical views](results/figures/hpc_statistical_explorer.png)

The same data shown as a scatter plot, a bubble chart, a boxplot and a histogram.

Data: [stencil3d_mpi_96c.csv](results/stencil3d_mpi_96c.csv), [mpi_allreduce.csv](results/mpi_allreduce.csv), [mpi_allreduce_hyperfine.json](results/mpi_allreduce_hyperfine.json)

## Build

You need a C++17 compiler, OpenMP, MPI and CMake 3.16 or newer.

```bash
module load foss/2025a
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

## Run

```bash
sbatch slurm/01_cpu_stream_numa.sl      # memory bandwidth
sbatch slurm/02_mpi_pingpong_opa.sl     # ping-pong
sbatch slurm/05_cpu_fp64_roofline.sl    # roofline
sbatch slurm/06_mpi_allreduce_scale.sl  # allreduce
sbatch slurm/07_io_storage_bw.sl        # storage
sbatch slurm/08_stencil3d_omp.sl        # solver, one node
sbatch slurm/09_stencil3d_mpi_96c.sl    # solver, two nodes
```

Redraw all figures from the CSV files:

```bash
pip install -r requirements.txt   # or: module load Anaconda3/2024.02-1
python scripts/plot_all.py
```

The GPU benchmark (`src/gpu`) is written for the Tesla P100 and V100S but has not been run yet.

## License

MIT, see [LICENSE](LICENSE).
