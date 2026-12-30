# hetero-roofline-bench

Small C++/MPI/CUDA microbenchmark suite for measuring real hardware ceilings (memory bandwidth, interconnect latency/bandwidth, and FP64 throughput) across heterogeneous HPC nodes.

Built to establish clean Roofline baselines before tuning actual solvers, with outputs designed to plug into [cpu-gpu-portability-analyzer](https://github.com/archsys-solvers/cpu-gpu-portability-analyzer).

## Layout

```text
src/
  cpu/    # OpenMP NUMA-aware memory bandwidth (STREAM Triad)
  mpi/    # Multi-node RDMA latency & collective scaling (WIP)
  gpu/    # CUDA FP64 HBM2 bandwidth & peak throughput (WIP)
  io/     # Storage tier throughput (WIP)
slurm/    # Ready-to-run Slurm batch scripts
results/  # Raw benchmark logs / CSVs
```

## Build

Requires a C++17 compiler, OpenMP, and CMake 3.16+.

```bash
module load foss/2025a
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

## Run

Local quick test:

```bash
OMP_NUM_THREADS=4 OMP_PLACES=cores OMP_PROC_BIND=spread ./build/stream_triad
```

On Slurm (48-core dual-socket compute node):

```bash
sbatch slurm/01_cpu_stream_numa.sl
```

## Target Hardware

Tested on the HPC-MARWAN cluster (CNRST, Morocco):
- Dual-socket Intel Xeon compute nodes (48 physical cores, 192 GB RAM, 100G Intel Omni-Path)
- NVIDIA Tesla V100S (32 GB HBM2) & Tesla P100 (16 GB HBM2)

## Acknowledgments

Benchmarks are developed and run on the HPC-MARWAN cluster provided by CNRST, Morocco.
