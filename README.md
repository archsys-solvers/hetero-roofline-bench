# hetero-roofline-bench

Small C++/MPI/CUDA microbenchmark suite for measuring real hardware ceilings (memory bandwidth, interconnect latency/bandwidth, and FP64 throughput) across heterogeneous HPC nodes.

Built to establish clean Roofline baselines before tuning actual solvers, with CSV outputs designed to plug into [cpu-gpu-portability-analyzer](https://github.com/archsys-solvers/cpu-gpu-portability-analyzer).

## Layout

```text
src/
  cpu/      # OpenMP NUMA-aware memory bandwidth (STREAM Triad)
  mpi/      # Multi-node RDMA latency & collective scaling (WIP)
  gpu/      # CUDA FP64 HBM2 bandwidth & peak throughput (WIP)
  io/       # Storage tier throughput (WIP)
slurm/      # Slurm batch scripts
scripts/    # Plotting scripts (Matplotlib)
results/    # Benchmark CSVs and generated figures
```

## Results

### Dual-Socket CPU Memory Bandwidth (STREAM Triad, 3.07 GB)

![CPU NUMA STREAM Triad Bandwidth](results/figures/cpu_stream_numa.png)

Key observations on 2x Intel Xeon Gold 6240R (48 cores, 2 NUMA sockets with interleaved even/odd CPU IDs):
- Peak bandwidth reaches **159.6 GB/s** at 24 threads (`OMP_PROC_BIND=close`, 12 cores per socket), saturating all 12 memory channels.
- With interleaved CPU numbering (`0,2,4...` on NUMA 0; `1,3,5...` on NUMA 1), `OMP_PROC_BIND=spread` at 24 threads places all threads on Socket 0 only (**82.0 GB/s**).
- Serial initialization (`--serial-init`) traps all pages on Socket 0 and drops 48-thread bandwidth from **154.3 GB/s** down to **64.7 GB/s** (2.4x slower).

Raw data: [results/cpu_stream_numa.csv](results/cpu_stream_numa.csv).

## Build

Requires a C++17 compiler, OpenMP, and CMake 3.16+.

```bash
module load foss/2025a
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

## Run & Plot

Local quick test:

```bash
OMP_NUM_THREADS=4 OMP_PLACES=cores OMP_PROC_BIND=spread ./build/stream_triad
```

Full NUMA sweep on Slurm (48-core dual-socket node):

```bash
sbatch slurm/01_cpu_stream_numa.sl
```

Regenerate figure from CSV:

```bash
module load Anaconda3/2024.02-1
python scripts/plot_cpu_numa.py
```

## Target Hardware

- Dual-socket Intel Xeon compute nodes (48 physical cores, 192 GB RAM, 100G Intel Omni-Path)
- NVIDIA Tesla V100S (32 GB HBM2) & Tesla P100 (16 GB HBM2)
