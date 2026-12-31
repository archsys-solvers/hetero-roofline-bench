# hetero-roofline-bench

Small C++/MPI/CUDA microbenchmark suite for measuring real hardware ceilings (memory bandwidth, interconnect latency/bandwidth, and FP64 throughput) across heterogeneous HPC nodes.

Built to establish clean Roofline baselines before tuning actual solvers, with CSV outputs designed to plug into [cpu-gpu-portability-analyzer](https://github.com/archsys-solvers/cpu-gpu-portability-analyzer).

## Layout

```text
src/
  cpu/      # OpenMP NUMA STREAM Triad & FP64 AVX-512 Roofline sweep
  mpi/      # Multi-node RDMA Ping-Pong & 96-core Allreduce scaling
  gpu/      # CUDA FP64 HBM2 bandwidth (ready for P100/V100S)
  io/       # Storage tier O_DIRECT bandwidth & metadata ops/s (/local, /scratch, /data)
  solvers/  # 3D 7-pt Heat PDE solver (OpenMP naive/tiled & 96-core Hybrid MPI+OpenMP)
slurm/      # Slurm batch scripts
scripts/    # Shared style (hrb_style.py) + Matplotlib plotting scripts
results/    # Benchmark CSVs and generated figures (PDF, PNG, SVG)
LICENSE     # MIT License
```

## Measured Hardware Ceilings Summary

| Subsystem | Benchmark | Measured Ceiling | Key Takeaway |
|---|---|---|---|
| **CPU Memory** | STREAM Triad (3.07 GB) | **159.6 GB/s** (24t `close`) | Interleaved NUMA sockets; serial first-touch drops 48t to **64.7 GB/s** (-58%). |
| **CPU Compute** | AVX-512 FP64 FMA (48 cores) | **3.64 TFLOP/s** (`3,640 GFLOP/s`) | Ridge point **I* = 27.3 FLOP/B** (22.8 vs. STREAM); requires `-mprefer-vector-width=512`. |
| **Interconnect** | MPI Ping-Pong (2 nodes) | **11.98 GB/s** / **1.01 us** (8 B) | **95.8%** of 100 Gbps Omni-Path line rate; RDMA overtakes intra-node SHM at 32 MiB. |
| **Collectives** | `MPI_Allreduce` (96 cores) | **7.20 us** (8 B) / **5.06 GB/s** (2r) | Clean O(log P) small-message latency; 96 flat ranks contend on large 16 MiB sums. |
| **Storage I/O** | `O_DIRECT` + metadata (3 tiers) | **3.18 GB/s** BeeGFS / **1.30M stat/s** XFS | `/local` wins metadata by 1,050x vs. `/data` NFS; `/scratch` wins large sequential I/O. |
| **3D PDE Solver** | 7-pt Heat Stencil (96 cores) | **15.26 GCell/s** / **244.1 GB/s** (`122 GF/s`) | Hybrid NUMA (`4r x 24t`) beats Flat MPI (`96r x 1t`) by **1.52x** with **93.1%** weak-scale eff. |

## Results

### 1. Dual-Socket CPU Memory Bandwidth (STREAM Triad, 3.07 GB)

![CPU NUMA STREAM Triad Bandwidth](results/figures/cpu_stream_numa.png)

Key observations on 2x Intel Xeon Gold 6240R (48 cores, 2 NUMA sockets with interleaved even/odd CPU IDs):
- Peak bandwidth reaches **159.6 GB/s** at 24 threads (`OMP_PROC_BIND=close`, 12 cores per socket), saturating all 12 memory channels.
- With interleaved CPU numbering (`0,2,4...` on NUMA 0; `1,3,5...` on NUMA 1), `OMP_PROC_BIND=spread` at 24 threads places all threads on Socket 0 only (**82.0 GB/s**).
- Serial initialization (`--serial-init`) traps all pages on Socket 0 and drops 48-thread bandwidth from **154.3 GB/s** down to **64.7 GB/s** (2.4x slower).

Raw data: [results/cpu_stream_numa.csv](results/cpu_stream_numa.csv).

### 2. MPI Ping-Pong Interconnect Profile (Shared Memory vs. 100G Omni-Path)

![MPI Ping-Pong Latency and Bandwidth](results/figures/mpi_pingpong.png)

Key observations across 2 ranks (8 B to 32 MiB, Open MPI 5.0.7):
- Small-message one-way latency is **0.16 us** intra-node (shared memory) vs. **1.01 us** inter-node over 100 Gbps Intel Omni-Path RDMA.
- Inter-node RDMA bandwidth reaches **11.98 GB/s** at 32 MiB (**95.8%** of the 12.5 GB/s 100 Gbps line rate).
- Intra-node shared memory peaks at **13.86 GB/s** at 2 MiB, then drops to **10.70 GB/s** at 32 MiB once the working set spills out of L3 cache, where inter-node RDMA overtakes it.

Raw data: [results/mpi_pingpong.csv](results/mpi_pingpong.csv).

### 3. Empirical FP64 CPU Roofline (48-Core AVX-512)

![Empirical FP64 CPU Roofline](results/figures/cpu_fp64_roofline.png)

Key observations on 2x Intel Xeon Gold 6240R (48 cores, GCC 14.2 with `-mprefer-vector-width=512`):
- Sustained FP64 AVX-512 FMA compute ceiling reaches **3,640 GFLOP/s (3.64 TFLOP/s)**.
- With a 2-array DRAM bandwidth roof of **133.2 GB/s** (and STREAM Triad peak of **159.6 GB/s**), the hardware ridge point sits at **I* = 27.3 FLOP/Byte** (22.8 FLOP/Byte vs. STREAM).
- Any scientific kernel with operational intensity below ~23-27 FLOP/Byte (stencils, SpMV, iterative solvers) is strictly DRAM bandwidth bound on this node.

Raw data: [results/cpu_fp64_roofline.csv](results/cpu_fp64_roofline.csv).

### 4. 96-Core MPI Allreduce Collective Scaling (1 Node vs. 2 Nodes)

![MPI Allreduce Scaling Across 96 Cores](results/figures/mpi_allreduce.png)

Key observations across 2 to 96 physical cores (FP64 `MPI_SUM`, Open MPI 5.0.7). The heatmaps show every one of the 112 measured runs (14 rank configs x 8 payload sizes), so no data point is hidden:
- Small-message 8 B scalar reduction scales cleanly as O(log P): **1.14 us** (2 ranks) to **7.20 us** across all **96 cores** on 2 nodes.
- Large 16 MiB reductions drop from **3.30 GB/s** (2 ranks, 1/node) to **0.47 GB/s** (96 flat ranks, 48/node) due to shared HCA and memory-bus contention, motivating hybrid MPI + OpenMP (1-2 ranks per node).
- End-to-end 2-node `hyperfine` timing (3 runs each) stays tightly reproducible (`< 2%` std dev): **1.99 s** (2 ranks) to **6.25 s** (96 ranks).

Raw data: [results/mpi_allreduce.csv](results/mpi_allreduce.csv) and [results/mpi_allreduce_hyperfine.md](results/mpi_allreduce_hyperfine.md).

### 5. Storage Tier I/O Profile (/local XFS vs. /scratch BeeGFS vs. /data NFS)

![Storage Tier I/O Profile](results/figures/io_storage_bw.png)

Key observations on a compute node (`O_DIRECT`, median of 3 runs, 2 GiB per test):
- **Large sequential I/O:** Parallel `/scratch` (BeeGFS) leads with **3.18 GB/s** write and **2.57 GB/s** read at 16 MiB blocks, while `/local` XFS caps at **0.54 GB/s** write and scales to **2.59 GB/s** read with 8 streams.
- **Small-file metadata:** Node-local `/local` XFS delivers **1.30M stat/s** and **131k create/s** vs. **3.7k create/s** on BeeGFS and **124 create/s** on shared `/data` NFS (a **1,050x** gap).
- **Shared NFS bottleneck:** `/data` NFS averages **3-17 MB/s** single-stream write (`64-82 MB/s` at 8 streams), confirming it is best suited for persistent archiving rather than active job checkpoints.

Raw data: [results/io_storage_bw.csv](results/io_storage_bw.csv).

### 6. 96-Core Hybrid MPI + OpenMP 3D Heat Equation Solver

![96-Core Hybrid MPI + OpenMP 3D Heat Stencil Solver](results/figures/stencil3d_mpi_96c.png)

Key observations across 1 node (48c) and 2 nodes (96c, 100G Omni-Path, 7-point FP64 stencil with `+8` row padding to remove 4 KiB L1 aliasing):
- **Hybrid NUMA (`4r x 24t`, 1 rank per socket)** leads at **15.01 GCell/s** (`240.2 GB/s`, `120.1 GFLOP/s`) on `512^3` (2.15 GB): **1.52x faster** than Flat MPI (`96r x 1t`, 35% comm overhead), **1.78x faster** than cross-NUMA `2r x 48t`, and **3.69x faster** than single-node pure OpenMP (`1r x 48t`).
- **Non-blocking halo overlap (`MPI_Isend`/`MPI_Irecv`)** cuts communication overhead on the `512x512x1024` (4.30 GB) weak-scaling grid from **14.4%** down to **8.7%**, reaching **15.26 GCell/s** (**244.1 GB/s**, **93.1% weak-scaling efficiency** vs. 1 node).
- **Exact analytical verification:** all 17 runs across 1 to 96 ranks match the exact 3D heat diffusion solution identically (`L2 = 1.674e-09` on `512^3`, `6.447e-10` on `512x512x1024`).

Raw data: [results/stencil3d_omp.csv](results/stencil3d_omp.csv) and [results/stencil3d_mpi_96c.csv](results/stencil3d_mpi_96c.csv).

### 7. Statistical & Multivariate Telemetry Explorer

![Statistical and Multivariate HPC Visualization](results/figures/hpc_statistical_explorer.png)

Complementary views across the collected CSV/JSON datasets (including `hyperfine` hardware PMU counters):
- **Scatter plot (a):** exposes the inverse trade-off between MPI halo communication overhead and 3D stencil throughput, highlighting the `<12%` comm sweet spot (`4r x 24t`).
- **Bubble chart (b):** maps four dimensions at once (`Ranks`, `Bandwidth`, `Comm%` bubble area, and `Nodes`), separating efficient hybrid NUMA runs from comm-heavy flat MPI runs.
- **Boxplot + strip overlay (c):** confirms tight run-to-run stability (`<2%` std dev across `hyperfine` runs) alongside hardware PMU LLC cache-miss rate rising from **29%** (`2r`) to **42%** (`96r`).
- **Histogram (d):** contrasts the log-latency shift across 112 `MPI_Allreduce` runs (SHM median **12.2 us** vs. 100G Omni-Path median **29.8 us**).

Raw data: [results/stencil3d_mpi_96c.csv](results/stencil3d_mpi_96c.csv), [results/mpi_allreduce_hyperfine.json](results/mpi_allreduce_hyperfine.json), and [results/mpi_allreduce.csv](results/mpi_allreduce.csv).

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

Run Slurm sweeps:

```bash
sbatch slurm/01_cpu_stream_numa.sl
sbatch slurm/02_mpi_pingpong_opa.sl
sbatch slurm/05_cpu_fp64_roofline.sl
sbatch slurm/06_mpi_allreduce_scale.sl
sbatch slurm/07_io_storage_bw.sl
sbatch slurm/08_stencil3d_omp.sl
sbatch slurm/09_stencil3d_mpi_96c.sl
```

Regenerate all figures from CSV:

```bash
module load Anaconda3/2024.02-1
python scripts/plot_all.py
```

## Target Hardware

- Dual-socket Intel Xeon compute nodes (48 physical cores, 192 GB RAM, 100G Intel Omni-Path)
- NVIDIA Tesla V100S (32 GB HBM2) & Tesla P100 (16 GB HBM2)

## License

Released under the [MIT License](LICENSE).
