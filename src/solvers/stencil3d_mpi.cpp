// 96-Core Hybrid MPI + OpenMP 3D 7-Point Heat Diffusion PDE Solver
//
// Decomposition: 1D Z-slab across MPI ranks (contiguous XY halo planes, zero packing).
// Cache/NUMA:    +8-double row padding avoids power-of-2 4 KiB L1 set aliasing;
//                NUMA-local static Z-slab per OpenMP thread + spatial Y-tiling + AVX-512 SIMD.
// Halo modes:    --halo blocking (MPI_Sendrecv before compute)
//                --halo overlap  (MPI_Isend/MPI_Irecv overlapped with interior Z-slices)
//
// Usage: mpirun -np <P> ./stencil3d_mpi [--nx 512 --ny 512 --nz 512] [--steps 30]
//                                       [--halo blocking|overlap] [--ty 8] [--csv]

#include <mpi.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <string>
#include <utility>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

constexpr double kPi = 3.14159265358979323846;

inline std::size_t choose_stride_x(std::size_t nx) {
    // Pad power-of-2 row lengths by 8 doubles (64 B = 1 cache line) to eliminate 4 KiB L1 aliasing
    const bool is_pow2 = (nx >= 64) && ((nx & (nx - 1)) == 0);
    return is_pow2 ? (nx + 8) : ((nx + 7) / 8) * 8;
}

void init_local(double* __restrict__ u, double* __restrict__ un,
                std::size_t nx, std::size_t ny, std::size_t nz_global,
                std::size_t stride_x, std::size_t z_offset, std::size_t local_nz) {
    const double hx = 1.0 / static_cast<double>(nx - 1);
    const double hy = 1.0 / static_cast<double>(ny - 1);
    const double hz = 1.0 / static_cast<double>(nz_global - 1);
    const std::size_t plane = ny * stride_x;

    // Parallel first-touch along local Z matches compute thread partition 1-to-1
    #pragma omp parallel for schedule(static)
    for (std::size_t lz = 0; lz < local_nz + 2; ++lz) {
        std::memset(u  + lz * plane, 0, plane * sizeof(double));
        std::memset(un + lz * plane, 0, plane * sizeof(double));
        if (lz == 0 || lz == local_nz + 1) continue;

        const std::size_t gz = z_offset + (lz - 1); // global Z in [1 .. nz_global - 2]
        const double sz = std::sin(kPi * static_cast<double>(gz) * hz);
        for (std::size_t y = 1; y < ny - 1; ++y) {
            const double syz = sz * std::sin(kPi * static_cast<double>(y) * hy);
            double* row = u + lz * plane + y * stride_x;
            for (std::size_t x = 1; x < nx - 1; ++x) {
                row[x] = syz * std::sin(kPi * static_cast<double>(x) * hx);
            }
        }
    }
}

// Updates owned Z-slices in [z_lo, z_hi) using NUMA-local Z-partition + L2 Y-tiling
void update_z_range(const double* __restrict__ u, double* __restrict__ un,
                    std::size_t nx, std::size_t ny, std::size_t stride_x,
                    std::size_t z_lo, std::size_t z_hi,
                    double c0, double c1, std::size_t ty) {
    if (z_lo >= z_hi) return;
    const std::size_t plane = ny * stride_x;
    const std::size_t n_slices = z_hi - z_lo;

    // If only 1-2 boundary planes (overlap mode), parallelize over Y so all threads stay busy!
    if (n_slices <= 2) {
        for (std::size_t z = z_lo; z < z_hi; ++z) {
            #pragma omp parallel for schedule(static)
            for (std::size_t y = 1; y < ny - 1; ++y) {
                const std::size_t row = z * plane + y * stride_x;
                const double* __restrict__ u_c  = u + row;
                const double* __restrict__ u_ym = u + row - stride_x;
                const double* __restrict__ u_yp = u + row + stride_x;
                const double* __restrict__ u_zm = u + row - plane;
                const double* __restrict__ u_zp = u + row + plane;
                double* __restrict__ dst = un + row;

                #pragma omp simd
                for (std::size_t x = 1; x < nx - 1; ++x) {
                    dst[x] = c0 * u_c[x] + c1 * (u_c[x - 1] + u_c[x + 1] +
                                                 u_ym[x]    + u_yp[x]    +
                                                 u_zm[x]    + u_zp[x]);
                }
            }
        }
        return;
    }

    #pragma omp parallel
    {
        #ifdef _OPENMP
        const std::size_t tid = static_cast<std::size_t>(omp_get_thread_num());
        const std::size_t nthr = static_cast<std::size_t>(omp_get_num_threads());
        #else
        const std::size_t tid = 0;
        const std::size_t nthr = 1;
        #endif
        const std::size_t zb = z_lo + (tid * n_slices) / nthr;
        const std::size_t ze = z_lo + ((tid + 1) * n_slices) / nthr;

        for (std::size_t y0 = 1; y0 < ny - 1; y0 += ty) {
            const std::size_t y_end = std::min(y0 + ty, ny - 1);
            for (std::size_t z = zb; z < ze; ++z) {
                for (std::size_t y = y0; y < y_end; ++y) {
                    const std::size_t row = z * plane + y * stride_x;
                    const double* __restrict__ u_c  = u + row;
                    const double* __restrict__ u_ym = u + row - stride_x;
                    const double* __restrict__ u_yp = u + row + stride_x;
                    const double* __restrict__ u_zm = u + row - plane;
                    const double* __restrict__ u_zp = u + row + plane;
                    double* __restrict__ dst = un + row;

                    #pragma omp simd
                    for (std::size_t x = 1; x < nx - 1; ++x) {
                        dst[x] = c0 * u_c[x] + c1 * (u_c[x - 1] + u_c[x + 1] +
                                                     u_ym[x]    + u_yp[x]    +
                                                     u_zm[x]    + u_zp[x]);
                    }
                }
            }
        }
    }
}

void exchange_blocking(double* u, std::size_t plane, std::size_t local_nz,
                       int prev_rank, int next_rank, MPI_Comm comm) {
    const int cnt = static_cast<int>(plane);
    // Send bottom owned plane (z=1) to prev_rank; recv top ghost plane (z=local_nz+1) from next_rank
    MPI_Sendrecv(u + 1 * plane, cnt, MPI_DOUBLE, prev_rank, 10,
                 u + (local_nz + 1) * plane, cnt, MPI_DOUBLE, next_rank, 10,
                 comm, MPI_STATUS_IGNORE);
    // Send top owned plane (z=local_nz) to next_rank; recv bottom ghost plane (z=0) from prev_rank
    MPI_Sendrecv(u + local_nz * plane, cnt, MPI_DOUBLE, next_rank, 20,
                 u + 0 * plane, cnt, MPI_DOUBLE, prev_rank, 20,
                 comm, MPI_STATUS_IGNORE);
}

void step_overlapped(double* u, double* un,
                     std::size_t nx, std::size_t ny, std::size_t stride_x, std::size_t local_nz,
                     int prev_rank, int next_rank, MPI_Comm comm,
                     double c0, double c1, std::size_t ty, double& comm_wait_sec) {
    const std::size_t plane = ny * stride_x;
    const int cnt = static_cast<int>(plane);

    MPI_Request reqs[4];
    int nreq = 0;

    // 1. Post non-blocking receives and sends for halo planes
    if (prev_rank != MPI_PROC_NULL) {
        MPI_Irecv(u + 0 * plane, cnt, MPI_DOUBLE, prev_rank, 20, comm, &reqs[nreq++]);
        MPI_Isend(u + 1 * plane, cnt, MPI_DOUBLE, prev_rank, 10, comm, &reqs[nreq++]);
    }
    if (next_rank != MPI_PROC_NULL) {
        MPI_Irecv(u + (local_nz + 1) * plane, cnt, MPI_DOUBLE, next_rank, 10, comm, &reqs[nreq++]);
        MPI_Isend(u + local_nz * plane, cnt, MPI_DOUBLE, next_rank, 20, comm, &reqs[nreq++]);
    }

    // 2. Compute strictly interior Z-slices [2 .. local_nz-1] while halo packets fly over Omni-Path
    if (local_nz > 2) {
        update_z_range(u, un, nx, ny, stride_x, 2, local_nz, c0, c1, ty);
    }

    // 3. Wait for halo planes to arrive, then update the 2 boundary Z-slices
    const double tw0 = MPI_Wtime();
    if (nreq > 0) {
        MPI_Waitall(nreq, reqs, MPI_STATUSES_IGNORE);
    }
    comm_wait_sec += (MPI_Wtime() - tw0);

    update_z_range(u, un, nx, ny, stride_x, 1, 2, c0, c1, ty);
    if (local_nz > 1) {
        update_z_range(u, un, nx, ny, stride_x, local_nz, local_nz + 1, c0, c1, ty);
    }
}

double compute_global_l2_error(const double* __restrict__ u,
                               std::size_t nx, std::size_t ny, std::size_t nz_global,
                               std::size_t stride_x, std::size_t z_offset, std::size_t local_nz,
                               double t_final, double alpha, MPI_Comm comm) {
    // Domain [0, Lx] x [0, Ly] x [0, Lz] with uniform grid spacing h = 1 / (nx - 1)
    const double h = 1.0 / static_cast<double>(nx - 1);
    const double lx = static_cast<double>(nx - 1) * h;
    const double ly = static_cast<double>(ny - 1) * h;
    const double lz_len = static_cast<double>(nz_global - 1) * h;
    const double kx = kPi / lx;
    const double ky = kPi / ly;
    const double kz = kPi / lz_len;
    const double decay = std::exp(-(kx * kx + ky * ky + kz * kz) * alpha * t_final);
    const std::size_t plane = ny * stride_x;

    double local_err = 0.0;
    double local_ref = 0.0;
    #pragma omp parallel for reduction(+ : local_err, local_ref) schedule(static)
    for (std::size_t lz = 1; lz <= local_nz; ++lz) {
        const std::size_t gz = z_offset + (lz - 1);
        const double sz = std::sin(kz * static_cast<double>(gz) * h) * decay;
        for (std::size_t y = 1; y < ny - 1; ++y) {
            const double syz = sz * std::sin(ky * static_cast<double>(y) * h);
            const double* row = u + lz * plane + y * stride_x;
            for (std::size_t x = 1; x < nx - 1; ++x) {
                const double exact = syz * std::sin(kx * static_cast<double>(x) * h);
                const double diff = row[x] - exact;
                local_err += diff * diff;
                local_ref += exact * exact;
            }
        }
    }

    double global_err = 0.0, global_ref = 0.0;
    MPI_Reduce(&local_err, &global_err, 1, MPI_DOUBLE, MPI_SUM, 0, comm);
    MPI_Reduce(&local_ref, &global_ref, 1, MPI_DOUBLE, MPI_SUM, 0, comm);
    return (global_ref > 0.0) ? std::sqrt(global_err / global_ref) : 0.0;
}

}  // namespace

int main(int argc, char** argv) {
    int provided = 0;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);

    int rank = 0, size = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    std::size_t nx = 512, ny = 512, nz = 512;
    std::size_t ty = 8;
    int steps = 25;
    std::string halo = "overlap";
    bool csv = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) {
                if (rank == 0) std::fprintf(stderr, "missing value for %s\n", a.c_str());
                MPI_Abort(MPI_COMM_WORLD, 1);
            }
            return argv[++i];
        };
        if (a == "--nx") nx = std::stoull(next());
        else if (a == "--ny") ny = std::stoull(next());
        else if (a == "--nz") nz = std::stoull(next());
        else if (a == "--n") { nx = ny = nz = std::stoull(next()); }
        else if (a == "--steps") steps = std::stoi(next());
        else if (a == "--halo") halo = next();
        else if (a == "--ty") ty = std::stoull(next());
        else if (a == "--csv") csv = true;
        else {
            if (rank == 0) std::fprintf(stderr, "unknown option: %s\n", a.c_str());
            MPI_Finalize();
            return 1;
        }
    }

    if (halo != "blocking" && halo != "overlap") {
        if (rank == 0) std::fprintf(stderr, "error: --halo must be 'blocking' or 'overlap'\n");
        MPI_Finalize();
        return 1;
    }

    // Count exact physical nodes via MPI-3 shared-memory split
    MPI_Comm shm_comm = MPI_COMM_NULL;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, rank, MPI_INFO_NULL, &shm_comm);
    int shm_rank = 0;
    MPI_Comm_rank(shm_comm, &shm_rank);
    int leader = (shm_rank == 0) ? 1 : 0;
    int num_nodes = 0;
    MPI_Allreduce(&leader, &num_nodes, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
    MPI_Comm_free(&shm_comm);

    // 1D Z-slab partition of interior slices [1 .. nz-2]
    const std::size_t nz_int = nz - 2;
    const std::size_t base = nz_int / static_cast<std::size_t>(size);
    const std::size_t rem  = nz_int % static_cast<std::size_t>(size);
    const std::size_t local_nz = base + (static_cast<std::size_t>(rank) < rem ? 1 : 0);
    const std::size_t z_offset = 1 + static_cast<std::size_t>(rank) * base +
                                 std::min(static_cast<std::size_t>(rank), rem);

    const int prev_rank = (rank > 0) ? (rank - 1) : MPI_PROC_NULL;
    const int next_rank = (rank + 1 < size) ? (rank + 1) : MPI_PROC_NULL;

    const std::size_t stride_x = choose_stride_x(nx);
    const std::size_t plane = ny * stride_x;
    const std::size_t local_elems = (local_nz + 2) * plane;

    auto* u  = static_cast<double*>(::operator new[](local_elems * sizeof(double), std::align_val_t{64}));
    auto* un = static_cast<double*>(::operator new[](local_elems * sizeof(double), std::align_val_t{64}));

    init_local(u, un, nx, ny, nz, stride_x, z_offset, local_nz);

    int threads = 1;
    #ifdef _OPENMP
    #pragma omp parallel
    {
        #pragma omp single
        threads = omp_get_num_threads();
    }
    #endif

    // Stable explicit 3D heat stencil: r = alpha * dt / h^2 = 0.125 < 1/6
    const double alpha = 1.0;
    const double hx = 1.0 / static_cast<double>(nx - 1);
    const double r = 0.125;
    const double dt = r * hx * hx / alpha;
    const double c1 = r;
    const double c0 = 1.0 - 6.0 * r;

    // 2 warmup steps, then clean reset for exact analytical t_final
    double dummy_comm = 0.0;
    for (int w = 0; w < 2; ++w) {
        if (halo == "blocking") {
            exchange_blocking(u, plane, local_nz, prev_rank, next_rank, MPI_COMM_WORLD);
            update_z_range(u, un, nx, ny, stride_x, 1, local_nz + 1, c0, c1, ty);
        } else {
            step_overlapped(u, un, nx, ny, stride_x, local_nz, prev_rank, next_rank,
                            MPI_COMM_WORLD, c0, c1, ty, dummy_comm);
        }
        std::swap(u, un);
    }
    init_local(u, un, nx, ny, nz, stride_x, z_offset, local_nz);

    double comm_sec = 0.0;
    MPI_Barrier(MPI_COMM_WORLD);
    const double t0 = MPI_Wtime();

    for (int s = 0; s < steps; ++s) {
        if (halo == "blocking") {
            const double tc0 = MPI_Wtime();
            exchange_blocking(u, plane, local_nz, prev_rank, next_rank, MPI_COMM_WORLD);
            comm_sec += (MPI_Wtime() - tc0);
            update_z_range(u, un, nx, ny, stride_x, 1, local_nz + 1, c0, c1, ty);
        } else {
            step_overlapped(u, un, nx, ny, stride_x, local_nz, prev_rank, next_rank,
                            MPI_COMM_WORLD, c0, c1, ty, comm_sec);
        }
        std::swap(u, un);
    }

    const double local_elapsed = MPI_Wtime() - t0;
    double max_elapsed = 0.0;
    double max_comm = 0.0;
    MPI_Reduce(&local_elapsed, &max_elapsed, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&comm_sec, &max_comm, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    const double l2_err = compute_global_l2_error(
        u, nx, ny, nz, stride_x, z_offset, local_nz,
        static_cast<double>(steps) * dt, alpha, MPI_COMM_WORLD);

    if (rank == 0) {
        const std::size_t interior = (nx - 2) * (ny - 2) * (nz - 2);
        const double updates = static_cast<double>(interior) * static_cast<double>(steps);
        const double gcells = (updates / max_elapsed) / 1e9;
        const double gflops = (8.0 * updates / max_elapsed) / 1e9;
        const double eff_bw_gbs = (16.0 * updates / max_elapsed) / 1e9;
        const double comm_pct = (max_comm / max_elapsed) * 100.0;
        const int total_cores = size * threads;

        if (csv) {
            // halo,nodes,ranks,threads,total_cores,nx,ny,nz,stride_x,steps,ty,elapsed_sec,comm_sec,comm_pct,gcells_s,gflops,eff_bw_gbs,l2_err
            std::printf("%s,%d,%d,%d,%d,%zu,%zu,%zu,%zu,%d,%zu,%.6f,%.6f,%.2f,%.4f,%.2f,%.2f,%.3e\n",
                        halo.c_str(), num_nodes, size, threads, total_cores,
                        nx, ny, nz, stride_x, steps, ty,
                        max_elapsed, max_comm, comm_pct, gcells, gflops, eff_bw_gbs, l2_err);
        } else {
            std::printf("Hybrid 3D Stencil (%-8s) | %dn %2dr x %2dt (%2dc) | %zux%zux%zu (pad=%zu) | %.4f s (comm %.1f%%) | %.3f GCell/s | %.2f GFLOP/s | %.2f GB/s | L2=%.3e\n",
                        halo.c_str(), num_nodes, size, threads, total_cores,
                        nx, ny, nz, stride_x, max_elapsed, comm_pct,
                        gcells, gflops, eff_bw_gbs, l2_err);
        }
    }

    ::operator delete[](u, std::align_val_t{64});
    ::operator delete[](un, std::align_val_t{64});
    MPI_Finalize();
    return 0;
}
