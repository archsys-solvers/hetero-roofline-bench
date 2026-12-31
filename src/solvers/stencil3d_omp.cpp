// 3D 7-Point Heat Diffusion PDE Solver (Single-Node OpenMP Baseline)
//
// PDE:    du/dt = alpha * (d2u/dx2 + d2u/dy2 + d2u/dz2)  on [0,1]^3, u=0 on boundary
// Exact:  u(x,y,z,t) = sin(pi*x) * sin(pi*y) * sin(pi*z) * exp(-3 * pi^2 * alpha * t)
// Scheme: u_next[z,y,x] = c0 * u[z,y,x] + c1 * (6 face neighbors)
//         8 FLOPs/cell, 16 B/cell minimum DRAM traffic -> OI = 0.50 FLOP/Byte
//
// Compares:
//   --kernel naive : standard (z,y,x) OpenMP loop (L2/L3 cache thrashing on large 3D planes)
//   --kernel tiled : spatial Y-blocked (z, y_tile, x) loop + AVX-512 SIMD (keeps z-1,z,z+1 in L2)
//
// Usage: ./stencil3d_omp [--nx 512] [--ny 512] [--nz 512] [--steps 30]
//                        [--kernel naive|tiled] [--ty 16] [--csv]

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <new>
#include <string>
#include <utility>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

constexpr double kPi = 3.14159265358979323846;

inline std::size_t idx3(std::size_t z, std::size_t y, std::size_t x,
                        std::size_t ny, std::size_t nx) {
    return (z * ny + y) * nx + x;
}

void init_field(double* __restrict__ u, double* __restrict__ un,
                std::size_t nx, std::size_t ny, std::size_t nz) {
    const double hx = 1.0 / static_cast<double>(nx - 1);
    const double hy = 1.0 / static_cast<double>(ny - 1);
    const double hz = 1.0 / static_cast<double>(nz - 1);

    // Parallel first-touch along Z places pages on the local NUMA socket of each thread
    #pragma omp parallel for schedule(static)
    for (std::size_t z = 0; z < nz; ++z) {
        const double sz = std::sin(kPi * static_cast<double>(z) * hz);
        for (std::size_t y = 0; y < ny; ++y) {
            const double syz = sz * std::sin(kPi * static_cast<double>(y) * hy);
            const std::size_t row = (z * ny + y) * nx;
            for (std::size_t x = 0; x < nx; ++x) {
                const bool bnd = (z == 0 || z == nz - 1 ||
                                  y == 0 || y == ny - 1 ||
                                  x == 0 || x == nx - 1);
                const double v = bnd ? 0.0 : syz * std::sin(kPi * static_cast<double>(x) * hx);
                u[row + x] = v;
                un[row + x] = 0.0;
            }
        }
    }
}

void step_naive(const double* __restrict__ u, double* __restrict__ un,
                std::size_t nx, std::size_t ny, std::size_t nz,
                double c0, double c1) {
    const std::size_t plane = ny * nx;
    #pragma omp parallel for schedule(static)
    for (std::size_t z = 1; z < nz - 1; ++z) {
        for (std::size_t y = 1; y < ny - 1; ++y) {
            const std::size_t row = z * plane + y * nx;
            const double* __restrict__ u_c  = u + row;
            const double* __restrict__ u_ym = u + row - nx;
            const double* __restrict__ u_yp = u + row + nx;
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

void step_tiled(const double* __restrict__ u, double* __restrict__ un,
                std::size_t nx, std::size_t ny, std::size_t nz,
                double c0, double c1, std::size_t ty) {
    const std::size_t plane = ny * nx;
    // Match init_field's static Z-partition so every thread stays 100% NUMA-local,
    // then sweep narrow Y-strips through each thread's Z-slab to keep (z-1, z, z+1) in L2 cache.
    #pragma omp parallel
    {
        #ifdef _OPENMP
        const std::size_t tid = static_cast<std::size_t>(omp_get_thread_num());
        const std::size_t nthr = static_cast<std::size_t>(omp_get_num_threads());
        #else
        const std::size_t tid = 0;
        const std::size_t nthr = 1;
        #endif
        const std::size_t z_beg = 1 + (tid * (nz - 2)) / nthr;
        const std::size_t z_end = 1 + ((tid + 1) * (nz - 2)) / nthr;

        for (std::size_t y0 = 1; y0 < ny - 1; y0 += ty) {
            const std::size_t y_end = std::min(y0 + ty, ny - 1);
            for (std::size_t z = z_beg; z < z_end; ++z) {
                for (std::size_t y = y0; y < y_end; ++y) {
                    const std::size_t row = z * plane + y * nx;
                    const double* __restrict__ u_c  = u + row;
                    const double* __restrict__ u_ym = u + row - nx;
                    const double* __restrict__ u_yp = u + row + nx;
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

double compute_l2_error(const double* __restrict__ u,
                        std::size_t nx, std::size_t ny, std::size_t nz,
                        double t_final, double alpha) {
    const double hx = 1.0 / static_cast<double>(nx - 1);
    const double hy = 1.0 / static_cast<double>(ny - 1);
    const double hz = 1.0 / static_cast<double>(nz - 1);
    const double decay = std::exp(-3.0 * kPi * kPi * alpha * t_final);

    double err_sq = 0.0;
    double ref_sq = 0.0;
    #pragma omp parallel for reduction(+ : err_sq, ref_sq) schedule(static)
    for (std::size_t z = 1; z < nz - 1; ++z) {
        const double sz = std::sin(kPi * static_cast<double>(z) * hz) * decay;
        for (std::size_t y = 1; y < ny - 1; ++y) {
            const double syz = sz * std::sin(kPi * static_cast<double>(y) * hy);
            const std::size_t row = (z * ny + y) * nx;
            for (std::size_t x = 1; x < nx - 1; ++x) {
                const double exact = syz * std::sin(kPi * static_cast<double>(x) * hx);
                const double diff = u[row + x] - exact;
                err_sq += diff * diff;
                ref_sq += exact * exact;
            }
        }
    }
    return std::sqrt(err_sq / ref_sq);
}

}  // namespace

int main(int argc, char** argv) {
    std::size_t nx = 256, ny = 256, nz = 256;
    std::size_t ty = 16;
    int steps = 30;
    std::string kernel = "tiled";
    bool csv = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "missing value for %s\n", a.c_str());
                std::exit(1);
            }
            return argv[++i];
        };
        if (a == "--nx") nx = std::stoull(next());
        else if (a == "--ny") ny = std::stoull(next());
        else if (a == "--nz") nz = std::stoull(next());
        else if (a == "--n") { nx = ny = nz = std::stoull(next()); }
        else if (a == "--steps") steps = std::stoi(next());
        else if (a == "--kernel") kernel = next();
        else if (a == "--ty") ty = std::stoull(next());
        else if (a == "--csv") csv = true;
        else {
            std::fprintf(stderr, "unknown option: %s\n", a.c_str());
            return 1;
        }
    }

    if (kernel != "naive" && kernel != "tiled") {
        std::fprintf(stderr, "error: --kernel must be 'naive' or 'tiled'\n");
        return 1;
    }

    const std::size_t total_cells = nx * ny * nz;
    const std::size_t interior = (nx - 2) * (ny - 2) * (nz - 2);
    const std::size_t bytes_alloc = 2ULL * total_cells * sizeof(double);

    auto* u  = static_cast<double*>(::operator new[](total_cells * sizeof(double), std::align_val_t{64}));
    auto* un = static_cast<double*>(::operator new[](total_cells * sizeof(double), std::align_val_t{64}));

    init_field(u, un, nx, ny, nz);

    int threads = 1;
    #ifdef _OPENMP
    #pragma omp parallel
    {
        #pragma omp single
        threads = omp_get_num_threads();
    }
    #endif

    // Stable explicit scheme: r = alpha * dt / h^2 = 0.125 < 1/6
    const double alpha = 1.0;
    const double h = 1.0 / static_cast<double>(nx - 1);
    const double r = 0.125;
    const double dt = r * h * h / alpha;
    const double c1 = r;
    const double c0 = 1.0 - 6.0 * r;

    // 2 warmup steps (re-init afterward so analytical t_final is exact)
    for (int w = 0; w < 2; ++w) {
        if (kernel == "naive") step_naive(u, un, nx, ny, nz, c0, c1);
        else step_tiled(u, un, nx, ny, nz, c0, c1, ty);
        std::swap(u, un);
    }
    init_field(u, un, nx, ny, nz);

    auto t0 = std::chrono::steady_clock::now();
    for (int s = 0; s < steps; ++s) {
        if (kernel == "naive") step_naive(u, un, nx, ny, nz, c0, c1);
        else step_tiled(u, un, nx, ny, nz, c0, c1, ty);
        std::swap(u, un);
    }
    auto t1 = std::chrono::steady_clock::now();

    const double elapsed = std::chrono::duration<double>(t1 - t0).count();
    const double total_updates = static_cast<double>(interior) * static_cast<double>(steps);
    const double gcells = (total_updates / elapsed) / 1e9;
    // 8 FLOPs/cell (6 neighbor adds + 2 multiplies/FMA), 16 B/cell minimum DRAM traffic (8B read + 8B write)
    const double gflops = (8.0 * total_updates / elapsed) / 1e9;
    const double eff_bw_gbs = (16.0 * total_updates / elapsed) / 1e9;
    const double l2_err = compute_l2_error(u, nx, ny, nz, static_cast<double>(steps) * dt, alpha);

    if (csv) {
        // kernel,nx,ny,nz,bytes_alloc,steps,threads,ty,elapsed_sec,gcells_s,gflops,eff_bw_gbs,l2_err
        std::printf("%s,%zu,%zu,%zu,%zu,%d,%d,%zu,%.6f,%.4f,%.2f,%.2f,%.3e\n",
                    kernel.c_str(), nx, ny, nz, bytes_alloc, steps, threads, ty,
                    elapsed, gcells, gflops, eff_bw_gbs, l2_err);
    } else {
        std::printf("3D Heat Stencil (%-5s) | %zux%zux%zu (%.2f GB) | %d steps | %2dt | %.4f s | %.3f GCell/s | %.2f GFLOP/s | %.2f GB/s | L2=%.2e\n",
                    kernel.c_str(), nx, ny, nz, static_cast<double>(bytes_alloc) / 1e9,
                    steps, threads, elapsed, gcells, gflops, eff_bw_gbs, l2_err);
    }

    ::operator delete[](u, std::align_val_t{64});
    ::operator delete[](un, std::align_val_t{64});
    return 0;
}
