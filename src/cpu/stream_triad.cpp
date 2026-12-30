#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <new>
#ifdef _OPENMP
#include <omp.h>
#endif

// ArchSys STREAM Triad Benchmark: a[i] = b[i] + scalar * c[i]
// 64-byte cache-line aligned storage + OpenMP parallel first-touch for Dual-Socket NUMA.
int main(int argc, char** argv) {
    const std::size_t N = (argc > 1) ? std::stoull(argv[1]) : 64000000ULL; // ~1.53 GB across 3 arrays
    const int iters = (argc > 2) ? std::stoi(argv[2]) : 30;
    const double scalar = 3.0;

    auto* a = static_cast<double*>(::operator new[](N * sizeof(double), std::align_val_t{64}));
    auto* b = static_cast<double*>(::operator new[](N * sizeof(double), std::align_val_t{64}));
    auto* c = static_cast<double*>(::operator new[](N * sizeof(double), std::align_val_t{64}));

    // Parallel first-touch places pages on each thread's local NUMA socket
    #pragma omp parallel for schedule(static)
    for (std::size_t i = 0; i < N; ++i) {
        a[i] = 1.0;
        b[i] = 2.0;
        c[i] = 0.5;
    }

    int threads = 1;
    #ifdef _OPENMP
    #pragma omp parallel
    {
        #pragma omp single
        threads = omp_get_num_threads();
    }
    #endif

    double best_sec = 1e9;
    for (int k = 0; k < iters; ++k) {
        auto t0 = std::chrono::steady_clock::now();
        #pragma omp parallel for simd schedule(static)
        for (std::size_t i = 0; i < N; ++i) {
            a[i] = b[i] + scalar * c[i];
        }
        auto t1 = std::chrono::steady_clock::now();
        double dt = std::chrono::duration<double>(t1 - t0).count();
        if (dt < best_sec) best_sec = dt;
    }

    const double bytes = 3.0 * static_cast<double>(N) * sizeof(double);
    const double gbs = (bytes / best_sec) / 1e9;
    std::printf("ArchSys STREAM Triad | N=%zu | Threads=%d | Best=%.5f s | Bandwidth=%.2f GB/s | Check=%.2f\n",
                N, threads, best_sec, gbs, a[N / 2]);

    ::operator delete[](a, std::align_val_t{64});
    ::operator delete[](b, std::align_val_t{64});
    ::operator delete[](c, std::align_val_t{64});
    return 0;
}
