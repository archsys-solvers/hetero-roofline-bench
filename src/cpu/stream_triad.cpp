#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <new>
#include <string>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

// STREAM Triad Benchmark: a[i] = b[i] + scalar * c[i]
// 64-byte cache-line aligned storage + configurable parallel vs serial first-touch for NUMA studies.
// Usage: ./stream_triad [N] [iters] [--serial-init] [--csv]
int main(int argc, char** argv) {
    std::size_t N = 64000000ULL; // ~1.54 GB across 3 double arrays
    int iters = 30;
    bool serial_init = false;
    bool csv_output = false;

    int pos = 0;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--serial-init") {
            serial_init = true;
        } else if (arg == "--csv") {
            csv_output = true;
        } else if (pos == 0) {
            N = std::stoull(arg);
            ++pos;
        } else if (pos == 1) {
            iters = std::stoi(arg);
            ++pos;
        }
    }

    const double scalar = 3.0;
    constexpr int warmup = 2;

    auto* a = static_cast<double*>(::operator new[](N * sizeof(double), std::align_val_t{64}));
    auto* b = static_cast<double*>(::operator new[](N * sizeof(double), std::align_val_t{64}));
    auto* c = static_cast<double*>(::operator new[](N * sizeof(double), std::align_val_t{64}));

    // First-touch policy:
    // - parallel: each thread initializes its own slice -> Linux places pages on local NUMA socket
    // - serial:   thread 0 touches everything -> all pages land on Socket 0 (NUMA bottleneck!)
    if (serial_init) {
        for (std::size_t i = 0; i < N; ++i) {
            a[i] = 1.0;
            b[i] = 2.0;
            c[i] = 0.5;
        }
    } else {
        #pragma omp parallel for schedule(static)
        for (std::size_t i = 0; i < N; ++i) {
            a[i] = 1.0;
            b[i] = 2.0;
            c[i] = 0.5;
        }
    }

    int threads = 1;
    #ifdef _OPENMP
    #pragma omp parallel
    {
        #pragma omp single
        threads = omp_get_num_threads();
    }
    #endif

    // Warmup passes to exclude first-run overhead
    for (int w = 0; w < warmup; ++w) {
        #pragma omp parallel for simd schedule(static)
        for (std::size_t i = 0; i < N; ++i) {
            a[i] = b[i] + scalar * c[i];
        }
    }

    std::vector<double> times;
    times.reserve(static_cast<std::size_t>(iters));

    for (int k = 0; k < iters; ++k) {
        auto t0 = std::chrono::steady_clock::now();
        #pragma omp parallel for simd schedule(static)
        for (std::size_t i = 0; i < N; ++i) {
            a[i] = b[i] + scalar * c[i];
        }
        auto t1 = std::chrono::steady_clock::now();
        times.push_back(std::chrono::duration<double>(t1 - t0).count());
    }

    std::sort(times.begin(), times.end());
    const double best_sec = times.front();
    const double median_sec = times[times.size() / 2];

    // Triad traffic: read b, read c, write a = 3 * N * 8 bytes (standard STREAM accounting)
    const std::size_t bytes_total = 3ULL * N * sizeof(double);
    const double gbs = (static_cast<double>(bytes_total) / best_sec) / 1e9;
    // 2 FLOPs per element (1 multiply + 1 add)
    const double gflops = (2.0 * static_cast<double>(N) / best_sec) / 1e9;
    const char* ft_label = serial_init ? "serial" : "parallel";

    if (csv_output) {
        // Columns: N,bytes_total,threads,first_touch,iters,best_sec,median_sec,bandwidth_gbs,gflops,checksum
        std::printf("%zu,%zu,%d,%s,%d,%.6f,%.6f,%.2f,%.2f,%.2f\n",
                    N, bytes_total, threads, ft_label, iters,
                    best_sec, median_sec, gbs, gflops, a[N / 2]);
    } else {
        std::printf("STREAM Triad | N=%zu | Threads=%d | FirstTouch=%s | Best=%.5f s | Median=%.5f s | BW=%.2f GB/s | %.2f GFLOP/s | Check=%.2f\n",
                    N, threads, ft_label, best_sec, median_sec, gbs, gflops, a[N / 2]);
    }

    ::operator delete[](a, std::align_val_t{64});
    ::operator delete[](b, std::align_val_t{64});
    ::operator delete[](c, std::align_val_t{64});
    return 0;
}
