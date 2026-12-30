#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <new>
#include <string>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

constexpr std::size_t TILE = 64; // 8 x 512-bit AVX-512 ZMM registers (hides FMA latency)

// Performs K fused multiply-adds per double element (2*K FLOPs per 16 B load+store).
// Algorithmic Operational Intensity: I = (2 * K) / 16 = K / 8 FLOP/Byte.
template <int K>
void run_fma_sweep(double* __restrict__ a, const double* __restrict__ b, std::size_t N) {
    const double c0 = 0.9999997;
    const double c1 = 0.0000003;

    #pragma omp parallel for schedule(static)
    for (std::size_t base = 0; base < N; base += TILE) {
        alignas(64) double reg[TILE];
        #pragma omp simd aligned(b, reg : 64)
        for (std::size_t j = 0; j < TILE; ++j) {
            reg[j] = b[base + j];
        }
        for (int k = 0; k < K; ++k) {
            #pragma omp simd aligned(reg : 64)
            for (std::size_t j = 0; j < TILE; ++j) {
                reg[j] = reg[j] * c0 + c1;
            }
        }
        #pragma omp simd aligned(a, reg : 64)
        for (std::size_t j = 0; j < TILE; ++j) {
            a[base + j] = reg[j];
        }
    }
}

template <int K>
void bench_point(const char* regime, double* a, const double* b, std::size_t N,
                 int iters, int threads, bool csv_output) {
    // 2 warmup runs
    for (int w = 0; w < 2; ++w) {
        run_fma_sweep<K>(a, b, N);
    }

    std::vector<double> times;
    times.reserve(static_cast<std::size_t>(iters));
    for (int it = 0; it < iters; ++it) {
        auto t0 = std::chrono::steady_clock::now();
        run_fma_sweep<K>(a, b, N);
        auto t1 = std::chrono::steady_clock::now();
        times.push_back(std::chrono::duration<double>(t1 - t0).count());
    }

    std::sort(times.begin(), times.end());
    const double best_sec = times.front();
    const double median_sec = times[times.size() / 2];

    const double bytes = 2.0 * static_cast<double>(N) * sizeof(double); // 8B read + 8B write
    const double flops = 2.0 * static_cast<double>(K) * static_cast<double>(N);
    const double oi = flops / bytes; // FLOP/Byte
    const double gflops = (flops / best_sec) / 1e9;
    const double gbs = (bytes / best_sec) / 1e9;
    const double check = a[N / 2];

    if (csv_output) {
        // Columns: regime,N,fma_per_elem,oi_flop_per_byte,threads,iters,best_sec,median_sec,gflops,bandwidth_gbs,checksum
        std::printf("%s,%zu,%d,%.4f,%d,%d,%.6f,%.6f,%.2f,%.2f,%.6f\n",
                    regime, N, K, oi, threads, iters,
                    best_sec, median_sec, gflops, gbs, check);
    } else {
        std::printf("%-10s | K=%4d | OI=%7.3f FLOP/B | Best=%.5f s | %8.2f GFLOP/s | %6.2f GB/s | chk=%.5f\n",
                    regime, K, oi, best_sec, gflops, gbs, check);
    }
}

} // namespace

// Empirical CPU FP64 Roofline Benchmark (DRAM-bound -> Compute-bound AVX-512 FMA ceiling)
// Usage: ./fp64_roofline [N_dram] [iters] [--csv]
int main(int argc, char** argv) {
    std::size_t N = 64000000ULL; // 1.024 GB across a & b (> L3 cache)
    int iters = 15;
    bool csv_output = false;

    int pos = 0;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--csv") {
            csv_output = true;
        } else if (pos == 0) {
            N = std::stoull(arg);
            ++pos;
        } else if (pos == 1) {
            iters = std::stoi(arg);
            ++pos;
        }
    }

    // Round N to multiple of TILE
    N = ((N + TILE - 1) / TILE) * TILE;

    auto* a = static_cast<double*>(::operator new[](N * sizeof(double), std::align_val_t{64}));
    auto* b = static_cast<double*>(::operator new[](N * sizeof(double), std::align_val_t{64}));

    // Parallel first-touch for dual-socket NUMA locality
    #pragma omp parallel for schedule(static)
    for (std::size_t i = 0; i < N; ++i) {
        a[i] = 0.0;
        b[i] = 1.0 + static_cast<double>(i & 1023) * 1e-4;
    }

    int threads = 1;
    #ifdef _OPENMP
    #pragma omp parallel
    {
        #pragma omp single
        threads = omp_get_num_threads();
    }
    #endif

    if (!csv_output) {
        std::printf("CPU FP64 Roofline Sweep | N=%zu (%.2f GB) | Threads=%d\n",
                    N, (2.0 * static_cast<double>(N) * sizeof(double)) / 1e9, threads);
    }

    // 1. DRAM-streaming Roofline sweep: OI = 0.125 -> 64.0 FLOP/Byte
    bench_point<1>("dram_sweep", a, b, N, iters, threads, csv_output);
    bench_point<2>("dram_sweep", a, b, N, iters, threads, csv_output);
    bench_point<4>("dram_sweep", a, b, N, iters, threads, csv_output);
    bench_point<8>("dram_sweep", a, b, N, iters, threads, csv_output);
    bench_point<16>("dram_sweep", a, b, N, iters, threads, csv_output);
    bench_point<32>("dram_sweep", a, b, N, iters, threads, csv_output);
    bench_point<64>("dram_sweep", a, b, N, iters, threads, csv_output);
    bench_point<128>("dram_sweep", a, b, N, std::max(5, iters / 2), threads, csv_output);
    bench_point<256>("dram_sweep", a, b, N, std::max(4, iters / 3), threads, csv_output);
    bench_point<512>("dram_sweep", a, b, N, std::max(3, iters / 4), threads, csv_output);

    // 2. Cache-resident FP64 AVX-512 FMA compute ceiling (fits inside L1/L2 per core)
    const std::size_t n_peak = static_cast<std::size_t>(threads) * TILE * 32; // 16 KB/thread
    bench_point<2048>("fma_peak", a, b, n_peak, iters, threads, csv_output);
    bench_point<4096>("fma_peak", a, b, n_peak, iters, threads, csv_output);

    ::operator delete[](a, std::align_val_t{64});
    ::operator delete[](b, std::align_val_t{64});
    return 0;
}
