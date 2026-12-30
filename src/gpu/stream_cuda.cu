#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#define CUDA_CHECK(call)                                                                  \
    do {                                                                                  \
        cudaError_t err__ = (call);                                                       \
        if (err__ != cudaSuccess) {                                                       \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__,         \
                         cudaGetErrorString(err__));                                      \
            std::exit(EXIT_FAILURE);                                                      \
        }                                                                                 \
    } while (0)

__global__ void init_kernel(double* __restrict__ a, double* __restrict__ b,
                            double* __restrict__ c, std::size_t N) {
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t stride = static_cast<std::size_t>(blockDim.x) * gridDim.x;
    for (std::size_t i = idx; i < N; i += stride) {
        a[i] = 1.0;
        b[i] = 2.0;
        c[i] = 0.5;
    }
}

__global__ void triad_kernel(double* __restrict__ a, const double* __restrict__ b,
                             const double* __restrict__ c, double scalar, std::size_t N) {
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t stride = static_cast<std::size_t>(blockDim.x) * gridDim.x;
    for (std::size_t i = idx; i < N; i += stride) {
        a[i] = b[i] + scalar * c[i];
    }
}

// GPU FP64 STREAM Triad Benchmark: a[i] = b[i] + scalar * c[i]
// Uses CUDA hardware events for accurate HBM2 bandwidth & FP64 throughput measurement.
// Usage: ./stream_cuda [N] [iters] [block_size] [--csv]
int main(int argc, char** argv) {
    std::size_t N = 128000000ULL; // 3.07 GB across 3 FP64 arrays (matches CPU STREAM)
    int iters = 30;
    int block_size = 256;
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
        } else if (pos == 2) {
            block_size = std::stoi(arg);
            ++pos;
        }
    }

    int device = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, device));

    // Theoretical peak memory bandwidth (GB/s): 2 (DDR/HBM2) * memClock(kHz) * busWidth(bits)/8 / 1e6
    const double peak_bw_gbs =
        2.0 * static_cast<double>(prop.memoryClockRate) * (prop.memoryBusWidth / 8.0) / 1e6;

    const std::size_t elem_bytes = N * sizeof(double);
    double* d_a = nullptr;
    double* d_b = nullptr;
    double* d_c = nullptr;
    CUDA_CHECK(cudaMalloc(&d_a, elem_bytes));
    CUDA_CHECK(cudaMalloc(&d_b, elem_bytes));
    CUDA_CHECK(cudaMalloc(&d_c, elem_bytes));

    const int max_blocks = prop.multiProcessorCount * 32;
    const int req_blocks = static_cast<int>((N + static_cast<std::size_t>(block_size) - 1) /
                                            static_cast<std::size_t>(block_size));
    const int grid_size = std::min(req_blocks, max_blocks);
    const double scalar = 3.0;
    constexpr int warmup = 5;

    init_kernel<<<grid_size, block_size>>>(d_a, d_b, d_c, N);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    // Warmup launches
    for (int w = 0; w < warmup; ++w) {
        triad_kernel<<<grid_size, block_size>>>(d_a, d_b, d_c, scalar, N);
    }
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    cudaEvent_t ev_start{}, ev_stop{};
    CUDA_CHECK(cudaEventCreate(&ev_start));
    CUDA_CHECK(cudaEventCreate(&ev_stop));

    std::vector<double> times;
    times.reserve(static_cast<std::size_t>(iters));

    for (int k = 0; k < iters; ++k) {
        CUDA_CHECK(cudaEventRecord(ev_start));
        triad_kernel<<<grid_size, block_size>>>(d_a, d_b, d_c, scalar, N);
        CUDA_CHECK(cudaEventRecord(ev_stop));
        CUDA_CHECK(cudaEventSynchronize(ev_stop));

        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, ev_start, ev_stop));
        times.push_back(static_cast<double>(ms) * 1e-3);
    }
    CUDA_CHECK(cudaGetLastError());

    double check_val = 0.0;
    CUDA_CHECK(cudaMemcpy(&check_val, d_a + (N / 2), sizeof(double), cudaMemcpyDeviceToHost));

    std::sort(times.begin(), times.end());
    const double best_sec = times.front();
    const double median_sec = times[times.size() / 2];

    const std::size_t bytes_total = 3ULL * N * sizeof(double);
    const double bw_gbs = (static_cast<double>(bytes_total) / best_sec) / 1e9;
    const double gflops = (2.0 * static_cast<double>(N) / best_sec) / 1e9;
    const double eff_pct = (peak_bw_gbs > 0.0) ? (bw_gbs / peak_bw_gbs) * 100.0 : 0.0;

    if (csv_output) {
        // Columns: gpu_model,sm_arch,sm_count,peak_bw_gbs,N,bytes_total,block_size,iters,best_sec,median_sec,bandwidth_gbs,eff_pct,gflops,checksum
        std::printf("\"%s\",sm_%d%d,%d,%.2f,%zu,%zu,%d,%d,%.6f,%.6f,%.2f,%.1f,%.2f,%.2f\n",
                    prop.name, prop.major, prop.minor, prop.multiProcessorCount, peak_bw_gbs,
                    N, bytes_total, block_size, iters,
                    best_sec, median_sec, bw_gbs, eff_pct, gflops, check_val);
    } else {
        std::printf("GPU STREAM Triad | %s (sm_%d%d, %d SMs, peak %.1f GB/s) | N=%zu | Block=%d | Best=%.5f s | BW=%.2f GB/s (%.1f%%) | %.2f GFLOP/s | Check=%.2f\n",
                    prop.name, prop.major, prop.minor, prop.multiProcessorCount, peak_bw_gbs,
                    N, block_size, best_sec, bw_gbs, eff_pct, gflops, check_val);
    }

    CUDA_CHECK(cudaEventDestroy(ev_start));
    CUDA_CHECK(cudaEventDestroy(ev_stop));
    CUDA_CHECK(cudaFree(d_a));
    CUDA_CHECK(cudaFree(d_b));
    CUDA_CHECK(cudaFree(d_c));
    return 0;
}
