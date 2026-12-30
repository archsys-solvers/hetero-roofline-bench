#include <mpi.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <string>

// MPI Ping-Pong Latency & Bandwidth Benchmark (8 B -> 32 MiB)
// Measures one-way latency (us) and unidirectional bandwidth (GB/s)
// between Rank 0 and Rank 1 (intra-node shared memory or inter-node RDMA).
// Usage: mpirun -np 2 ./mpi_pingpong [--csv]
int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);

    int rank = 0;
    int size = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    if (size < 2) {
        if (rank == 0) {
            std::fprintf(stderr, "Error: mpi_pingpong requires at least 2 MPI ranks.\n");
        }
        MPI_Finalize();
        return 1;
    }

    bool csv_output = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--csv") {
            csv_output = true;
        }
    }

    char host[MPI_MAX_PROCESSOR_NAME];
    int host_len = 0;
    MPI_Get_processor_name(host, &host_len);

    char peer_host[MPI_MAX_PROCESSOR_NAME] = {0};
    if (rank == 1) {
        MPI_Send(host, MPI_MAX_PROCESSOR_NAME, MPI_CHAR, 0, 100, MPI_COMM_WORLD);
    } else if (rank == 0) {
        MPI_Recv(peer_host, MPI_MAX_PROCESSOR_NAME, MPI_CHAR, 1, 100, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        if (!csv_output) {
            std::printf("MPI Ping-Pong | Rank 0: %s <-> Rank 1: %s\n", host, peer_host);
            std::printf("%12s %8s %14s %14s\n", "Bytes", "Iters", "Latency (us)", "BW (GB/s)");
        }
    }

    constexpr std::size_t max_bytes = 32ULL * 1024ULL * 1024ULL; // 32 MiB
    auto* buf = static_cast<char*>(::operator new[](max_bytes, std::align_val_t{64}));
    std::memset(buf, rank == 0 ? 0x5A : 0xA5, max_bytes);

    for (std::size_t msg_bytes = 8; msg_bytes <= max_bytes; msg_bytes *= 2) {
        int iters = 5000;
        int warmup = 100;
        if (msg_bytes > 4096) {
            iters = 1000;
            warmup = 50;
        }
        if (msg_bytes > 65536) {
            iters = 200;
            warmup = 20;
        }
        if (msg_bytes > 1048576) {
            iters = 50;
            warmup = 10;
        }

        const int count = static_cast<int>(msg_bytes);

        // Warmup (ensures RDMA memory registration & connection setup are done)
        MPI_Barrier(MPI_COMM_WORLD);
        for (int w = 0; w < warmup; ++w) {
            if (rank == 0) {
                MPI_Send(buf, count, MPI_BYTE, 1, 0, MPI_COMM_WORLD);
                MPI_Recv(buf, count, MPI_BYTE, 1, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            } else if (rank == 1) {
                MPI_Recv(buf, count, MPI_BYTE, 0, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
                MPI_Send(buf, count, MPI_BYTE, 0, 0, MPI_COMM_WORLD);
            }
        }

        MPI_Barrier(MPI_COMM_WORLD);
        const double t0 = MPI_Wtime();

        for (int k = 0; k < iters; ++k) {
            if (rank == 0) {
                MPI_Send(buf, count, MPI_BYTE, 1, 0, MPI_COMM_WORLD);
                MPI_Recv(buf, count, MPI_BYTE, 1, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            } else if (rank == 1) {
                MPI_Recv(buf, count, MPI_BYTE, 0, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
                MPI_Send(buf, count, MPI_BYTE, 0, 0, MPI_COMM_WORLD);
            }
        }

        const double t1 = MPI_Wtime();

        if (rank == 0) {
            const double one_way_sec = (t1 - t0) / (2.0 * static_cast<double>(iters));
            const double latency_us = one_way_sec * 1e6;
            const double bw_gbs = (static_cast<double>(msg_bytes) / one_way_sec) / 1e9;

            if (csv_output) {
                // Columns: rank0_host,rank1_host,msg_bytes,iters,latency_us,bandwidth_gbs
                std::printf("%s,%s,%zu,%d,%.3f,%.4f\n",
                            host, peer_host, msg_bytes, iters, latency_us, bw_gbs);
            } else {
                std::printf("%12zu %8d %14.3f %14.4f\n", msg_bytes, iters, latency_us, bw_gbs);
            }
        }
    }

    ::operator delete[](buf, std::align_val_t{64});
    MPI_Finalize();
    return 0;
}
