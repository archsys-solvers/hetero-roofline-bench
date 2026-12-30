#include <mpi.h>

#include <cstdio>
#include <cstdlib>
#include <new>
#include <string>

// MPI_Allreduce Collective Scaling Benchmark (8 B -> 16 MiB, FP64 MPI_SUM)
// Reports max-rank latency (us) and standard Ring/OSU bus bandwidth (GB/s):
//   bus_bw = (2 * (P - 1) / P) * msg_bytes / latency_sec / 1e9
// Usage: mpirun -np <P> ./mpi_allreduce [--csv]
int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);

    int rank = 0;
    int size = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    if (size < 2) {
        if (rank == 0) {
            std::fprintf(stderr, "Error: mpi_allreduce requires at least 2 MPI ranks.\n");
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

    // Count exact number of physical nodes via MPI-3 shared-memory communicator split
    MPI_Comm shm_comm = MPI_COMM_NULL;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, rank, MPI_INFO_NULL, &shm_comm);
    int shm_rank = 0;
    MPI_Comm_rank(shm_comm, &shm_rank);
    int is_node_leader = (shm_rank == 0) ? 1 : 0;
    int num_nodes = 0;
    MPI_Allreduce(&is_node_leader, &num_nodes, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
    MPI_Comm_free(&shm_comm);

    if (rank == 0 && !csv_output) {
        std::printf("MPI_Allreduce (FP64 SUM) | Ranks=%d | Nodes=%d\n", size, num_nodes);
        std::printf("%12s %8s %14s %14s %10s\n", "Bytes", "Iters", "Latency (us)", "BusBW (GB/s)", "Check");
    }

    // 8 B (1 double) up to 16 MiB (2,097,152 doubles)
    constexpr std::size_t counts[] = {
        1, 8, 64, 512, 4096, 32768, 262144, 2097152
    };
    constexpr std::size_t max_count = 2097152ULL;

    auto* sendbuf = static_cast<double*>(::operator new[](max_count * sizeof(double), std::align_val_t{64}));
    auto* recvbuf = static_cast<double*>(::operator new[](max_count * sizeof(double), std::align_val_t{64}));

    for (std::size_t i = 0; i < max_count; ++i) {
        sendbuf[i] = 1.0;
        recvbuf[i] = 0.0;
    }

    for (std::size_t count : counts) {
        const std::size_t msg_bytes = count * sizeof(double);
        int iters = 2000;
        int warmup = 100;
        if (msg_bytes > 4096) {
            iters = 500;
            warmup = 30;
        }
        if (msg_bytes > 262144) {
            iters = 80;
            warmup = 10;
        }
        if (msg_bytes > 2097152) {
            iters = 30;
            warmup = 5;
        }

        const int cnt = static_cast<int>(count);

        MPI_Barrier(MPI_COMM_WORLD);
        for (int w = 0; w < warmup; ++w) {
            MPI_Allreduce(sendbuf, recvbuf, cnt, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        }

        MPI_Barrier(MPI_COMM_WORLD);
        const double t0 = MPI_Wtime();
        for (int k = 0; k < iters; ++k) {
            MPI_Allreduce(sendbuf, recvbuf, cnt, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        }
        const double local_elapsed = MPI_Wtime() - t0;

        // Report worst-rank completion time across all ranks
        double max_elapsed = 0.0;
        MPI_Reduce(&local_elapsed, &max_elapsed, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

        if (rank == 0) {
            const double lat_sec = max_elapsed / static_cast<double>(iters);
            const double lat_us = lat_sec * 1e6;
            const double factor = 2.0 * static_cast<double>(size - 1) / static_cast<double>(size);
            const double bus_bw_gbs = (factor * static_cast<double>(msg_bytes) / lat_sec) / 1e9;

            if (csv_output) {
                // Columns: ranks,nodes,msg_bytes,iters,latency_us,bus_bw_gbs,checksum
                std::printf("%d,%d,%zu,%d,%.3f,%.4f,%.1f\n",
                            size, num_nodes, msg_bytes, iters, lat_us, bus_bw_gbs, recvbuf[0]);
            } else {
                std::printf("%12zu %8d %14.3f %14.4f %10.1f\n",
                            msg_bytes, iters, lat_us, bus_bw_gbs, recvbuf[0]);
            }
        }
    }

    ::operator delete[](sendbuf, std::align_val_t{64});
    ::operator delete[](recvbuf, std::align_val_t{64});
    MPI_Finalize();
    return 0;
}
