cmake_minimum_required(VERSION 3.16)
project(hetero_roofline_bench VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Export compile_commands.json so clangd (nvim / IDE) resolves all flags & headers
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Default to Release so benchmarks never run unoptimized by accident
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

find_package(OpenMP REQUIRED)

add_executable(stream_triad src/cpu/stream_triad.cpp)
target_compile_options(stream_triad PRIVATE -O3 -march=native -Wall -Wextra)
target_link_libraries(stream_triad PRIVATE OpenMP::OpenMP_CXX)

find_package(Threads REQUIRED)

add_executable(storage_bw src/io/storage_bw.cpp)
target_compile_options(storage_bw PRIVATE -O2 -Wall -Wextra)
target_link_libraries(storage_bw PRIVATE Threads::Threads)

add_executable(fp64_roofline src/cpu/fp64_roofline.cpp)
target_compile_options(fp64_roofline PRIVATE -O3 -march=native -mprefer-vector-width=512 -Wall -Wextra)
target_link_libraries(fp64_roofline PRIVATE OpenMP::OpenMP_CXX)

add_executable(stencil3d_omp src/solvers/stencil3d_omp.cpp)
target_compile_options(stencil3d_omp PRIVATE -O3 -march=native -mprefer-vector-width=512 -Wall -Wextra)
target_link_libraries(stencil3d_omp PRIVATE OpenMP::OpenMP_CXX)

option(HRB_BUILD_MPI "Build MPI interconnect benchmarks if MPI is available" ON)
if(HRB_BUILD_MPI)
  find_package(MPI QUIET)
  if(MPI_CXX_FOUND)
    add_executable(mpi_pingpong src/mpi/pingpong_bw.cpp)
    target_compile_options(mpi_pingpong PRIVATE -O3 -march=native -Wall -Wextra)
    target_link_libraries(mpi_pingpong PRIVATE MPI::MPI_CXX)

    add_executable(mpi_allreduce src/mpi/allreduce_scale.cpp)
    target_compile_options(mpi_allreduce PRIVATE -O3 -march=native -Wall -Wextra)
    target_link_libraries(mpi_allreduce PRIVATE MPI::MPI_CXX)

    add_executable(stencil3d_mpi src/solvers/stencil3d_mpi.cpp)
    target_compile_options(stencil3d_mpi PRIVATE -O3 -march=native -mprefer-vector-width=512 -Wall -Wextra)
    target_link_libraries(stencil3d_mpi PRIVATE MPI::MPI_CXX OpenMP::OpenMP_CXX)
  else()
    message(STATUS "MPI not found; skipping mpi_pingpong target")
  endif()
endif()
