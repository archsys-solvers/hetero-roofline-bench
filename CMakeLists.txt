cmake_minimum_required(VERSION 3.16)
project(archsys_bench LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(OpenMP REQUIRED)

add_executable(stream_triad src/stream_triad.cpp)
target_compile_options(stream_triad PRIVATE -O3 -march=native)
target_link_libraries(stream_triad PRIVATE OpenMP::OpenMP_CXX)
