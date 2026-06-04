include(${PROJECT_SOURCE_DIR}/cmake/deps.cmake)

set(BENCHMARK_ENABLE_TESTING OFF CACHE BOOL "" FORCE)
set(BENCHMARK_ENABLE_INSTALL OFF CACHE BOOL "" FORCE)
set(BENCHMARK_ENABLE_WERROR OFF CACHE BOOL "" FORCE)
set(BENCHMARK_INSTALL_DOCS OFF CACHE BOOL "" FORCE)
FetchContent_Declare(benchmark
  URL https://github.com/google/benchmark/archive/refs/tags/v1.9.5.tar.gz
  DOWNLOAD_NAME benchmark-1.9.5.tar.gz
  URL_HASH SHA256=9631341c82bac4a288bef951f8b26b41f69021794184ece969f8473977eaa340
  ${kvpager_download_dir})
FetchContent_MakeAvailable(benchmark)

add_executable(kvpager_bench_manager manager_bench.cpp)
target_link_libraries(kvpager_bench_manager PRIVATE kvpager benchmark::benchmark)
target_compile_options(kvpager_bench_manager PRIVATE -Wall -Wextra)

if(KVPAGER_CUDA)
  add_executable(kvpager_bench_kernels kernel_bench.cu)
  target_include_directories(kvpager_bench_kernels PRIVATE ${PROJECT_SOURCE_DIR}/src)
  target_link_libraries(kvpager_bench_kernels PRIVATE kvpager)
endif()
