cmake_minimum_required(VERSION 3.24)
project(kvpager LANGUAGES CXX)

option(KVPAGER_CUDA "Build the CUDA arena and kernels" OFF)
option(KVPAGER_TESTS "Build the C++ tests" ON)
option(KVPAGER_BENCH "Build the microbenchmarks" ON)
option(KVPAGER_SANITIZE "Build with AddressSanitizer and UndefinedBehaviorSanitizer" OFF)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

if(KVPAGER_SANITIZE)
  add_compile_options(-fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer)
  add_link_options(-fsanitize=address,undefined)
endif()

add_library(kvpager_headers INTERFACE)
target_include_directories(kvpager_headers INTERFACE include)

add_library(kvpager STATIC src/arena.cpp src/contig.cpp src/manager.cpp src/paged.cpp)
add_library(kvpager::kvpager ALIAS kvpager)
target_link_libraries(kvpager PUBLIC kvpager_headers)
target_compile_options(kvpager PRIVATE "$<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic>")
set_target_properties(kvpager PROPERTIES POSITION_INDEPENDENT_CODE ON)

if(KVPAGER_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()
if(KVPAGER_BENCH)
  add_subdirectory(bench/micro)
endif()
