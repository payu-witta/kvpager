#pragma once

#include <cuda_runtime.h>

#include <stdexcept>

namespace kvpager {

inline void check(cudaError_t e) {
  if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}

}
