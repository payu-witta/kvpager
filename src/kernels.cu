#include <cuda_fp16.h>

#include <bit>
#include <cmath>

#include "cuda_check.hpp"
#include "kvpager/kernels.h"

namespace kvpager {
namespace {

constexpr unsigned kThreads = 256;
constexpr unsigned kWarps = kThreads / 32;
constexpr unsigned kMaxDim = 256;
constexpr unsigned kPerLane = kMaxDim / 32;

struct DenseKv {
  const half* k;
  const half* v;
  uint32_t kv_heads;
  uint32_t max_len;
  uint32_t dim;

  __device__ void operator()(uint32_t seq, uint32_t head, uint32_t t, const half*& key, const half*& val) const {
    uint64_t at = ((uint64_t{seq} * kv_heads + head) * max_len + t) * dim;
    key = k + at;
    val = v + at;
  }
};

struct PagedKv {
  const char* slab;
  const PageId* tables;
  uint64_t page_bytes;
  uint64_t k_offset;
  uint64_t v_offset;
  uint64_t head_stride;
  uint64_t row_bytes;
  uint32_t table_stride;
  uint32_t shift;
  uint32_t mask;

  __device__ void operator()(uint32_t seq, uint32_t head, uint32_t t, const half*& key, const half*& val) const {
    const char* row = slab + tables[uint64_t{seq} * table_stride + (t >> shift)] * page_bytes + head * head_stride + (t & mask) * row_bytes;
    key = reinterpret_cast<const half*>(row + k_offset);
    val = reinterpret_cast<const half*>(row + v_offset);
  }
};

__device__ float warp_sum(float x) {
  for (unsigned o = 16; o > 0; o >>= 1) x += __shfl_down_sync(0xffffffffu, x, o);
  return __shfl_sync(0xffffffffu, x, 0);
}

template <class Kv>
__global__ void attention(Kv kv, AttentionBatch a, uint32_t dim, uint32_t q_per_kv) {
  uint32_t seq = blockIdx.x / a.q_heads;
  uint32_t qh = blockIdx.x % a.q_heads;
  uint32_t lane = threadIdx.x % 32;
  uint32_t warp = threadIdx.x / 32;
  const half* query = static_cast<const half*>(a.query) + uint64_t{blockIdx.x} * dim;
  float q[kPerLane];
  float acc[kPerLane] = {};
  for (uint32_t d = lane, e = 0; d < dim; d += 32, ++e) q[e] = __half2float(query[d]);
  float scale = rsqrtf(static_cast<float>(dim));
  float best = -INFINITY;
  float total = 0;
  uint32_t len = a.lengths[seq];
  for (uint32_t t = warp; t < len; t += kWarps) {
    const half* k;
    const half* v;
    kv(seq, qh / q_per_kv, t, k, v);
    float s = 0;
    for (uint32_t d = lane, e = 0; d < dim; d += 32, ++e) s += q[e] * __half2float(k[d]);
    s = warp_sum(s) * scale;
    float top = fmaxf(best, s);
    float old = expf(best - top);
    float w = expf(s - top);
    total = total * old + w;
    for (uint32_t d = lane, e = 0; d < dim; d += 32, ++e) acc[e] = acc[e] * old + w * __half2float(v[d]);
    best = top;
  }
  __shared__ float tops[kWarps];
  __shared__ float totals[kWarps];
  extern __shared__ float sums[];
  for (uint32_t d = lane, e = 0; d < dim; d += 32, ++e) sums[warp * dim + d] = acc[e];
  if (lane == 0) {
    tops[warp] = best;
    totals[warp] = total;
  }
  __syncthreads();
  if (threadIdx.x >= dim) return;
  float top = -INFINITY;
  for (uint32_t w = 0; w < kWarps; ++w) top = fmaxf(top, tops[w]);
  float num = 0;
  float den = 0;
  for (uint32_t w = 0; w < kWarps; ++w) {
    float f = expf(tops[w] - top);
    num += f * sums[w * dim + threadIdx.x];
    den += f * totals[w];
  }
  a.out[uint64_t{blockIdx.x} * dim + threadIdx.x] = den > 0 ? num / den : 0;
}

template <class Kv>
void run_attention(const Kv& kv, const Geometry& g, const AttentionBatch& a) {
  if (g.dtype_bytes != 2 || g.head_dim > kMaxDim || !a.q_heads || a.q_heads % g.kv_heads) throw std::invalid_argument("unsupported attention shape");
  attention<Kv><<<a.batch * a.q_heads, kThreads, kWarps * g.head_dim * sizeof(float)>>>(kv, a, g.head_dim, a.q_heads / g.kv_heads);
  check(cudaGetLastError());
}

template <class W>
__global__ void copy_words(char* slab, const PageId* src, const PageId* dst, uint32_t n, uint64_t page_bytes) {
  uint64_t i = uint64_t{blockIdx.x} * blockDim.x + threadIdx.x;
  uint64_t words = page_bytes / sizeof(W);
  if (i >= n * words) return;
  uint64_t p = i / words;
  reinterpret_cast<W*>(slab + dst[p] * page_bytes)[i % words] = reinterpret_cast<const W*>(slab + src[p] * page_bytes)[i % words];
}

}

void attention_dense(const Geometry& g, const AttentionBatch& a, const void* k, const void* v) {
  run_attention(DenseKv{static_cast<const half*>(k), static_cast<const half*>(v), g.kv_heads, a.max_len, g.head_dim}, g, a);
}

void attention_paged(const Geometry& g, const AttentionBatch& a, const void* slab, uint32_t layer, const PageId* tables, uint32_t table_stride) {
  if (!std::has_single_bit(g.block_tokens)) throw std::invalid_argument("block_tokens must be a power of two");
  auto shift = static_cast<uint32_t>(std::countr_zero(g.block_tokens));
  uint64_t head_stride = uint64_t{g.block_tokens} * g.row_bytes();
  PagedKv kv{static_cast<const char*>(slab), tables, g.page_bytes(), g.page_offset(layer, 0, 0, 0), g.page_offset(layer, 1, 0, 0), head_stride, g.row_bytes(), table_stride, shift, g.block_tokens - 1};
  run_attention(kv, g, a);
}

void copy_pages(void* slab, const PageId* src, const PageId* dst, uint32_t n, uint64_t page_bytes) {
  if (!n) return;
  bool wide = page_bytes % 16 == 0;
  uint64_t total = n * (page_bytes / (wide ? 16 : 1));
  auto blocks = static_cast<unsigned>((total + kThreads - 1) / kThreads);
  if (wide) copy_words<uint4><<<blocks, kThreads>>>(static_cast<char*>(slab), src, dst, n, page_bytes);
  else copy_words<uint8_t><<<blocks, kThreads>>>(static_cast<char*>(slab), src, dst, n, page_bytes);
  check(cudaGetLastError());
}

}
