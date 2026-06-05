#include <cstddef>

#include "cuda_check.hpp"
#include "kvpager/kernels.h"

namespace kvpager {
namespace {

constexpr unsigned kThreads = 256;

struct Move {
  std::byte* slab;
  const PageId* table;
  std::byte* dense[2];
  uint64_t offset[2];
  uint64_t base;
  uint64_t page_bytes;
  uint64_t token_bytes;
  uint64_t head_stride;
  uint64_t row_bytes;
  uint32_t kv_heads;
  uint32_t block_tokens;
  uint32_t first;
  uint32_t count;
  bool to_slab;
};

template <class W>
__global__ void move_rows(Move m) {
  uint64_t i = uint64_t{blockIdx.x} * blockDim.x + threadIdx.x;
  uint64_t words = m.row_bytes / sizeof(W);
  uint64_t rows = uint64_t{m.kv_heads} * m.count;
  if (i >= 2 * rows * words) return;
  uint64_t r = i / words;
  auto kv = static_cast<uint32_t>(r / rows);
  auto h = static_cast<uint32_t>(r % rows / m.count);
  auto j = static_cast<uint32_t>(r % m.count);
  uint32_t t = m.first + j;
  uint64_t at = m.offset[kv] + h * m.head_stride;
  if (m.table) at += m.table[t / m.block_tokens] * m.page_bytes + (t % m.block_tokens) * m.row_bytes;
  else at += m.base + t * m.token_bytes;
  W* slab = reinterpret_cast<W*>(m.slab + at) + i % words;
  W* dense = reinterpret_cast<W*>(m.dense[kv] + (uint64_t{h} * m.count + j) * m.row_bytes) + i % words;
  if (m.to_slab) *slab = *dense;
  else *dense = *slab;
}

class CudaArena final : public Arena {
 public:
  CudaArena(uint64_t bytes, int device) : bytes_(bytes), device_(device) {
    check(cudaSetDevice(device));
    size_t free = 0;
    size_t total = 0;
    check(cudaMemGetInfo(&free, &total));
    // cudaMalloc succeeds past free VRAM and spills
    if (bytes > free) throw std::runtime_error("slab exceeds free device memory");
    check(cudaMalloc(&slab_, bytes));
  }

  ~CudaArena() override {
    cudaSetDevice(device_);
    cudaFree(slab_);
    cudaFree(table_);
  }

  CudaArena(const CudaArena&) = delete;
  CudaArena& operator=(const CudaArena&) = delete;

  Backend backend() const override { return Backend::Cuda; }
  uint64_t bytes() const override { return bytes_; }
  void* data() const override { return slab_; }

  void copy(uint64_t dst, uint64_t src, uint64_t n) override {
    check(cudaSetDevice(device_));
    check(cudaMemcpyAsync(slab_ + dst, slab_ + src, n, cudaMemcpyDeviceToDevice));
  }

  void copy_pages(std::span<const PageId> dst, std::span<const PageId> src, uint64_t page_bytes) override {
    // the copy engine is as fast for few or large pages
    if (dst.size() < 4 || page_bytes > uint64_t{1} << 20) {
      Arena::copy_pages(dst, src, page_bytes);
      return;
    }
    check(cudaSetDevice(device_));
    const PageId* ids = upload(src, dst);
    kvpager::copy_pages(slab_, ids, ids + src.size(), static_cast<uint32_t>(src.size()), page_bytes);
  }

  void write_kv(const Geometry& g, const SeqView& v, uint32_t layer, uint32_t first, uint32_t count, const void* k, const void* val) override {
    transfer(g, v, layer, first, count, const_cast<void*>(k), const_cast<void*>(val), true);
  }

  void read_kv(const Geometry& g, const SeqView& v, uint32_t layer, uint32_t first, uint32_t count, void* k, void* val) override { transfer(g, v, layer, first, count, k, val, false); }

  void sync() override {
    check(cudaSetDevice(device_));
    check(cudaDeviceSynchronize());
  }

 private:
  void transfer(const Geometry& g, const SeqView& v, uint32_t layer, uint32_t first, uint32_t count, void* k, void* val, bool to_slab) {
    if (!count) return;
    check(cudaSetDevice(device_));
    Move m{};
    m.slab = slab_;
    m.dense[0] = static_cast<std::byte*>(k);
    m.dense[1] = static_cast<std::byte*>(val);
    m.row_bytes = g.row_bytes();
    m.kv_heads = g.kv_heads;
    m.block_tokens = g.block_tokens;
    m.first = first;
    m.count = count;
    m.to_slab = to_slab;
    if (v.pages.empty()) {
      for (uint32_t kv = 0; kv < 2; ++kv) m.offset[kv] = g.token_offset(layer, kv, 0);
      m.base = v.base;
      m.token_bytes = g.token_bytes();
      m.head_stride = g.row_bytes();
    } else {
      for (uint32_t kv = 0; kv < 2; ++kv) m.offset[kv] = g.page_offset(layer, kv, 0, 0);
      m.table = upload(v.pages);
      m.page_bytes = g.page_bytes();
      m.head_stride = uint64_t{g.block_tokens} * g.row_bytes();
    }
    bool words = m.row_bytes % 4 == 0 && reinterpret_cast<uintptr_t>(k) % 4 == 0 && reinterpret_cast<uintptr_t>(val) % 4 == 0;
    uint64_t n = 2 * uint64_t{g.kv_heads} * count * (m.row_bytes / (words ? 4 : 1));
    auto blocks = static_cast<unsigned>((n + kThreads - 1) / kThreads);
    if (words) move_rows<uint32_t><<<blocks, kThreads>>>(m);
    else move_rows<uint8_t><<<blocks, kThreads>>>(m);
    check(cudaGetLastError());
  }

  const PageId* upload(std::span<const PageId> a, std::span<const PageId> b = {}) {
    size_t n = a.size() + b.size();
    if (n > slots_) {
      check(cudaDeviceSynchronize());
      check(cudaFree(table_));
      table_ = nullptr;
      slots_ = 2 * n;
      check(cudaMalloc(&table_, slots_ * sizeof(PageId)));
    }
    check(cudaMemcpyAsync(table_, a.data(), a.size_bytes(), cudaMemcpyHostToDevice));
    if (!b.empty()) check(cudaMemcpyAsync(table_ + a.size(), b.data(), b.size_bytes(), cudaMemcpyHostToDevice));
    return table_;
  }

  uint64_t bytes_;
  int device_;
  std::byte* slab_ = nullptr;
  PageId* table_ = nullptr;
  size_t slots_ = 0;
};

}

std::unique_ptr<Arena> make_cuda_arena(uint64_t bytes, int device) {
  return std::make_unique<CudaArena>(bytes, device);
}

}
