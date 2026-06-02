#include <cstddef>
#include <cstring>
#include <stdexcept>
#include <vector>

#include "layout.hpp"

namespace kvpager {
namespace {

class NullArena final : public Arena {
 public:
  explicit NullArena(uint64_t bytes) : bytes_(bytes) {}

  Backend backend() const override { return Backend::Null; }
  uint64_t bytes() const override { return bytes_; }
  void* data() const override { return nullptr; }
  void copy(uint64_t, uint64_t, uint64_t) override {}
  void write_kv(const Geometry&, const SeqView&, uint32_t, uint32_t, uint32_t, const void*, const void*) override {}
  void read_kv(const Geometry&, const SeqView&, uint32_t, uint32_t, uint32_t, void*, void*) override {}
  void sync() override {}

 private:
  uint64_t bytes_;
};

class HostArena final : public Arena {
 public:
  explicit HostArena(uint64_t bytes) : slab_(bytes) {}

  Backend backend() const override { return Backend::Host; }
  uint64_t bytes() const override { return slab_.size(); }
  void* data() const override { return const_cast<std::byte*>(slab_.data()); }
  void copy(uint64_t dst, uint64_t src, uint64_t n) override { std::memcpy(slab_.data() + dst, slab_.data() + src, n); }

  void write_kv(const Geometry& g, const SeqView& v, uint32_t layer, uint32_t first, uint32_t count, const void* k, const void* val) override {
    const std::byte* src[] = {static_cast<const std::byte*>(k), static_cast<const std::byte*>(val)};
    for_each_row_run(g, v, layer, first, count, [&](uint64_t slab, uint64_t dense, uint64_t n, uint32_t kv) { std::memcpy(slab_.data() + slab, src[kv] + dense, n); });
  }

  void read_kv(const Geometry& g, const SeqView& v, uint32_t layer, uint32_t first, uint32_t count, void* k, void* val) override {
    std::byte* dst[] = {static_cast<std::byte*>(k), static_cast<std::byte*>(val)};
    for_each_row_run(g, v, layer, first, count, [&](uint64_t slab, uint64_t dense, uint64_t n, uint32_t kv) { std::memcpy(dst[kv] + dense, slab_.data() + slab, n); });
  }

  void sync() override {}

 private:
  std::vector<std::byte> slab_;
};

}

std::unique_ptr<Arena> make_null_arena(uint64_t bytes) {
  return std::make_unique<NullArena>(bytes);
}

std::unique_ptr<Arena> make_host_arena(uint64_t bytes) {
  return std::make_unique<HostArena>(bytes);
}

#ifndef KVPAGER_HAS_CUDA
std::unique_ptr<Arena> make_cuda_arena(uint64_t, int) {
  throw std::runtime_error("kvpager was built without CUDA");
}
#endif

}
