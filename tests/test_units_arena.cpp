#include <gtest/gtest.h>

#include <algorithm>
#include <cstring>
#include <numeric>
#include <vector>

#include "kvpager/kvpager.h"

using namespace kvpager;

namespace {

constexpr Geometry kGeom{3, 2, 4, 2, 4};

std::vector<uint8_t> dense(uint32_t count, uint8_t salt) {
  std::vector<uint8_t> v(kGeom.kv_heads * count * kGeom.row_bytes());
  std::iota(v.begin(), v.end(), salt);
  return v;
}

void check_rows(const uint8_t* slab, const SeqView& view, uint32_t layer, uint32_t first, uint32_t count, const std::vector<uint8_t>& k, const std::vector<uint8_t>& val) {
  uint64_t row = kGeom.row_bytes();
  for (uint32_t kv = 0; kv < 2; ++kv) {
    const auto& src = kv ? val : k;
    for (uint32_t h = 0; h < kGeom.kv_heads; ++h) {
      for (uint32_t i = 0; i < count; ++i) {
        uint32_t t = first + i;
        uint64_t at = view.pages.empty() ? view.base + t * kGeom.token_bytes() + kGeom.token_offset(layer, kv, h) : view.pages[t / 4] * kGeom.page_bytes() + kGeom.page_offset(layer, kv, h, t % 4);
        EXPECT_EQ(std::memcmp(slab + at, src.data() + (h * count + i) * row, row), 0) << "kv " << kv << " head " << h << " token " << t;
      }
    }
  }
}

TEST(HostArena, WritesAndReadsPagedRows) {
  auto arena = make_host_arena(16 * kGeom.page_bytes());
  std::vector<PageId> pages{5, 2, 9};
  SeqView view{11, 12, 0, pages};
  auto k = dense(9, 1);
  auto val = dense(9, 100);
  arena->write_kv(kGeom, view, 2, 2, 9, k.data(), val.data());
  check_rows(static_cast<const uint8_t*>(arena->data()), view, 2, 2, 9, k, val);
  std::vector<uint8_t> k2(k.size()), val2(val.size());
  arena->read_kv(kGeom, view, 2, 2, 9, k2.data(), val2.data());
  EXPECT_EQ(k, k2);
  EXPECT_EQ(val, val2);
}

TEST(HostArena, WritesAndReadsContiguousRows) {
  auto arena = make_host_arena(32 * kGeom.token_bytes());
  SeqView view{10, 16, 3 * kGeom.token_bytes(), {}};
  auto k = dense(7, 3);
  auto val = dense(7, 77);
  arena->write_kv(kGeom, view, 1, 3, 7, k.data(), val.data());
  check_rows(static_cast<const uint8_t*>(arena->data()), view, 1, 3, 7, k, val);
  std::vector<uint8_t> k2(k.size()), val2(val.size());
  arena->read_kv(kGeom, view, 1, 3, 7, k2.data(), val2.data());
  EXPECT_EQ(k, k2);
  EXPECT_EQ(val, val2);
}

TEST(HostArena, CopiesBytes) {
  auto arena = make_host_arena(64);
  auto* p = static_cast<uint8_t*>(arena->data());
  std::iota(p, p + 16, 1);
  arena->copy(40, 0, 16);
  EXPECT_EQ(std::memcmp(p, p + 40, 16), 0);
  EXPECT_EQ(arena->bytes(), 64u);
}

TEST(NullArena, AcceptsEverything) {
  auto arena = make_null_arena(uint64_t{1} << 40);
  EXPECT_EQ(arena->data(), nullptr);
  EXPECT_EQ(arena->bytes(), uint64_t{1} << 40);
  arena->copy(0, 1, 100);
  arena->write_kv(kGeom, {}, 0, 0, 0, nullptr, nullptr);
  arena->sync();
}

TEST(CudaArena, ThrowsWithoutCuda) {
#ifdef KVPAGER_HAS_CUDA
  GTEST_SKIP() << "CUDA build";
#else
  EXPECT_THROW(make_cuda_arena(1024, 0), std::runtime_error);
#endif
}

}
