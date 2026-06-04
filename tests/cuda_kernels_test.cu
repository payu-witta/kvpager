#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <numeric>
#include <random>
#include <vector>

#include "cuda_check.hpp"
#include "kvpager/kernels.h"

using namespace kvpager;

namespace {

template <class T>
struct Buffer {
  T* p = nullptr;
  size_t n;

  explicit Buffer(size_t n) : n(n) {
    check(cudaMalloc(&p, n * sizeof(T)));
    check(cudaMemset(p, 0, n * sizeof(T)));
  }

  explicit Buffer(const std::vector<T>& host) : Buffer(host.size()) { check(cudaMemcpy(p, host.data(), n * sizeof(T), cudaMemcpyHostToDevice)); }

  ~Buffer() { cudaFree(p); }

  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;

  std::vector<T> host() const {
    std::vector<T> out(n);
    check(cudaMemcpy(out.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
    return out;
  }
};

std::vector<uint8_t> bytes(size_t n, std::mt19937& rng) {
  std::vector<uint8_t> v(n);
  for (auto& x : v) x = static_cast<uint8_t>(rng());
  return v;
}

std::vector<half> halves(size_t n, std::mt19937& rng) {
  std::uniform_real_distribution<float> d(-2, 2);
  std::vector<half> v(n);
  for (auto& x : v) x = __float2half(d(rng));
  return v;
}

std::vector<PageId> shuffled_pages(size_t n, std::mt19937& rng) {
  std::vector<PageId> v(n);
  std::iota(v.begin(), v.end(), 0);
  std::shuffle(v.begin(), v.end(), rng);
  return v;
}

std::vector<uint8_t> slab_bytes(const Arena& a) {
  std::vector<uint8_t> out(a.bytes());
  check(cudaMemcpy(out.data(), a.data(), out.size(), cudaMemcpyDeviceToHost));
  return out;
}

TEST(Cuda, RefusesASlabLargerThanFreeMemory) {
  size_t free = 0;
  size_t total = 0;
  check(cudaMemGetInfo(&free, &total));
  EXPECT_THROW(make_cuda_arena(free + (size_t{1} << 30), 0), std::runtime_error);
}

TEST(Cuda, CopiesBytesInsideTheSlab) {
  std::mt19937 rng(1);
  auto arena = make_cuda_arena(1 << 20, 0);
  auto data = bytes(1 << 20, rng);
  check(cudaMemcpy(arena->data(), data.data(), data.size(), cudaMemcpyHostToDevice));
  arena->copy(512 << 10, 4096, 256 << 10);
  arena->sync();
  std::copy_n(data.begin() + 4096, 256 << 10, data.begin() + (512 << 10));
  EXPECT_EQ(slab_bytes(*arena), data);
}

class CudaLayout : public ::testing::TestWithParam<Geometry> {};

TEST_P(CudaLayout, KvTransfersMatchTheHostArena) {
  Geometry g = GetParam();
  std::mt19937 rng(2);
  constexpr uint32_t kPages = 12;
  uint64_t size = kPages * g.page_bytes();
  auto host = make_host_arena(size);
  auto gpu = make_cuda_arena(size, 0);
  check(cudaMemset(gpu->data(), 0, size));
  auto pages = shuffled_pages(kPages, rng);
  pages.resize(7);
  uint32_t len = 7 * g.block_tokens;
  SeqView paged{len, len, 0, pages};
  SeqView contig{len, len, 3 * g.token_bytes(), {}};
  for (const SeqView& view : {paged, contig}) {
    for (uint32_t trial = 0; trial < 6; ++trial) {
      uint32_t layer = rng() % g.layers;
      uint32_t first = rng() % len;
      uint32_t count = 1 + rng() % (len - first);
      size_t n = g.kv_heads * count * g.row_bytes();
      auto k = bytes(n, rng);
      auto val = bytes(n, rng);
      host->write_kv(g, view, layer, first, count, k.data(), val.data());
      Buffer<uint8_t> dk(k);
      Buffer<uint8_t> dv(val);
      gpu->write_kv(g, view, layer, first, count, dk.p, dv.p);
      gpu->sync();
      auto mirror = static_cast<const uint8_t*>(host->data());
      ASSERT_EQ(slab_bytes(*gpu), std::vector<uint8_t>(mirror, mirror + size)) << "trial " << trial;
      Buffer<uint8_t> rk(n);
      Buffer<uint8_t> rv(n);
      gpu->read_kv(g, view, layer, first, count, rk.p, rv.p);
      gpu->sync();
      ASSERT_EQ(rk.host(), k) << "trial " << trial;
      ASSERT_EQ(rv.host(), val) << "trial " << trial;
    }
  }
}

INSTANTIATE_TEST_SUITE_P(Geometries, CudaLayout, ::testing::Values(Geometry{3, 2, 4, 2, 4}, Geometry{2, 2, 3, 1, 5}, Geometry{1, 8, 128, 2, 16}));

class CudaCopyPages : public ::testing::TestWithParam<Geometry> {};

TEST_P(CudaCopyPages, KernelAndArenaMatchHostCopies) {
  Geometry g = GetParam();
  std::mt19937 rng(3);
  constexpr uint32_t kPages = 32;
  auto arena = make_cuda_arena(kPages * g.page_bytes(), 0);
  for (uint32_t n : {16u, 16u, 1u, 7u}) {
    bool kernel = rng() % 2;
    auto data = bytes(kPages * g.page_bytes(), rng);
    check(cudaMemcpy(arena->data(), data.data(), data.size(), cudaMemcpyHostToDevice));
    auto order = shuffled_pages(kPages, rng);
    std::vector<PageId> src(order.begin(), order.begin() + n);
    std::vector<PageId> dst(order.begin() + kPages / 2, order.begin() + kPages / 2 + n);
    Buffer<PageId> dsrc(src);
    Buffer<PageId> ddst(dst);
    if (kernel) copy_pages(arena->data(), dsrc.p, ddst.p, n, g.page_bytes());
    else arena->copy_pages(dst, src, g.page_bytes());
    arena->sync();
    for (uint32_t i = 0; i < n; ++i) std::copy_n(data.begin() + src[i] * g.page_bytes(), g.page_bytes(), data.begin() + dst[i] * g.page_bytes());
    ASSERT_EQ(slab_bytes(*arena), data) << "n " << n << " kernel " << kernel;
  }
}

TEST(Cuda, PagedForkCopiesEveryPage) {
  std::mt19937 rng(5);
  Config cfg;
  cfg.geom = {2, 2, 16, 2, 4};
  cfg.policy = Policy::Paged;
  cfg.pool_bytes = 64 * cfg.geom.page_bytes();
  auto arena = make_cuda_arena(cfg.pool_bytes, 0);
  auto m = make_manager(cfg, *arena);
  constexpr uint32_t kLen = 30;
  std::vector<Token> toks(kLen, 1);
  SeqId parent = 0;
  SeqId child = 0;
  ASSERT_EQ(m->create(0, &parent), Status::Ok);
  ASSERT_EQ(m->append(parent, toks, true), Status::Ok);
  size_t n = cfg.geom.kv_heads * kLen * cfg.geom.row_bytes();
  std::vector<std::vector<uint8_t>> want;
  for (uint32_t layer = 0; layer < cfg.geom.layers; ++layer) {
    want.push_back(bytes(n, rng));
    want.push_back(bytes(n, rng));
    Buffer<uint8_t> k(want[2 * layer]);
    Buffer<uint8_t> v(want[2 * layer + 1]);
    arena->write_kv(cfg.geom, m->view(parent), layer, 0, kLen, k.p, v.p);
    arena->sync();
  }
  ASSERT_EQ(m->fork(parent, 0, &child), Status::Ok);
  for (uint32_t layer = 0; layer < cfg.geom.layers; ++layer) {
    Buffer<uint8_t> k(n);
    Buffer<uint8_t> v(n);
    arena->read_kv(cfg.geom, m->view(child), layer, 0, kLen, k.p, v.p);
    arena->sync();
    EXPECT_EQ(k.host(), want[2 * layer]) << "layer " << layer;
    EXPECT_EQ(v.host(), want[2 * layer + 1]) << "layer " << layer;
  }
}

INSTANTIATE_TEST_SUITE_P(Geometries, CudaCopyPages, ::testing::Values(Geometry{1, 2, 64, 2, 16}, Geometry{1, 1, 3, 1, 5}));

struct Shape {
  uint32_t kv_heads;
  uint32_t head_dim;
  uint32_t q_heads;
  uint32_t block_tokens;
};

std::vector<double> reference(const Shape& s, const std::vector<half>& q, const std::vector<half>& k, const std::vector<half>& v, const std::vector<uint32_t>& len, uint32_t max_len) {
  std::vector<double> out(len.size() * s.q_heads * s.head_dim);
  for (size_t b = 0; b < len.size(); ++b) {
    for (uint32_t h = 0; h < s.q_heads; ++h) {
      uint32_t kvh = h / (s.q_heads / s.kv_heads);
      std::vector<double> score(len[b]);
      for (uint32_t t = 0; t < len[b]; ++t) {
        double dot = 0;
        for (uint32_t d = 0; d < s.head_dim; ++d) dot += double{__half2float(q[(b * s.q_heads + h) * s.head_dim + d])} * __half2float(k[((b * s.kv_heads + kvh) * max_len + t) * s.head_dim + d]);
        score[t] = dot / std::sqrt(double(s.head_dim));
      }
      if (score.empty()) continue;
      double top = *std::max_element(score.begin(), score.end());
      double den = 0;
      for (double& x : score) den += x = std::exp(x - top);
      for (uint32_t d = 0; d < s.head_dim; ++d) {
        double num = 0;
        for (uint32_t t = 0; t < len[b]; ++t) num += score[t] * __half2float(v[((b * s.kv_heads + kvh) * max_len + t) * s.head_dim + d]);
        out[(b * s.q_heads + h) * s.head_dim + d] = num / den;
      }
    }
  }
  return out;
}

class CudaAttention : public ::testing::TestWithParam<Shape> {};

TEST_P(CudaAttention, DenseAndPagedMatchTheCpuReference) {
  Shape s = GetParam();
  std::mt19937 rng(4);
  constexpr uint32_t kMaxLen = 320;
  std::vector<uint32_t> len{1, 0, kMaxLen, 1 + static_cast<uint32_t>(rng() % kMaxLen), 1 + static_cast<uint32_t>(rng() % kMaxLen)};
  auto batch = static_cast<uint32_t>(len.size());
  Geometry g{2, s.kv_heads, s.head_dim, 2, s.block_tokens};
  size_t per_seq = size_t{s.kv_heads} * kMaxLen * s.head_dim;
  auto q = halves(batch * s.q_heads * s.head_dim, rng);
  auto k = halves(batch * per_seq, rng);
  auto v = halves(batch * per_seq, rng);
  Buffer<half> dq(q);
  Buffer<half> dk(k);
  Buffer<half> dv(v);
  Buffer<uint32_t> dlen(len);
  Buffer<float> dense(batch * s.q_heads * s.head_dim);
  Buffer<float> paged(batch * s.q_heads * s.head_dim);
  uint32_t blocks = (kMaxLen + s.block_tokens - 1) / s.block_tokens;
  auto table = shuffled_pages(size_t{batch} * blocks, rng);
  auto arena = make_cuda_arena(table.size() * g.page_bytes(), 0);
  for (uint32_t b = 0; b < batch; ++b) {
    SeqView view{kMaxLen, blocks * s.block_tokens, 0, std::span<const PageId>(table.data() + size_t{b} * blocks, blocks)};
    arena->write_kv(g, view, 1, 0, kMaxLen, dk.p + b * per_seq, dv.p + b * per_seq);
  }
  Buffer<PageId> dtable(table);
  AttentionBatch a{batch, s.q_heads, kMaxLen, dq.p, dlen.p, dense.p};
  attention_dense(g, a, dk.p, dv.p);
  a.out = paged.p;
  attention_paged(g, a, arena->data(), 1, dtable.p, blocks);
  arena->sync();
  auto want = reference(s, q, k, v, len, kMaxLen);
  auto got = dense.host();
  EXPECT_EQ(got, paged.host());
  double worst = 0;
  for (size_t i = 0; i < want.size(); ++i) worst = std::max(worst, std::abs(got[i] - want[i]));
  RecordProperty("max_abs_error", ::testing::PrintToString(worst));
  EXPECT_LE(worst, 1e-4);
}

INSTANTIATE_TEST_SUITE_P(Shapes, CudaAttention, ::testing::Values(Shape{1, 8, 1, 1}, Shape{2, 64, 14, 16}, Shape{8, 128, 32, 16}, Shape{2, 40, 4, 8}, Shape{4, 256, 4, 32}));

}
