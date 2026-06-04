#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "cuda_check.hpp"
#include "kvpager/kernels.h"

using namespace kvpager;

namespace {

struct Model {
  const char* name;
  Geometry geom;
  uint32_t q_heads;
};

// the 8B shape keeps only 4 layers so the slab fits
constexpr Model kAttentionModels[] = {{"g0_qwen25_05b", {24, 2, 64, 2, 16}, 14}, {"llama31_8b_shape_4layers", {4, 8, 128, 2, 16}, 32}};
constexpr Model kCopyModels[] = {{"g0_qwen25_05b", {24, 2, 64, 2, 16}, 14}, {"llama31_8b_shape", {32, 8, 128, 2, 16}, 32}};
constexpr uint32_t kBlocks[] = {8, 16, 32, 64};
constexpr uint32_t kBatches[] = {1, 8, 32};
constexpr uint32_t kLengths[] = {256, 1024, 4096};
constexpr uint32_t kMaxBatch = 32;
constexpr uint32_t kMaxLen = 4096;

void* device_alloc(size_t n) {
  void* p = nullptr;
  check(cudaMalloc(&p, n));
  return p;
}

void fill_halves(void* dst, size_t n, std::mt19937& rng) {
  std::vector<half> chunk(1 << 20);
  std::uniform_real_distribution<float> d(-2, 2);
  for (auto& x : chunk) x = __float2half(d(rng));
  for (size_t at = 0; at < n; at += chunk.size()) {
    size_t m = std::min(chunk.size(), n - at);
    check(cudaMemcpy(static_cast<half*>(dst) + at, chunk.data(), m * sizeof(half), cudaMemcpyHostToDevice));
  }
}

class Events {
 public:
  explicit Events(size_t n) : ev_(2 * n) {
    for (auto& e : ev_) check(cudaEventCreate(&e));
  }

  ~Events() {
    for (auto& e : ev_) cudaEventDestroy(e);
  }

  Events(const Events&) = delete;
  Events& operator=(const Events&) = delete;

  template <class F>
  void time(size_t i, F&& f) {
    check(cudaEventRecord(ev_[2 * i]));
    f();
    check(cudaEventRecord(ev_[2 * i + 1]));
  }

  std::vector<double> microseconds() {
    check(cudaDeviceSynchronize());
    std::vector<double> out(ev_.size() / 2);
    for (size_t i = 0; i < out.size(); ++i) {
      float ms = 0;
      check(cudaEventElapsedTime(&ms, ev_[2 * i], ev_[2 * i + 1]));
      out[i] = 1e3 * ms;
    }
    return out;
  }

 private:
  std::vector<cudaEvent_t> ev_;
};

template <class F>
void warm(int ms, F&& f) {
  auto end = std::chrono::steady_clock::now() + std::chrono::milliseconds(ms);
  while (std::chrono::steady_clock::now() < end) {
    f();
    check(cudaDeviceSynchronize());
  }
}

std::string summary(std::vector<double> us, double per) {
  std::sort(us.begin(), us.end());
  char out[96];
  std::snprintf(out, sizeof out, "%zu,%.3f,%.3f,%.3f", us.size(), us[(us.size() - 1) / 2] / per, us[(us.size() - 1) * 99 / 100] / per, us[0] / per);
  return out;
}

void attention(int reps, int warmup_ms, int run) {
  std::printf("sweep,variant,geometry,layers,kv_heads,q_heads,head_dim,block_tokens,batch,len,page_order,run,reps,median_us,p99_us,min_us\n");
  std::mt19937 rng(1);
  for (const Model& model : kAttentionModels) {
    Geometry g = model.geom;
    uint32_t layer = g.layers / 2;
    size_t per_seq = size_t{g.kv_heads} * kMaxLen * g.head_dim;
    void* k = device_alloc(kMaxBatch * per_seq * sizeof(half));
    void* v = device_alloc(kMaxBatch * per_seq * sizeof(half));
    void* q = device_alloc(size_t{kMaxBatch} * model.q_heads * g.head_dim * sizeof(half));
    fill_halves(k, kMaxBatch * per_seq, rng);
    fill_halves(v, kMaxBatch * per_seq, rng);
    fill_halves(q, size_t{kMaxBatch} * model.q_heads * g.head_dim, rng);
    auto* out = static_cast<float*>(device_alloc(size_t{kMaxBatch} * model.q_heads * g.head_dim * sizeof(float)));
    auto* check_out = static_cast<float*>(device_alloc(size_t{kMaxBatch} * model.q_heads * g.head_dim * sizeof(float)));
    auto* lengths = static_cast<uint32_t*>(device_alloc(kMaxBatch * sizeof(uint32_t)));
    for (uint32_t b : kBlocks) {
      g.block_tokens = b;
      uint32_t blocks = kMaxLen / b;
      for (const char* order : {"random", "sequential"}) {
        if (std::strcmp(order, "sequential") == 0 && b != 16) continue;
        std::vector<PageId> table(size_t{kMaxBatch} * blocks);
        std::iota(table.begin(), table.end(), 0);
        if (std::strcmp(order, "random") == 0) std::shuffle(table.begin(), table.end(), rng);
        auto arena = make_cuda_arena(table.size() * g.page_bytes(), 0);
        for (uint32_t s = 0; s < kMaxBatch; ++s) {
          SeqView view{kMaxLen, kMaxLen, 0, std::span<const PageId>(table.data() + size_t{s} * blocks, blocks)};
          arena->write_kv(g, view, layer, 0, kMaxLen, static_cast<half*>(k) + s * per_seq, static_cast<half*>(v) + s * per_seq);
        }
        auto* pages = static_cast<PageId*>(device_alloc(table.size() * sizeof(PageId)));
        check(cudaMemcpy(pages, table.data(), table.size() * sizeof(PageId), cudaMemcpyHostToDevice));
        for (uint32_t batch : kBatches) {
          for (uint32_t len : kLengths) {
            std::vector<uint32_t> lens(batch, len);
            check(cudaMemcpy(lengths, lens.data(), batch * sizeof(uint32_t), cudaMemcpyHostToDevice));
            AttentionBatch dense{batch, model.q_heads, kMaxLen, q, lengths, out};
            AttentionBatch paged = dense;
            paged.out = check_out;
            auto run_dense = [&] { attention_dense(g, dense, k, v); };
            auto run_paged = [&] { attention_paged(g, paged, arena->data(), layer, pages, blocks); };
            warm(warmup_ms, [&] {
              run_dense();
              run_paged();
            });
            Events a(reps);
            Events c(reps);
            for (int i = 0; i < reps; ++i) {
              if (rng() % 2) {
                a.time(i, run_dense);
                c.time(i, run_paged);
              } else {
                c.time(i, run_paged);
                a.time(i, run_dense);
              }
            }
            auto ta = a.microseconds();
            auto tc = c.microseconds();
            size_t n = size_t{batch} * model.q_heads * g.head_dim;
            std::vector<float> x(n);
            std::vector<float> y(n);
            check(cudaMemcpy(x.data(), out, n * sizeof(float), cudaMemcpyDeviceToHost));
            check(cudaMemcpy(y.data(), check_out, n * sizeof(float), cudaMemcpyDeviceToHost));
            if (x != y) {
              std::fprintf(stderr, "paged and contiguous outputs differ\n");
              std::exit(1);
            }
            for (auto [variant, us] : {std::pair{"contiguous_dense", &ta}, std::pair{"paged", &tc}}) {
              std::printf("attention,%s,%s,%u,%u,%u,%u,%u,%u,%u,%s,%d,%s\n", variant, model.name, g.layers, g.kv_heads, model.q_heads, g.head_dim, b, batch, len, order, run, summary(*us, 1).c_str());
            }
            std::fflush(stdout);
          }
        }
        check(cudaFree(pages));
      }
    }
    for (void* p : {k, v, q, static_cast<void*>(out), static_cast<void*>(check_out), static_cast<void*>(lengths)}) check(cudaFree(p));
  }
}

void copy(int reps, int warmup_ms, int run) {
  std::printf("sweep,variant,geometry,layers,kv_heads,head_dim,block_tokens,page_bytes,pages_per_sample,run,reps,median_us_per_page,p99_us_per_page,min_us_per_page\n");
  std::mt19937 rng(2);
  constexpr uint32_t kBatch = 64;
  for (const Model& model : kCopyModels) {
    for (uint32_t b : kBlocks) {
      Geometry g = model.geom;
      g.block_tokens = b;
      auto pairs = static_cast<uint32_t>(std::max<uint64_t>(kBatch, (uint64_t{1} << 30) / g.page_bytes() / 2));
      auto arena = make_cuda_arena(2 * pairs * g.page_bytes(), 0);
      fill_halves(arena->data(), arena->bytes() / sizeof(half), rng);
      std::vector<PageId> order(2 * pairs);
      std::iota(order.begin(), order.end(), 0);
      std::shuffle(order.begin(), order.end(), rng);
      auto* ids = static_cast<PageId*>(device_alloc(order.size() * sizeof(PageId)));
      check(cudaMemcpy(ids, order.data(), order.size() * sizeof(PageId), cudaMemcpyHostToDevice));
      for (uint32_t n : {1u, 2u, 4u, 8u, kBatch}) {
        for (const char* variant : {"memcpy", "kernel", "arena"}) {
          uint32_t at = 0;
          // rotate pages so copies miss the GPU cache
          auto once = [&] {
            at = at + n > pairs - n ? 0 : at + n;
            if (std::strcmp(variant, "kernel") == 0) {
              copy_pages(arena->data(), ids + at, ids + pairs + at, n, g.page_bytes());
            } else if (std::strcmp(variant, "arena") == 0) {
              arena->copy_pages(std::span<const PageId>(order).subspan(pairs + at, n), std::span<const PageId>(order).subspan(at, n), g.page_bytes());
            } else {
              for (uint32_t i = at; i < at + n; ++i) arena->copy(order[pairs + i] * g.page_bytes(), order[i] * g.page_bytes(), g.page_bytes());
            }
          };
          warm(warmup_ms, once);
          Events e(reps);
          for (int i = 0; i < reps; ++i) e.time(i, once);
          std::printf("copy,%s,%s,%u,%u,%u,%u,%llu,%u,%d,%s\n", variant, model.name, g.layers, g.kv_heads, g.head_dim, b, static_cast<unsigned long long>(g.page_bytes()), n, run, summary(e.microseconds(), n).c_str());
          std::fflush(stdout);
        }
      }
      check(cudaFree(ids));
    }
  }
}

void report_memory(const char* stage) {
  size_t free = 0;
  size_t total = 0;
  check(cudaMemGetInfo(&free, &total));
  std::printf("%s,%zu,%zu\n", stage, free, total);
  std::fflush(stdout);
}

void footprint(size_t mib, int hold) {
  check(cudaSetDevice(0));
  void* warm = device_alloc(1);
  check(cudaFree(warm));
  std::printf("stage,free_bytes,total_bytes\n");
  report_memory("before");
  {
    auto arena = make_cuda_arena(mib << 20, 0);
    check(cudaMemset(arena->data(), 0, arena->bytes()));
    arena->sync();
    report_memory("allocated");
    std::this_thread::sleep_for(std::chrono::seconds(hold));
  }
  report_memory("released");
}

int number(int argc, char** argv, const char* flag, int fallback) {
  for (int i = 2; i + 1 < argc; ++i) {
    if (std::strcmp(argv[i], flag) == 0) return std::atoi(argv[i + 1]);
  }
  return fallback;
}

}

int main(int argc, char** argv) {
  std::string mode = argc > 1 ? argv[1] : "";
  int warmup = number(argc, argv, "--warmup-ms", 200);
  int run = number(argc, argv, "--run", 0);
  try {
    if (mode == "attention") attention(number(argc, argv, "--reps", 100), warmup, run);
    else if (mode == "copy") copy(number(argc, argv, "--reps", 200), warmup, run);
    else if (mode == "footprint") footprint(number(argc, argv, "--mib", 4096), number(argc, argv, "--hold", 10));
    else {
      std::fprintf(stderr, "usage: %s attention|copy [--reps N] [--warmup-ms N] [--run ID]\n       %s footprint [--mib N] [--hold SECONDS]\n", argv[0], argv[0]);
      return 2;
    }
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
  return 0;
}
