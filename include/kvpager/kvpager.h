#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string_view>

#include "kvpager/stats.h"

namespace kvpager {

using Token = uint32_t;
using SeqId = uint32_t;
using PageId = uint32_t;

struct Geometry {
  uint32_t layers = 0;
  uint32_t kv_heads = 0;
  uint32_t head_dim = 0;
  uint32_t dtype_bytes = 2;
  uint32_t block_tokens = 16;

  constexpr uint64_t row_bytes() const { return uint64_t{head_dim} * dtype_bytes; }
  constexpr uint64_t token_bytes() const { return 2 * uint64_t{layers} * kv_heads * row_bytes(); }
  constexpr uint64_t page_bytes() const { return token_bytes() * block_tokens; }
  constexpr uint64_t page_offset(uint32_t layer, uint32_t kv, uint32_t head, uint32_t slot) const {
    return (((uint64_t{layer} * 2 + kv) * kv_heads + head) * block_tokens + slot) * row_bytes();
  }
  constexpr uint64_t token_offset(uint32_t layer, uint32_t kv, uint32_t head) const {
    return ((uint64_t{layer} * 2 + kv) * kv_heads + head) * row_bytes();
  }
};

enum class Policy : uint8_t { ContigReserve, ContigRealloc, Paged, PagedPrefix, PagedCow, PagedPrefixCow };

constexpr bool is_paged(Policy p) { return p >= Policy::Paged; }
constexpr bool has_prefix(Policy p) { return p == Policy::PagedPrefix || p == Policy::PagedPrefixCow; }
constexpr bool has_cow(Policy p) { return p == Policy::PagedCow || p == Policy::PagedPrefixCow; }

constexpr std::string_view to_string(Policy p) {
  switch (p) {
    case Policy::ContigReserve: return "contig_reserve";
    case Policy::ContigRealloc: return "contig_realloc";
    case Policy::Paged: return "paged";
    case Policy::PagedPrefix: return "paged_prefix";
    case Policy::PagedCow: return "paged_cow";
    case Policy::PagedPrefixCow: return "kvpager";
  }
  return "";
}

struct Config {
  Geometry geom;
  Policy policy = Policy::PagedPrefixCow;
  uint64_t pool_bytes = 0;
  uint32_t max_seq_tokens = 0;
  bool keep_cached = true;
  uint32_t hash_bits = 64;
  uint32_t realloc_min_tokens = 0;
  uint32_t realloc_growth_pct = 100;
  uint32_t realloc_round_tokens = 1;
  bool best_fit = false;
};

enum class Status : uint8_t { Ok, OutOfMemory, TooLong, BadSeq };

struct SeqView {
  uint32_t tokens = 0;
  uint32_t capacity = 0;
  uint64_t base = 0;
  std::span<const PageId> pages;
};

enum class Backend : uint8_t { Null, Host, Cuda };

class Arena {
 public:
  virtual ~Arena() = default;

  virtual Backend backend() const = 0;
  virtual uint64_t bytes() const = 0;
  virtual void* data() const = 0;
  virtual void copy(uint64_t dst, uint64_t src, uint64_t n) = 0;
  virtual void write_kv(const Geometry& g, const SeqView& v, uint32_t layer, uint32_t first, uint32_t count, const void* k, const void* val) = 0;
  virtual void read_kv(const Geometry& g, const SeqView& v, uint32_t layer, uint32_t first, uint32_t count, void* k, void* val) = 0;
  virtual void sync() = 0;
  virtual void copy_pages(std::span<const PageId> dst, std::span<const PageId> src, uint64_t page_bytes) {
    for (size_t i = 0; i < dst.size(); ++i) copy(dst[i] * page_bytes, src[i] * page_bytes, page_bytes);
  }
};

class Manager {
 public:
  virtual ~Manager() = default;

  virtual const Config& config() const = 0;
  virtual Status create(uint32_t reserve_tokens, SeqId* out) = 0;
  virtual Status fork(SeqId parent, uint32_t reserve_tokens, SeqId* out) = 0;
  virtual Status release(SeqId seq) = 0;
  virtual uint32_t match_prefix(SeqId seq, std::span<const Token> toks) = 0;
  virtual Status append(SeqId seq, std::span<const Token> toks, bool seal) = 0;
  virtual Status seal(SeqId seq) = 0;
  virtual SeqView view(SeqId seq) const = 0;
  virtual Stats stats() const = 0;
};

std::unique_ptr<Arena> make_null_arena(uint64_t bytes);
std::unique_ptr<Arena> make_host_arena(uint64_t bytes);
std::unique_ptr<Arena> make_cuda_arena(uint64_t bytes, int device);
std::unique_ptr<Manager> make_manager(const Config& cfg, Arena& arena);

}
