#include <algorithm>
#include <vector>

#include "managers.hpp"

namespace kvpager {
namespace {

struct Extent {
  uint64_t start;
  uint64_t len;
};

struct Seq {
  uint64_t base = 0;
  uint64_t cap = 0;
  uint32_t len = 0;
  bool live = false;
};

class ContigManager final : public Manager {
 public:
  ContigManager(const Config& cfg, Arena& arena) : cfg_(cfg), arena_(arena), token_bytes_(cfg.geom.token_bytes()), total_(cfg.pool_bytes / token_bytes_), reserve_(cfg.policy == Policy::ContigReserve) {
    free_.push_back({0, total_});
  }

  const Config& config() const override { return cfg_; }

  Status create(uint32_t reserve, SeqId* out) override {
    uint64_t cap = 0;
    if (reserve_) cap = reserved_cap(reserve);
    else if (reserve) cap = clamp(round(std::max(reserve, cfg_.realloc_min_tokens)));
    uint64_t base = 0;
    if (cap && !alloc(cap, &base)) return oom();
    SeqId id = new_seq();
    set_region(seqs_[id], base, cap);
    ++s_.creates;
    *out = id;
    return Status::Ok;
  }

  Status fork(SeqId parent, uint32_t reserve, SeqId* out) override {
    if (!live(parent)) return Status::BadSeq;
    Seq p = seqs_[parent];
    uint64_t cap = reserve_ ? reserved_cap(reserve) : clamp(round(std::max({p.len, reserve, cfg_.realloc_min_tokens})));
    if (cap < p.len) return Status::TooLong;
    uint64_t base = 0;
    if (cap && !alloc(cap, &base)) return oom();
    SeqId id = new_seq();
    Seq& c = seqs_[id];
    set_region(c, base, cap);
    if (p.len) {
      copy(base, p.base, p.len);
      ++s_.fork_copies;
    }
    grow_len(c, p.len);
    ++s_.forks;
    *out = id;
    return Status::Ok;
  }

  Status release(SeqId id) override {
    if (!live(id)) return Status::BadSeq;
    Seq& s = seqs_[id];
    if (s.cap) {
      free_region(s.base, s.cap);
      --s_.regions;
    }
    s_.live_tokens -= s.len;
    s_.logical_blocks -= blocks(s.len);
    s = Seq{};
    idle_.push_back(id);
    --s_.live_seqs;
    ++s_.releases;
    return Status::Ok;
  }

  uint32_t match_prefix(SeqId, std::span<const Token>) override { return 0; }

  Status seal(SeqId id) override { return live(id) ? Status::Ok : Status::BadSeq; }

  Status append(SeqId id, std::span<const Token> toks, bool) override {
    if (!live(id)) return Status::BadSeq;
    Seq& s = seqs_[id];
    uint64_t n = toks.size();
    uint64_t need = s.len + n;
    uint64_t limit = reserve_ ? s.cap : cfg_.max_seq_tokens;
    if ((reserve_ || limit) && need > limit) return Status::TooLong;
    if (need > s.cap) {
      uint64_t want = clamp(round(std::max({need, s.cap + s.cap * cfg_.realloc_growth_pct / 100, uint64_t{cfg_.realloc_min_tokens}})));
      if (!resize(s, want) && (need == want || !resize(s, need))) return oom();
    }
    ++s_.appends;
    s_.appended_tokens += n;
    grow_len(s, static_cast<uint32_t>(n));
    return Status::Ok;
  }

  SeqView view(SeqId id) const override {
    if (!live(id)) return {};
    const Seq& s = seqs_[id];
    return {s.len, static_cast<uint32_t>(s.cap), s.base * token_bytes_, {}};
  }

  Stats stats() const override {
    Stats out = s_;
    out.free_tokens = total_ - s_.reserved_tokens;
    out.free_extents = free_.size();
    for (const Extent& e : free_) {
      out.largest_free_tokens = std::max(out.largest_free_tokens, e.len);
      if (e.len < cfg_.max_seq_tokens) out.unusable_free_tokens += e.len;
    }
    if (s_.regions) {
      bool tail_free = !free_.empty() && free_.back().start + free_.back().len == total_;
      out.top_tokens = tail_free ? free_.back().start : total_;
    }
    out.reserved_bytes = s_.reserved_tokens * token_bytes_;
    out.used_bytes = s_.live_tokens * token_bytes_;
    out.meta_bytes = sizeof(*this) + seqs_.capacity() * sizeof(Seq) + idle_.capacity() * sizeof(SeqId) + free_.capacity() * sizeof(Extent);
    return out;
  }

 private:
  bool live(SeqId id) const { return id < seqs_.size() && seqs_[id].live; }

  uint64_t blocks(uint64_t len) const { return (len + cfg_.geom.block_tokens - 1) / cfg_.geom.block_tokens; }

  uint64_t round(uint64_t x) const {
    uint64_t r = cfg_.realloc_round_tokens;
    return (x + r - 1) / r * r;
  }

  uint64_t clamp(uint64_t x) const { return cfg_.max_seq_tokens ? std::min<uint64_t>(x, cfg_.max_seq_tokens) : x; }

  uint64_t reserved_cap(uint32_t reserve) const { return reserve ? clamp(reserve) : cfg_.max_seq_tokens; }

  Status oom() {
    ++s_.ooms;
    return Status::OutOfMemory;
  }

  SeqId new_seq() {
    SeqId id;
    if (idle_.empty()) {
      id = static_cast<SeqId>(seqs_.size());
      seqs_.emplace_back();
    } else {
      id = idle_.back();
      idle_.pop_back();
    }
    seqs_[id].live = true;
    ++s_.live_seqs;
    return id;
  }

  void grow_len(Seq& s, uint32_t n) {
    s_.logical_blocks += blocks(uint64_t{s.len} + n) - blocks(s.len);
    s_.live_tokens += n;
    s.len += n;
  }

  void set_region(Seq& s, uint64_t base, uint64_t cap) {
    s.base = base;
    s.cap = cap;
    if (cap) {
      ++s_.regions;
      ++s_.region_allocs;
    }
  }

  void reserve_tokens(uint64_t n) {
    s_.reserved_tokens += n;
    s_.peak_reserved_bytes = std::max(s_.peak_reserved_bytes, s_.reserved_tokens * token_bytes_);
  }

  void copy(uint64_t dst, uint64_t src, uint64_t n) {
    arena_.copy(dst * token_bytes_, src * token_bytes_, n * token_bytes_);
    s_.copied_tokens += n;
  }

  bool alloc(uint64_t n, uint64_t* base) {
    auto it = free_.end();
    for (auto e = free_.begin(); e != free_.end(); ++e) {
      if (e->len < n) continue;
      if (it == free_.end() || e->len < it->len) it = e;
      if (!cfg_.best_fit || it->len == n) break;
    }
    if (it == free_.end()) return false;
    *base = it->start;
    take_front(it, n);
    return true;
  }

  bool extend(uint64_t at, uint64_t n) {
    auto it = std::lower_bound(free_.begin(), free_.end(), at, [](const Extent& e, uint64_t x) { return e.start < x; });
    if (it == free_.end() || it->start != at || it->len < n) return false;
    take_front(it, n);
    return true;
  }

  void take_front(std::vector<Extent>::iterator it, uint64_t n) {
    it->start += n;
    it->len -= n;
    if (!it->len) free_.erase(it);
    reserve_tokens(n);
  }

  void free_region(uint64_t start, uint64_t n) {
    s_.reserved_tokens -= n;
    auto next = std::lower_bound(free_.begin(), free_.end(), start, [](const Extent& e, uint64_t x) { return e.start < x; });
    bool join_next = next != free_.end() && start + n == next->start;
    if (next != free_.begin()) {
      auto prev = next - 1;
      if (prev->start + prev->len == start) {
        prev->len += n;
        if (join_next) {
          prev->len += next->len;
          free_.erase(next);
        }
        return;
      }
    }
    if (join_next) {
      next->start = start;
      next->len += n;
    } else {
      free_.insert(next, {start, n});
    }
  }

  bool resize(Seq& s, uint64_t cap) {
    if (s.cap && extend(s.base + s.cap, cap - s.cap)) {
      s.cap = cap;
      ++s_.realloc_inplace;
      return true;
    }
    uint64_t base;
    if (!alloc(cap, &base)) return false;
    if (s.cap) {
      if (s.len) {
        copy(base, s.base, s.len);
        ++s_.realloc_moves;
      }
      free_region(s.base, s.cap);
      --s_.regions;
    }
    set_region(s, base, cap);
    return true;
  }

  Config cfg_;
  Arena& arena_;
  uint64_t token_bytes_;
  uint64_t total_;
  bool reserve_;
  std::vector<Extent> free_;
  std::vector<Seq> seqs_;
  std::vector<SeqId> idle_;
  Stats s_;
};

}

std::unique_ptr<Manager> make_contig_manager(const Config& cfg, Arena& arena) {
  return std::make_unique<ContigManager>(cfg, arena);
}

}
