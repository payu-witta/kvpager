#pragma once

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <list>
#include <map>
#include <memory>
#include <optional>
#include <random>
#include <set>
#include <span>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "kvpager/kvpager.h"

namespace kvmodel {

using kvpager::Arena;
using kvpager::Backend;
using kvpager::Config;
using kvpager::Geometry;
using kvpager::PageId;
using kvpager::Policy;
using kvpager::SeqId;
using kvpager::SeqView;
using kvpager::Stats;
using kvpager::Status;
using kvpager::Token;

struct Model {
  using Key = std::pair<uint64_t, std::vector<Token>>;

  struct Page {
    uint64_t inc = 0;
    uint32_t refs = 0;
    uint32_t fill = 0;
    bool indexed = false;
    Key key;
    std::vector<uint64_t> tags;
  };

  struct Seq {
    uint32_t len = 0;
    std::vector<uint32_t> table;
    std::vector<Token> pend;
    uint64_t base = 0;
    uint64_t cap = 0;
  };

  Config cfg;
  uint32_t b;
  Stats count;
  uint64_t incs = 0;
  std::map<uint64_t, Seq> seqs;
  std::vector<Page> pages;
  std::vector<uint32_t> spare;
  std::list<uint32_t> cached;
  std::map<Key, uint32_t> index;
  std::vector<uint64_t> owner;
  std::vector<uint64_t> slots;

  explicit Model(const Config& c) : cfg(c), b(c.geom.block_tokens) {
    if (is_paged(cfg.policy)) {
      pages.resize(cfg.pool_bytes / cfg.geom.page_bytes());
      for (uint32_t q = 0; q < pages.size(); ++q) {
        pages[q].tags.resize(b);
        spare.push_back(q);
      }
    } else {
      owner.resize(cfg.pool_bytes / cfg.geom.token_bytes());
      slots.resize(owner.size());
    }
  }

  Status oom() {
    ++count.ooms;
    return Status::OutOfMemory;
  }

  uint64_t reserved() const {
    if (is_paged(cfg.policy)) return cfg.geom.page_bytes() * std::count_if(pages.begin(), pages.end(), [](const Page& p) { return p.refs > 0; });
    return cfg.geom.token_bytes() * (owner.size() - std::count(owner.begin(), owner.end(), uint64_t{0}));
  }

  void peak() { count.peak_reserved_bytes = std::max(count.peak_reserved_bytes, reserved()); }

  uint32_t take_page() {
    uint32_t q = 0;
    if (!spare.empty()) {
      q = spare.back();
      spare.pop_back();
    } else {
      q = cached.front();
      cached.pop_front();
      index.erase(pages[q].key);
      ++count.evictions;
    }
    ++count.page_allocs;
    Page& p = pages[q];
    p.inc = ++incs;
    p.refs = 1;
    p.fill = 0;
    p.indexed = false;
    return q;
  }

  void drop_ref(uint32_t q) {
    Page& p = pages[q];
    if (--p.refs > 0) return;
    if (p.indexed && cfg.keep_cached) {
      cached.push_back(q);
      return;
    }
    if (p.indexed) index.erase(p.key);
    p.indexed = false;
    spare.push_back(q);
  }

  void seal_pending(Seq& s) {
    while (s.pend.size() >= b) {
      ++count.seals;
      size_t i = s.len / b - s.pend.size() / b;
      std::vector<Token> block(s.pend.begin(), s.pend.begin() + b);
      s.pend.erase(s.pend.begin(), s.pend.begin() + b);
      if (i > 0 && !pages[s.table[i - 1]].indexed) continue;
      Key key{i > 0 ? pages[s.table[i - 1]].inc : 0, block};
      if (index.count(key)) {
        ++count.seal_dups;
        continue;
      }
      index[key] = s.table[i];
      pages[s.table[i]].indexed = true;
      pages[s.table[i]].key = key;
    }
  }

  Status seal(uint64_t id) {
    if (!seqs.count(id)) return Status::BadSeq;
    seal_pending(seqs.at(id));
    return Status::Ok;
  }

  std::vector<std::pair<uint64_t, uint64_t>> holes() const {
    std::vector<std::pair<uint64_t, uint64_t>> out;
    for (uint64_t i = 0; i < owner.size(); ++i) {
      if (owner[i]) continue;
      if (out.empty() || out.back().first + out.back().second != i) out.push_back({i, 0});
      ++out.back().second;
    }
    return out;
  }

  bool place(Seq& s, uint64_t c, uint64_t id) {
    if (c == 0) return true;
    std::optional<uint64_t> base;
    uint64_t size = 0;
    for (auto [start, n] : holes()) {
      if (n < c || (base && (!cfg.best_fit || n >= size))) continue;
      base = start;
      size = n;
    }
    if (!base) return false;
    std::fill_n(owner.begin() + *base, c, id);
    s.base = *base;
    s.cap = c;
    ++count.region_allocs;
    return true;
  }

  uint64_t sized(uint64_t x) const {
    uint64_t r = cfg.realloc_round_tokens;
    uint64_t c = (x + r - 1) / r * r;
    return cfg.max_seq_tokens > 0 ? std::min<uint64_t>(c, cfg.max_seq_tokens) : c;
  }

  uint64_t upfront(uint32_t reserve) const { return reserve == 0 ? cfg.max_seq_tokens : std::min(reserve, cfg.max_seq_tokens); }

  bool grow(Seq& s, uint64_t need, uint64_t id) {
    uint64_t want = sized(std::max({need, s.cap + s.cap * cfg.realloc_growth_pct / 100, uint64_t{cfg.realloc_min_tokens}}));
    for (uint64_t c : {want, need}) {
      if (s.cap > 0 && s.base + c <= owner.size() && std::all_of(owner.begin() + s.base + s.cap, owner.begin() + s.base + c, [](uint64_t o) { return o == 0; })) {
        std::fill_n(owner.begin() + s.base + s.cap, c - s.cap, id);
        s.cap = c;
        ++count.realloc_inplace;
        return true;
      }
      Seq old = s;
      if (!place(s, c, id)) continue;
      if (old.cap > 0) {
        if (old.len > 0) {
          std::copy_n(slots.begin() + old.base, old.len, slots.begin() + s.base);
          ++count.realloc_moves;
          count.copied_tokens += old.len;
        }
        peak();
        std::fill_n(owner.begin() + old.base, old.cap, 0);
      }
      return true;
    }
    return false;
  }

  Status create(uint32_t reserve, uint64_t id) {
    Seq s;
    uint64_t c = 0;
    if (cfg.policy == Policy::ContigReserve) c = upfront(reserve);
    if (cfg.policy == Policy::ContigRealloc && reserve > 0) c = sized(std::max(reserve, cfg.realloc_min_tokens));
    if (!place(s, c, id)) return oom();
    seqs[id] = s;
    ++count.creates;
    peak();
    return Status::Ok;
  }

  Status fork(uint64_t parent, uint32_t reserve, uint64_t id) {
    if (!seqs.count(parent)) return Status::BadSeq;
    seal_pending(seqs.at(parent));
    const Seq& p = seqs.at(parent);
    Seq s;
    s.len = p.len;
    s.pend = p.pend;
    if (is_paged(cfg.policy)) {
      size_t j = 0;
      if (has_cow(cfg.policy)) {
        j = p.table.size();
      } else if (has_prefix(cfg.policy)) {
        while (j < p.table.size() && pages[p.table[j]].indexed) ++j;
      }
      size_t need = p.table.size() - j;
      if (need > spare.size() + cached.size()) return oom();
      s.table = p.table;
      for (size_t i = 0; i < j; ++i) ++pages[p.table[i]].refs;
      for (size_t i = j; i < p.table.size(); ++i) {
        uint32_t r = take_page();
        pages[r].tags = pages[p.table[i]].tags;
        pages[r].fill = pages[p.table[i]].fill;
        s.table[i] = r;
      }
      if (!has_cow(cfg.policy)) {
        count.fork_copies += need;
        count.copied_tokens += p.len - j * b;
      }
    } else {
      uint64_t c = 0;
      if (cfg.policy == Policy::ContigReserve) {
        c = upfront(reserve);
        if (c < p.len) return Status::TooLong;
      } else {
        c = sized(std::max({p.len, reserve, cfg.realloc_min_tokens}));
      }
      if (!place(s, c, id)) return oom();
      std::copy_n(slots.begin() + p.base, p.len, slots.begin() + s.base);
      if (p.len > 0) {
        ++count.fork_copies;
        count.copied_tokens += p.len;
      }
    }
    seqs[id] = s;
    ++count.forks;
    peak();
    return Status::Ok;
  }

  Status release(uint64_t id) {
    if (!seqs.count(id)) return Status::BadSeq;
    const Seq& s = seqs.at(id);
    for (size_t i = s.table.size(); i-- > 0;) drop_ref(s.table[i]);
    if (s.cap > 0) std::fill_n(owner.begin() + s.base, s.cap, 0);
    seqs.erase(id);
    ++count.releases;
    return Status::Ok;
  }

  uint32_t match_prefix(uint64_t id, std::span<const Token> toks) {
    if (!seqs.count(id) || !has_prefix(cfg.policy)) return 0;
    Seq& s = seqs.at(id);
    ++count.lookups;
    if (s.len % b != 0 || s.pend.size() >= b || (s.len > 0 && !pages[s.table.back()].indexed)) return 0;
    uint64_t j = 0;
    while ((j + 1) * b < toks.size() && (cfg.max_seq_tokens == 0 || uint64_t{s.len} + b <= cfg.max_seq_tokens)) {
      ++count.lookup_blocks;
      auto block = toks.subspan(j * b, b);
      auto it = index.find(Key{s.len > 0 ? pages[s.table.back()].inc : 0, {block.begin(), block.end()}});
      if (it == index.end()) break;
      Page& p = pages[it->second];
      if (p.refs == 0) cached.remove(it->second);
      ++p.refs;
      s.table.push_back(it->second);
      s.len += b;
      ++count.hit_blocks;
      ++j;
    }
    peak();
    return j * b;
  }

  Status append(uint64_t id, std::span<const Token> toks, bool seal_now) {
    if (!seqs.count(id)) return Status::BadSeq;
    Seq& s = seqs.at(id);
    uint64_t need = s.len + toks.size();
    uint64_t limit = cfg.policy == Policy::ContigReserve ? s.cap : cfg.max_seq_tokens;
    if (limit > 0 && need > limit) return Status::TooLong;
    if (is_paged(cfg.policy)) {
      bool cow = !toks.empty() && s.len % b != 0 && pages[s.table.back()].refs > 1;
      if ((need + b - 1) / b - s.table.size() + cow > spare.size() + cached.size()) return oom();
    } else if (need > s.cap && !grow(s, need, id)) {
      return oom();
    }
    ++count.appends;
    count.appended_tokens += toks.size();
    for (Token t : toks) {
      uint64_t tag = id << 32 | s.len;
      if (!is_paged(cfg.policy)) {
        slots[s.base + s.len++] = tag;
        continue;
      }
      if (s.len % b == 0) {
        s.table.push_back(take_page());
      } else if (uint32_t old = s.table.back(); pages[old].refs > 1) {
        uint32_t r = take_page();
        pages[r].tags = pages[old].tags;
        pages[r].fill = pages[old].fill;
        --pages[old].refs;
        s.table.back() = r;
        ++count.cow_copies;
        count.copied_tokens += pages[r].fill;
      }
      Page& p = pages[s.table.back()];
      p.tags[s.len % b] = tag;
      ++p.fill;
      ++s.len;
      if (has_prefix(cfg.policy)) s.pend.push_back(t);
    }
    if (seal_now) seal_pending(s);
    peak();
    return Status::Ok;
  }

  uint64_t tag(const Seq& s, uint32_t t) const { return is_paged(cfg.policy) ? pages[s.table[t / b]].tags[t % b] : slots[s.base + t]; }

  Stats stats() const {
    Stats out = count;
    out.live_seqs = seqs.size();
    for (const auto& [id, s] : seqs) {
      out.live_tokens += s.len;
      out.logical_blocks += (uint64_t{s.len} + b - 1) / b;
      if (s.cap == 0) continue;
      ++out.regions;
      out.reserved_tokens += s.cap;
      out.top_tokens = std::max(out.top_tokens, s.base + s.cap);
    }
    for (const Page& p : pages) {
      if (p.refs == 0) continue;
      ++out.active_pages;
      out.shared_pages += p.refs >= 2;
      out.filled_tokens += p.fill;
    }
    out.cached_pages = cached.size();
    out.free_pages = spare.size();
    for (auto [start, n] : holes()) {
      out.free_tokens += n;
      ++out.free_extents;
      out.largest_free_tokens = std::max(out.largest_free_tokens, n);
      if (n < cfg.max_seq_tokens) out.unusable_free_tokens += n;
    }
    out.reserved_bytes = reserved();
    out.used_bytes = (is_paged(cfg.policy) ? out.filled_tokens : out.live_tokens) * cfg.geom.token_bytes();
    return out;
  }
};

inline constexpr Policy policies[] = {Policy::ContigReserve, Policy::ContigRealloc, Policy::Paged, Policy::PagedPrefix, Policy::PagedCow, Policy::PagedPrefixCow};

inline std::string policy_name(const testing::TestParamInfo<Policy>& info) { return std::string(to_string(info.param)); }

inline uint64_t mix(uint64_t x) {
  x = (x + 0x9E3779B97F4A7C15) * 0xBF58476D1CE4E5B9;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EB;
  return x ^ (x >> 31);
}

inline Config random_config(Policy policy, uint64_t seed) {
  std::mt19937_64 rng(mix(seed * 8 + static_cast<uint64_t>(policy)));
  auto any = [&](std::initializer_list<uint32_t> v) { return v.begin()[rng() % v.size()]; };
  Config c;
  c.policy = policy;
  c.geom = {2, 2, 4, 2, any({1, 1, 2, 3, 4, 4, 8, 16})};
  uint64_t unit = is_paged(policy) ? c.geom.page_bytes() : c.geom.token_bytes();
  uint32_t most = rng() % 4 == 0 ? 6 : is_paged(policy) ? 48 : 320;
  c.pool_bytes = (1 + rng() % most) * unit;
  c.pool_bytes += rng() % unit;
  c.max_seq_tokens = any({0, 0, 0, 1, 2, 5, 17, 40, 100});
  if (policy == Policy::ContigReserve && c.max_seq_tokens == 0) c.max_seq_tokens = any({8, 24, 64, 400});
  c.keep_cached = rng() % 2;
  c.hash_bits = any({64, 64, 1, 3, 8});
  c.realloc_min_tokens = any({0, 0, 1, 4, 16, 64, 1000});
  c.realloc_growth_pct = any({0, 10, 50, 100, 100, 200, UINT32_MAX});
  c.realloc_round_tokens = any({1, 1, 1, 1, 3, 3, 8, 8, 32, UINT32_MAX});
  c.best_fit = rng() % 2;
  return c;
}

inline std::string describe(const Config& c) {
  std::ostringstream out;
  out << to_string(c.policy) << " layers=" << c.geom.layers << " kv_heads=" << c.geom.kv_heads << " head_dim=" << c.geom.head_dim << " dtype_bytes=" << c.geom.dtype_bytes << " block_tokens=" << c.geom.block_tokens;
  out << " pool_bytes=" << c.pool_bytes << " max_seq_tokens=" << c.max_seq_tokens << " keep_cached=" << c.keep_cached << " hash_bits=" << c.hash_bits;
  out << " realloc_min_tokens=" << c.realloc_min_tokens << " realloc_growth_pct=" << c.realloc_growth_pct << " realloc_round_tokens=" << c.realloc_round_tokens << " best_fit=" << c.best_fit;
  return out.str();
}

inline std::string diff(const Stats& want, const Stats& got, std::initializer_list<std::string_view> skip) {
  std::vector<uint64_t> w;
  kvpager::for_each_stat(want, [&](std::string_view, uint64_t v) { w.push_back(v); });
  std::ostringstream out;
  size_t i = 0;
  kvpager::for_each_stat(got, [&](std::string_view name, uint64_t v) {
    if (v != w[i] && std::find(skip.begin(), skip.end(), name) == skip.end()) out << " " << name << " want " << w[i] << " got " << v;
    ++i;
  });
  return out.str();
}

inline std::vector<uint8_t> pattern(const Geometry& g, std::span<const uint64_t> tags, uint32_t layer, uint32_t kv) {
  uint64_t row = g.row_bytes();
  std::vector<uint8_t> out(g.kv_heads * tags.size() * row);
  for (uint32_t h = 0; h < g.kv_heads; ++h) {
    for (size_t t = 0; t < tags.size(); ++t) {
      uint64_t x = mix(mix(tags[t]) + (uint64_t{layer} << 32) + (uint64_t{kv} << 16) + h);
      for (uint64_t i = 0; i < row; ++i) out[(h * tags.size() + t) * row + i] = static_cast<uint8_t>((x >> (i % 8 * 8)) + i);
    }
  }
  return out;
}

struct Record {
  Status status = Status::Ok;
  uint32_t matched = 0;
  Stats stats;
};

class Lockstep {
 public:
  std::vector<Record> trace;

  Lockstep(const Config& c, uint64_t seed, Arena& arena) : cfg(c), seed(seed), arena(arena), mgr(kvpager::make_manager(c, arena)), model(c), rng(mix(seed)), b(c.geom.block_tokens) {
    room = is_paged(cfg.policy) ? model.pages.size() * b : model.owner.size();
    alphabet = pick(3) == 0 ? 2 : pick(2) == 0 ? 7 : 100000;
    width = 2 + pick(11);
  }

  testing::AssertionResult run(int steps) {
    for (int i = 0; i < steps; ++i) {
      if (auto res = step(); !res) return res;
    }
    while (!live.empty()) {
      if (auto res = apply({Kind::Release, live[pick(live.size())].id}); !res) return res;
    }
    Stats s = mgr->stats();
    bool clean = false;
    if (is_paged(cfg.policy)) clean = s.active_pages == 0 && (cfg.keep_cached || s.free_pages == model.pages.size());
    else clean = s.regions == 0 && s.reserved_tokens == 0 && s.free_extents == 1 && s.free_tokens == room && s.largest_free_tokens == room;
    if (!clean) return fail("leak after releasing every sequence");
    return testing::AssertionSuccess();
  }

 private:
  enum class Kind : uint8_t { Create, Fork, Release, Match, Append, Seal };

  struct Stream {
    uint32_t tmpl = 0;
    uint32_t split = 0;
    uint32_t branch = 0;
  };

  struct Op {
    Kind kind;
    SeqId id = 0;
    uint32_t reserve = 0;
    std::vector<Token> toks = {};
    Stream stream = {};
    bool seal = false;
  };

  struct Live {
    SeqId id;
    uint64_t serial;
    Stream stream;
  };

  Config cfg;
  uint64_t seed;
  Arena& arena;
  std::unique_ptr<kvpager::Manager> mgr;
  Model model;
  std::mt19937_64 rng;
  uint32_t b;
  uint32_t room = 0;
  uint32_t alphabet = 0;
  uint32_t width = 0;
  uint64_t next = 1;
  std::vector<Live> live;
  std::vector<SeqId> dead;
  std::vector<Op> ops;
  std::map<uint64_t, PageId> phys;

  uint32_t pick(uint64_t n) { return rng() % n; }

  Stream stream() { return {pick(3), pick(4) == 0 ? pick(24) : 24 + pick(40), pick(4)}; }

  std::vector<Token> tokens(const Stream& s, uint32_t from, uint32_t n) {
    std::vector<Token> out(n);
    for (uint32_t i = 0; i < n; ++i) {
      uint64_t pos = from + i;
      uint64_t x = pos < s.split ? mix(uint64_t{s.tmpl} << 32 | pos % 64) : mix(uint64_t{8 + s.branch} << 32 | pos);
      out[i] = pick(40) == 0 ? pick(alphabet) : x % alphabet;
    }
    return out;
  }

  uint32_t length() {
    uint32_t r = pick(20);
    if (r == 0) return 0;
    if (r < 7) return 1;
    if (r < 15) return 1 + pick(2 * b + 2);
    if (r < 19) return b * (1 + pick(4));
    return 1 + pick(room + 2);
  }

  uint32_t reserve() {
    uint32_t r = pick(20);
    if (r < 10) return 0;
    if (r < 13) return 1 + pick(8);
    if (r < 17) return 1 + pick(room + 2);
    if (r < 19) return cfg.max_seq_tokens + pick(3) - 1;
    return UINT32_MAX;
  }

  bool alive(SeqId id) const { return std::any_of(live.begin(), live.end(), [&](const Live& s) { return s.id == id; }); }

  SeqId dead_id() {
    while (true) {
      SeqId id = 0;
      if (!dead.empty() && pick(2) == 0) id = dead[pick(dead.size())];
      else id = pick(4) == 0 ? UINT32_MAX - pick(3) : pick(24);
      if (!alive(id)) return id;
    }
  }

  testing::AssertionResult step() {
    uint32_t r = pick(100);
    if (r < 5) {
      auto kind = static_cast<Kind>(1 + pick(5));
      Stream st = stream();
      uint32_t n = length();
      return apply({kind, dead_id(), reserve(), tokens(st, 0, n), {}, pick(2) == 0});
    }
    if (live.empty() || (r < 20 && live.size() < width)) {
      size_t before = live.size();
      auto res = apply({Kind::Create, 0, reserve(), {}, stream()});
      if (!res || live.size() == before || pick(2) == 0) return res;
      return replay(live.back());
    }
    Live s = live[pick(live.size())];
    uint32_t len = model.seqs.at(s.serial).len;
    if (r < 31 && live.size() < width) {
      Stream child = s.stream;
      if (pick(2) == 0) child = {child.tmpl, std::min(child.split, len), pick(4)};
      return apply({Kind::Fork, s.id, reserve(), {}, child});
    }
    if (r < 42) return apply({Kind::Release, s.id});
    if (r < 49) return apply({Kind::Match, s.id, 0, tokens(s.stream, len, length())});
    if (r < 58) return apply({Kind::Seal, s.id});
    if (r < 72) return replay(s);
    if (r < 82) return decode(s);
    return apply({Kind::Append, s.id, 0, tokens(s.stream, len, length()), {}, pick(2) == 0});
  }

  testing::AssertionResult replay(Live s) {
    uint32_t n = pick(8) == 0 ? 1 + length() : 1 + pick(6 * b + 8);
    std::vector<Token> toks = tokens(s.stream, model.seqs.at(s.serial).len, n);
    if (auto res = apply({Kind::Match, s.id, 0, toks}); !res) return res;
    uint32_t m = trace.back().matched;
    auto res = apply({Kind::Append, s.id, 0, {toks.begin() + m, toks.end()}});
    if (!res) return res;
    if (trace.back().status != Status::Ok) return pick(2) == 0 ? res : apply({Kind::Release, s.id});
    return pick(2) == 0 ? apply({Kind::Seal, s.id}) : res;
  }

  testing::AssertionResult decode(Live s) {
    for (uint32_t i = 1 + pick(2 * b + 2); i > 0; --i) {
      std::vector<Token> tok = tokens(s.stream, model.seqs.at(s.serial).len, 1);
      if (auto res = apply({Kind::Append, s.id, 0, tok, {}, true}); !res) return res;
      if (trace.back().status != Status::Ok) break;
    }
    return testing::AssertionSuccess();
  }

  testing::AssertionResult apply(const Op& op) {
    ops.push_back(op);
    auto it = std::find_if(live.begin(), live.end(), [&](const Live& s) { return s.id == op.id; });
    uint64_t serial = it == live.end() ? 0 : it->serial;
    Record rec;
    Status want = Status::Ok;
    SeqId out = 0;
    switch (op.kind) {
      case Kind::Create:
        rec.status = mgr->create(op.reserve, &out);
        want = model.create(op.reserve, next);
        break;
      case Kind::Fork:
        rec.status = mgr->fork(op.id, op.reserve, &out);
        want = model.fork(serial, op.reserve, next);
        break;
      case Kind::Release:
        rec.status = mgr->release(op.id);
        want = model.release(serial);
        break;
      case Kind::Match: {
        rec.matched = mgr->match_prefix(op.id, op.toks);
        uint32_t m = model.match_prefix(serial, op.toks);
        if (rec.matched != m) return fail("match_prefix want " + std::to_string(m) + " got " + std::to_string(rec.matched));
        break;
      }
      case Kind::Append:
        rec.status = mgr->append(op.id, op.toks, op.seal);
        want = model.append(serial, op.toks, op.seal);
        break;
      case Kind::Seal:
        rec.status = mgr->seal(op.id);
        want = model.seal(serial);
        break;
    }
    if (rec.status != want) return fail("status want " + std::to_string(static_cast<int>(want)) + " got " + std::to_string(static_cast<int>(rec.status)));
    if (rec.status == Status::Ok && (op.kind == Kind::Create || op.kind == Kind::Fork)) {
      if (alive(out)) return fail("returned a live SeqId " + std::to_string(out));
      live.push_back({out, next++, op.stream});
    } else if (rec.status == Status::Ok && op.kind == Kind::Release) {
      dead.push_back(op.id);
      live.erase(it);
    }
    rec.stats = mgr->stats();
    trace.push_back(rec);
    if (auto res = check(rec.stats); !res) return res;
    if (arena.backend() != Backend::Host) return testing::AssertionSuccess();
    if (op.kind == Kind::Append && rec.status == Status::Ok && !op.toks.empty()) write(op.id, serial, op.toks.size());
    return check_data();
  }

  std::vector<uint64_t> tags(const Model::Seq& s, uint32_t first) const {
    std::vector<uint64_t> out;
    for (uint32_t t = first; t < s.len; ++t) out.push_back(model.tag(s, t));
    return out;
  }

  void write(SeqId id, uint64_t serial, uint32_t n) {
    const Model::Seq& s = model.seqs.at(serial);
    std::vector<uint64_t> fresh = tags(s, s.len - n);
    SeqView v = mgr->view(id);
    for (uint32_t layer = 0; layer < cfg.geom.layers; ++layer) {
      auto k = pattern(cfg.geom, fresh, layer, 0);
      auto val = pattern(cfg.geom, fresh, layer, 1);
      arena.write_kv(cfg.geom, v, layer, s.len - n, n, k.data(), val.data());
    }
  }

  testing::AssertionResult check_data() {
    const Geometry& g = cfg.geom;
    uint64_t row = g.row_bytes();
    const auto* mem = static_cast<const uint8_t*>(arena.data());
    for (const Live& l : live) {
      const Model::Seq& s = model.seqs.at(l.serial);
      if (s.len == 0) continue;
      std::vector<uint64_t> all = tags(s, 0);
      SeqView v = mgr->view(l.id);
      for (uint32_t layer = 0; layer < g.layers; ++layer) {
        std::vector<uint8_t> got[2];
        for (auto& buf : got) buf.resize(g.kv_heads * s.len * row);
        arena.read_kv(g, v, layer, 0, s.len, got[0].data(), got[1].data());
        for (uint32_t kv = 0; kv < 2; ++kv) {
          auto want = pattern(g, all, layer, kv);
          std::string where = " for id " + std::to_string(l.id) + " layer " + std::to_string(layer) + " kv " + std::to_string(kv);
          if (got[kv] != want) {
            auto at = std::mismatch(want.begin(), want.end(), got[kv].begin()).first - want.begin();
            return fail("read_kv differs" + where + " token " + std::to_string(at / row % s.len));
          }
          for (uint32_t h = 0; h < g.kv_heads; ++h) {
            for (uint32_t t = 0; t < s.len; ++t) {
              uint64_t at = 0;
              if (is_paged(cfg.policy)) at = v.pages[t / b] * g.page_bytes() + g.page_offset(layer, kv, h, t % b);
              else at = v.base + t * g.token_bytes() + g.token_offset(layer, kv, h);
              if (std::memcmp(mem + at, want.data() + (h * s.len + t) * row, row) != 0) return fail("slab bytes differ" + where + " token " + std::to_string(t));
            }
          }
        }
      }
    }
    return testing::AssertionSuccess();
  }

  testing::AssertionResult check(const Stats& got) {
    if (auto d = diff(model.stats(), got, {"meta_bytes", "confirm_fails"}); !d.empty()) return fail("stats differ:" + d);
    const Geometry& g = cfg.geom;
    std::map<PageId, uint32_t> label, refs, fill;
    std::map<uint32_t, uint32_t> expect;
    std::map<uint64_t, uint64_t> regions;
    uint64_t toks = 0;
    uint64_t blocks = 0;
    for (const Live& l : live) {
      SeqView v = mgr->view(l.id);
      const Model::Seq& s = model.seqs.at(l.serial);
      std::string who = " for id " + std::to_string(l.id);
      toks += v.tokens;
      blocks += (uint64_t{v.tokens} + b - 1) / b;
      if (v.tokens != s.len) return fail("view.tokens differs" + who);
      if (!is_paged(cfg.policy)) {
        if (!v.pages.empty() || v.capacity != s.cap) return fail("view pages or capacity differs" + who + " want " + std::to_string(s.cap) + " got " + std::to_string(v.capacity));
        if (s.cap == 0) continue;
        if (v.base != s.base * g.token_bytes()) return fail("view.base differs" + who + " want " + std::to_string(s.base * g.token_bytes()) + " got " + std::to_string(v.base));
        if (!regions.emplace(v.base / g.token_bytes(), v.capacity).second) return fail("two regions share a base");
        continue;
      }
      if (v.pages.size() != s.table.size() || v.capacity != v.pages.size() * b) return fail("view pages or capacity differs" + who);
      for (uint32_t i = 0; i < v.pages.size(); ++i) {
        PageId p = v.pages[i];
        if (p >= model.pages.size()) return fail("page id out of range" + who);
        if (label.try_emplace(p, label.size()).first->second != expect.try_emplace(s.table[i], expect.size()).first->second) return fail("sharing pattern differs" + who + " block " + std::to_string(i));
        if (phys.try_emplace(model.pages[s.table[i]].inc, p).first->second != p) return fail("a resident page changed its id" + who + " block " + std::to_string(i));
        uint32_t used = std::min(b, v.tokens - i * b);
        if (fill.try_emplace(p, used).first->second != used) return fail("mappers of a shared page disagree on its fill" + who);
        ++refs[p];
      }
    }
    if (got.live_seqs != live.size() || got.live_tokens != toks || got.logical_blocks != blocks) return fail("live gauges disagree with the views");
    if (is_paged(cfg.policy)) {
      for (const Live& l : live) {
        const Model::Seq& s = model.seqs.at(l.serial);
        SeqView v = mgr->view(l.id);
        for (size_t i = s.len / b - s.pend.size() / b; i < s.len / b; ++i) {
          if (refs.at(v.pages[i]) != 1) return fail("a pending page is shared for id " + std::to_string(l.id));
        }
      }
      std::set<PageId> held;
      for (const Model::Page& p : model.pages) {
        if ((p.refs > 0 || p.indexed) && !held.insert(phys.at(p.inc)).second) return fail("two resident pages have the same id " + std::to_string(phys.at(p.inc)));
      }
      uint64_t shared = std::count_if(refs.begin(), refs.end(), [](const auto& r) { return r.second >= 2; });
      uint64_t filled = 0;
      for (const auto& [p, used] : fill) filled += used;
      if (got.active_pages + got.cached_pages + got.free_pages != model.pages.size()) return fail("active + cached + free != pool pages");
      if (got.active_pages != refs.size() || got.shared_pages != shared || got.filled_tokens != filled) return fail("page gauges disagree with the views");
      if (got.reserved_bytes != got.active_pages * g.page_bytes() || got.used_bytes != filled * g.token_bytes()) return fail("byte gauges disagree with page gauges");
      return testing::AssertionSuccess();
    }
    uint64_t end = 0;
    uint64_t reserved = 0;
    uint64_t extents = 0;
    uint64_t largest = 0;
    uint64_t unusable = 0;
    auto gap = [&](uint64_t n) {
      if (n == 0) return;
      ++extents;
      largest = std::max(largest, n);
      if (n < cfg.max_seq_tokens) unusable += n;
    };
    for (auto [start, cap] : regions) {
      if (start < end) return fail("regions overlap");
      gap(start - end);
      end = start + cap;
      reserved += cap;
    }
    if (end > room) return fail("region past the end of the pool");
    gap(room - end);
    if (got.reserved_tokens + got.free_tokens != room) return fail("reserved + free != pool tokens");
    if (got.regions != regions.size() || got.reserved_tokens != reserved || got.top_tokens != end) return fail("region gauges disagree with the views");
    if (got.free_extents != extents || got.largest_free_tokens != largest || got.unusable_free_tokens != unusable) return fail("free extent gauges disagree with the views");
    if (got.reserved_bytes != reserved * g.token_bytes() || got.used_bytes != toks * g.token_bytes()) return fail("byte gauges disagree with the views");
    return testing::AssertionSuccess();
  }

  testing::AssertionResult fail(const std::string& what) const {
    const char* names[] = {"create", "fork", "release", "match_prefix", "append", "seal"};
    std::ostringstream out;
    out << what << "\nseed " << seed << " " << describe(cfg) << "\nfailing at the last of " << ops.size() << " ops\n";
    for (size_t i = ops.size() > 40 ? ops.size() - 40 : 0; i < ops.size(); ++i) {
      const Op& op = ops[i];
      out << names[static_cast<int>(op.kind)] << " id=" << op.id << " reserve=" << op.reserve;
      if (op.kind == Kind::Match || op.kind == Kind::Append) {
        out << " seal=" << op.seal << " n=" << op.toks.size() << " toks=";
        for (size_t t = 0; t < std::min<size_t>(op.toks.size(), 32); ++t) out << op.toks[t] << ",";
      }
      out << "\n";
    }
    return testing::AssertionFailure() << out.str();
  }
};

}
