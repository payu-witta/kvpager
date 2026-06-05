#include <algorithm>
#include <bit>
#include <vector>

#include "hash.hpp"
#include "managers.hpp"

namespace kvpager {
namespace {

constexpr PageId kNone = ~PageId{0};

struct Page {
  uint32_t refs = 0;
  uint32_t fill = 0;
};

struct Node {
  uint64_t hash = 0;
  uint32_t gen = 0;
  uint32_t parent_gen = 0;
  PageId parent = kNone;
  PageId chain = kNone;
  PageId older = kNone;
  PageId newer = kNone;
  bool indexed = false;
};

struct Seq {
  std::vector<PageId> table;
  uint32_t len = 0;
  uint32_t sealed = 0;
  bool live = false;
};

class PagedManager final : public Manager {
 public:
  PagedManager(const Config& cfg, Arena& arena) : cfg_(cfg), arena_(arena), b_(cfg.geom.block_tokens), page_bytes_(cfg.geom.page_bytes()), index_(has_prefix(cfg.policy)), cow_(has_cow(cfg.policy)) {
    auto n = static_cast<PageId>(cfg.pool_bytes / page_bytes_);
    pages_.resize(n);
    free_.reserve(n);
    for (PageId q = n; q-- > 0;) free_.push_back(q);
    s_.free_pages = n;
    if (index_) {
      nodes_.resize(n);
      toks_.resize(size_t{n} * b_);
      buckets_.assign(std::bit_ceil(uint64_t{n}), kNone);
      hash_mask_ = ~uint64_t{0} >> (64 - cfg.hash_bits);
    }
  }

  const Config& config() const override { return cfg_; }

  Status create(uint32_t, SeqId* out) override {
    *out = new_seq();
    ++s_.creates;
    return Status::Ok;
  }

  Status fork(SeqId parent, uint32_t, SeqId* out) override {
    if (!live(parent)) return Status::BadSeq;
    seal_pending(seqs_[parent]);
    size_t n = seqs_[parent].table.size();
    size_t shared = cow_ ? n : 0;
    if (!cow_ && index_) {
      while (shared < n && nodes_[seqs_[parent].table[shared]].indexed) ++shared;
    }
    if (n - shared > s_.free_pages + s_.cached_pages) return oom();
    SeqId id = new_seq();
    const Seq& p = seqs_[parent];
    Seq& c = seqs_[id];
    c.table.reserve(n);
    table_slots_ += c.table.capacity();
    for (size_t i = 0; i < shared; ++i) {
      add_ref(p.table[i]);
      c.table.push_back(p.table[i]);
    }
    for (size_t i = shared; i < n; ++i) {
      c.table.push_back(clone(p.table[i]));
      ++s_.fork_copies;
      s_.copied_tokens += pages_[p.table[i]].fill;
    }
    arena_.copy_pages(std::span(c.table).subspan(shared), std::span(p.table).subspan(shared), page_bytes_);
    grow(c, p.len);
    c.sealed = p.sealed;
    ++s_.forks;
    *out = id;
    return Status::Ok;
  }

  Status release(SeqId id) override {
    if (!live(id)) return Status::BadSeq;
    Seq& s = seqs_[id];
    for (size_t i = s.table.size(); i-- > 0;) drop_ref(s.table[i]);
    s_.live_tokens -= s.len;
    s_.logical_blocks -= blocks(s.len);
    table_slots_ -= s.table.capacity();
    s = Seq{};
    idle_.push_back(id);
    --s_.live_seqs;
    ++s_.releases;
    return Status::Ok;
  }

  uint32_t match_prefix(SeqId id, std::span<const Token> toks) override {
    if (!index_ || !live(id)) return 0;
    Seq& s = seqs_[id];
    ++s_.lookups;
    if (s.len % b_ || s.sealed < s.len / b_ || (s.len && !nodes_[s.table.back()].indexed)) return 0;
    uint32_t max = cfg_.max_seq_tokens;
    size_t j = 0;
    while ((j + 1) * b_ < toks.size() && (!max || uint64_t{s.len} + b_ <= max)) {
      ++s_.lookup_blocks;
      PageId parent = s.len ? s.table.back() : kNone;
      const Token* t = toks.data() + j * b_;
      PageId q = find(parent, block_hash(parent, t), t);
      if (q == kNone) break;
      add_ref(q);
      push(s, q);
      grow(s, b_);
      ++s.sealed;
      ++s_.hit_blocks;
      ++j;
    }
    return static_cast<uint32_t>(j * b_);
  }

  Status append(SeqId id, std::span<const Token> toks, bool seal) override {
    if (!live(id)) return Status::BadSeq;
    Seq& s = seqs_[id];
    uint64_t n = toks.size();
    uint64_t len = s.len + n;
    if (cfg_.max_seq_tokens && len > cfg_.max_seq_tokens) return Status::TooLong;
    bool cow = n && s.len % b_ && pages_[s.table.back()].refs > 1;
    if (blocks(len) - blocks(s.len) + cow > s_.free_pages + s_.cached_pages) return oom();
    ++s_.appends;
    s_.appended_tokens += n;
    for (size_t i = 0; i < n;) {
      uint32_t slot = s.len % b_;
      if (!slot) {
        push(s, take_page());
      } else if (pages_[s.table.back()].refs > 1) {
        PageId q = s.table.back();
        s.table.back() = clone(q);
        arena_.copy(s.table.back() * page_bytes_, q * page_bytes_, page_bytes_);
        drop_ref(q);
        ++s_.cow_copies;
        s_.copied_tokens += slot;
      }
      PageId q = s.table.back();
      auto k = static_cast<uint32_t>(std::min<uint64_t>(n - i, b_ - slot));
      if (index_) std::copy_n(toks.data() + i, k, block_tokens(q) + slot);
      pages_[q].fill += k;
      s_.filled_tokens += k;
      grow(s, k);
      i += k;
    }
    if (seal) seal_pending(s);
    return Status::Ok;
  }

  Status seal(SeqId id) override {
    if (!live(id)) return Status::BadSeq;
    seal_pending(seqs_[id]);
    return Status::Ok;
  }

  SeqView view(SeqId id) const override {
    if (!live(id)) return {};
    const Seq& s = seqs_[id];
    return {s.len, static_cast<uint32_t>(s.table.size() * b_), 0, s.table};
  }

  Stats stats() const override {
    Stats out = s_;
    out.reserved_bytes = s_.active_pages * page_bytes_;
    out.used_bytes = s_.filled_tokens * cfg_.geom.token_bytes();
    uint64_t records = pages_.capacity() * sizeof(Page) + nodes_.capacity() * sizeof(Node) + seqs_.capacity() * sizeof(Seq);
    uint64_t ids = (buckets_.capacity() + free_.capacity() + table_slots_) * sizeof(PageId) + idle_.capacity() * sizeof(SeqId);
    out.meta_bytes = sizeof(*this) + records + ids + toks_.capacity() * sizeof(Token);
    return out;
  }

 private:
  bool live(SeqId id) const { return id < seqs_.size() && seqs_[id].live; }

  uint64_t blocks(uint64_t len) const { return (len + b_ - 1) / b_; }

  Token* block_tokens(PageId q) { return toks_.data() + size_t{q} * b_; }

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

  void push(Seq& s, PageId q) {
    size_t before = s.table.capacity();
    s.table.push_back(q);
    table_slots_ += s.table.capacity() - before;
  }

  void grow(Seq& s, uint32_t k) {
    s_.logical_blocks += blocks(uint64_t{s.len} + k) - blocks(s.len);
    s_.live_tokens += k;
    s.len += k;
  }

  void activate() {
    ++s_.active_pages;
    s_.peak_reserved_bytes = std::max(s_.peak_reserved_bytes, s_.active_pages * page_bytes_);
  }

  PageId take_page() {
    PageId q;
    if (!free_.empty()) {
      q = free_.back();
      free_.pop_back();
      --s_.free_pages;
    } else {
      q = oldest_;
      uncache(q);
      unindex(q);
      ++s_.evictions;
    }
    ++s_.page_allocs;
    pages_[q] = {1, 0};
    if (index_) ++nodes_[q].gen;
    activate();
    return q;
  }

  PageId clone(PageId q) {
    PageId r = take_page();
    uint32_t fill = pages_[q].fill;
    if (index_) std::copy_n(block_tokens(q), fill, block_tokens(r));
    pages_[r].fill = fill;
    s_.filled_tokens += fill;
    return r;
  }

  void add_ref(PageId q) {
    Page& p = pages_[q];
    if (!p.refs) {
      uncache(q);
      s_.filled_tokens += p.fill;
      activate();
    }
    if (++p.refs == 2) ++s_.shared_pages;
  }

  void drop_ref(PageId q) {
    Page& p = pages_[q];
    if (--p.refs == 1) --s_.shared_pages;
    if (p.refs) return;
    --s_.active_pages;
    s_.filled_tokens -= p.fill;
    if (index_ && nodes_[q].indexed) {
      if (cfg_.keep_cached) {
        cache(q);
        return;
      }
      unindex(q);
    }
    free_.push_back(q);
    ++s_.free_pages;
  }

  void cache(PageId q) {
    nodes_[q].older = newest_;
    nodes_[q].newer = kNone;
    (newest_ == kNone ? oldest_ : nodes_[newest_].newer) = q;
    newest_ = q;
    ++s_.cached_pages;
  }

  void uncache(PageId q) {
    PageId older = nodes_[q].older;
    PageId newer = nodes_[q].newer;
    (older == kNone ? oldest_ : nodes_[older].newer) = newer;
    (newer == kNone ? newest_ : nodes_[newer].older) = older;
    --s_.cached_pages;
  }

  uint64_t block_hash(PageId parent, const Token* t) const {
    uint64_t seed = parent == kNone ? 0 : nodes_[parent].hash;
    return murmur64a(t, b_ * sizeof(Token), seed) & hash_mask_;
  }

  PageId& bucket(uint64_t hash) { return buckets_[hash & (buckets_.size() - 1)]; }

  PageId find(PageId parent, uint64_t hash, const Token* t) {
    for (PageId q = bucket(hash); q != kNone; q = nodes_[q].chain) {
      const Node& n = nodes_[q];
      if (n.hash != hash) continue;
      bool same_parent = n.parent == parent && (parent == kNone || n.parent_gen == nodes_[parent].gen);
      if (same_parent && std::equal(t, t + b_, block_tokens(q))) return q;
      ++s_.confirm_fails;
    }
    return kNone;
  }

  void seal_pending(Seq& s) {
    if (!index_) return;
    for (; s.sealed < s.len / b_; ++s.sealed) seal_block(s, s.sealed);
  }

  void seal_block(const Seq& s, size_t i) {
    ++s_.seals;
    PageId q = s.table[i];
    PageId parent = i ? s.table[i - 1] : kNone;
    if (i && !nodes_[parent].indexed) return;
    uint64_t hash = block_hash(parent, block_tokens(q));
    if (find(parent, hash, block_tokens(q)) != kNone) {
      ++s_.seal_dups;
      return;
    }
    Node& n = nodes_[q];
    n.hash = hash;
    n.parent = parent;
    n.parent_gen = parent == kNone ? 0 : nodes_[parent].gen;
    n.chain = bucket(hash);
    n.indexed = true;
    bucket(hash) = q;
  }

  void unindex(PageId q) {
    PageId* link = &bucket(nodes_[q].hash);
    while (*link != q) link = &nodes_[*link].chain;
    *link = nodes_[q].chain;
    nodes_[q].indexed = false;
  }

  Config cfg_;
  Arena& arena_;
  uint32_t b_;
  uint64_t page_bytes_;
  bool index_;
  bool cow_;
  uint64_t hash_mask_ = 0;
  std::vector<Page> pages_;
  std::vector<Node> nodes_;
  std::vector<Token> toks_;
  std::vector<PageId> buckets_;
  std::vector<PageId> free_;
  std::vector<Seq> seqs_;
  std::vector<SeqId> idle_;
  size_t table_slots_ = 0;
  PageId oldest_ = kNone;
  PageId newest_ = kNone;
  Stats s_;
};

}

std::unique_ptr<Manager> make_paged_manager(const Config& cfg, Arena& arena) {
  return std::make_unique<PagedManager>(cfg, arena);
}

}
