#include <gtest/gtest.h>

#include <string>
#include <vector>

#include "kvpager/kvpager.h"

using namespace kvpager;

namespace {

constexpr Policy kAll[] = {Policy::ContigReserve, Policy::ContigRealloc, Policy::Paged, Policy::PagedPrefix, Policy::PagedCow, Policy::PagedPrefixCow};
constexpr Geometry kGeom{1, 1, 2, 1, 4};

Config config(Policy p, uint64_t pages) {
  Config cfg;
  cfg.geom = kGeom;
  cfg.policy = p;
  cfg.pool_bytes = pages * kGeom.page_bytes();
  if (p == Policy::ContigReserve) cfg.max_seq_tokens = 64;
  return cfg;
}

struct Box {
  std::unique_ptr<Arena> arena;
  std::unique_ptr<Manager> m;

  explicit Box(const Config& cfg) : arena(make_host_arena(cfg.pool_bytes)), m(make_manager(cfg, *arena)) {}

  SeqId create(uint32_t reserve = 0) {
    SeqId id = 0;
    EXPECT_EQ(m->create(reserve, &id), Status::Ok);
    return id;
  }

  SeqId fork(SeqId parent, uint32_t reserve = 0) {
    SeqId id = 0;
    EXPECT_EQ(m->fork(parent, reserve, &id), Status::Ok);
    return id;
  }

  Status append(SeqId id, const std::vector<Token>& toks, bool seal = true) { return m->append(id, toks, seal); }

  SeqId prompt(const std::vector<Token>& toks, uint32_t* hit = nullptr) {
    SeqId id = create();
    uint32_t n = m->match_prefix(id, toks);
    EXPECT_EQ(append(id, {toks.begin() + n, toks.end()}, false), Status::Ok);
    EXPECT_EQ(m->seal(id), Status::Ok);
    if (hit) *hit = n;
    return id;
  }

  std::vector<PageId> pages(SeqId id) const {
    auto v = m->view(id);
    return {v.pages.begin(), v.pages.end()};
  }
};

std::vector<Token> range(Token first, size_t n) {
  std::vector<Token> v(n);
  for (size_t i = 0; i < n; ++i) v[i] = first + static_cast<Token>(i);
  return v;
}

std::vector<std::pair<std::string, uint64_t>> fields(const Stats& s) {
  std::vector<std::pair<std::string, uint64_t>> out;
  for_each_stat(s, [&](const char* name, uint64_t v) { out.emplace_back(name, v); });
  return out;
}

void expect_only_ooms_changed(const Stats& before, const Stats& after) {
  Stats expected = before;
  ++expected.ooms;
  EXPECT_EQ(fields(expected), fields(after));
}

TEST(Config, RejectsInvalidSettings) {
  auto arena = make_null_arena(1 << 20);
  auto rejects = [&](auto edit) {
    Config cfg = config(Policy::PagedPrefixCow, 8);
    edit(cfg);
    EXPECT_THROW(make_manager(cfg, *arena), std::invalid_argument);
  };
  rejects([](Config& c) { c.geom.layers = 0; });
  rejects([](Config& c) { c.geom.kv_heads = 0; });
  rejects([](Config& c) { c.geom.head_dim = 0; });
  rejects([](Config& c) { c.geom.dtype_bytes = 0; });
  rejects([](Config& c) { c.geom.block_tokens = 0; });
  rejects([](Config& c) { c.pool_bytes = c.geom.page_bytes() - 1; });
  rejects([](Config& c) { c.hash_bits = 0; });
  rejects([](Config& c) { c.hash_bits = 65; });
  rejects([](Config& c) { c.realloc_round_tokens = 0; });
  rejects([](Config& c) { c.policy = Policy::ContigReserve; });
  rejects([](Config& c) {
    c.policy = Policy::ContigRealloc;
    c.pool_bytes = c.geom.token_bytes() - 1;
  });
  auto host = make_host_arena(kGeom.page_bytes());
  EXPECT_THROW(make_manager(config(Policy::Paged, 2), *host), std::invalid_argument);
}

class EveryPolicy : public ::testing::TestWithParam<Policy> {};

TEST_P(EveryPolicy, DeadSequencesAreRejected) {
  Box box(config(GetParam(), 32));
  SeqId id = box.create();
  EXPECT_EQ(box.m->release(id), Status::Ok);
  Stats before = box.m->stats();
  SeqId out = 0;
  for (SeqId dead : {id, SeqId{999}}) {
    EXPECT_EQ(box.append(dead, {1, 2}), Status::BadSeq);
    EXPECT_EQ(box.m->seal(dead), Status::BadSeq);
    EXPECT_EQ(box.m->fork(dead, 0, &out), Status::BadSeq);
    EXPECT_EQ(box.m->release(dead), Status::BadSeq);
    EXPECT_EQ(box.m->match_prefix(dead, range(0, 12)), 0u);
    EXPECT_EQ(box.m->view(dead).capacity, 0u);
  }
  EXPECT_EQ(fields(before), fields(box.m->stats()));
}

TEST_P(EveryPolicy, TooLongChangesNothing) {
  Config cfg = config(GetParam(), 32);
  cfg.max_seq_tokens = 8;
  Box box(cfg);
  SeqId id = box.create();
  EXPECT_EQ(box.append(id, range(0, 7)), Status::Ok);
  Stats before = box.m->stats();
  EXPECT_EQ(box.append(id, range(7, 2)), Status::TooLong);
  EXPECT_EQ(fields(before), fields(box.m->stats()));
  EXPECT_EQ(box.append(id, range(7, 1)), Status::Ok);
}

TEST_P(EveryPolicy, ReleasingEverythingReturnsThePool) {
  Config cfg = config(GetParam(), 128);
  cfg.keep_cached = false;
  Box box(cfg);
  SeqId a = box.prompt(range(0, 13));
  SeqId b = box.fork(a);
  EXPECT_EQ(box.append(b, range(100, 5)), Status::Ok);
  SeqId c = box.prompt(range(0, 13));
  for (SeqId id : {a, b, c}) EXPECT_EQ(box.m->release(id), Status::Ok);
  Stats s = box.m->stats();
  EXPECT_EQ(s.live_seqs, 0u);
  EXPECT_EQ(s.active_pages, 0u);
  EXPECT_EQ(s.reserved_tokens, 0u);
  EXPECT_EQ(s.used_bytes, 0u);
  if (is_paged(GetParam())) {
    EXPECT_EQ(s.free_pages, 128u);
  } else {
    EXPECT_EQ(s.free_extents, 1u);
    EXPECT_EQ(s.largest_free_tokens, 512u);
    EXPECT_EQ(s.top_tokens, 0u);
  }
}

INSTANTIATE_TEST_SUITE_P(All, EveryPolicy, ::testing::ValuesIn(kAll), [](const auto& info) { return std::string(to_string(info.param)); });

TEST(Paged, AppendOutOfMemoryIsAllOrNothing) {
  Box box(config(Policy::Paged, 2));
  SeqId id = box.create();
  EXPECT_EQ(box.append(id, range(0, 6)), Status::Ok);
  Stats before = box.m->stats();
  auto pages = box.pages(id);
  EXPECT_EQ(box.append(id, range(6, 3)), Status::OutOfMemory);
  expect_only_ooms_changed(before, box.m->stats());
  EXPECT_EQ(box.pages(id), pages);
}

TEST(Paged, ForkCopiesEveryPage) {
  Box box(config(Policy::Paged, 8));
  SeqId a = box.create();
  box.append(a, range(0, 10));
  SeqId b = box.fork(a);
  Stats s = box.m->stats();
  EXPECT_EQ(s.page_allocs, 6u);
  EXPECT_EQ(s.fork_copies, 3u);
  EXPECT_EQ(s.copied_tokens, 10u);
  EXPECT_EQ(s.shared_pages, 0u);
  EXPECT_NE(box.pages(a), box.pages(b));
}

TEST(Paged, ForkOutOfMemoryIsAllOrNothing) {
  Box box(config(Policy::Paged, 5));
  SeqId a = box.create();
  box.append(a, range(0, 12));
  Stats before = box.m->stats();
  SeqId out = 0;
  EXPECT_EQ(box.m->fork(a, 0, &out), Status::OutOfMemory);
  expect_only_ooms_changed(before, box.m->stats());
}

TEST(Cow, ForkSharesAndCopiesOnlyThePartialTail) {
  Box box(config(Policy::PagedCow, 8));
  SeqId a = box.create();
  box.append(a, range(0, 10));
  SeqId b = box.fork(a);
  EXPECT_EQ(box.m->stats().page_allocs, 3u);
  EXPECT_EQ(box.m->stats().shared_pages, 3u);
  EXPECT_EQ(box.append(b, {50}), Status::Ok);
  Stats s = box.m->stats();
  EXPECT_EQ(s.cow_copies, 1u);
  EXPECT_EQ(s.copied_tokens, 2u);
  EXPECT_EQ(box.pages(a)[1], box.pages(b)[1]);
  EXPECT_NE(box.pages(a)[2], box.pages(b)[2]);
  EXPECT_EQ(box.append(a, {60}), Status::Ok);
  EXPECT_EQ(box.m->stats().cow_copies, 1u);
}

TEST(Cow, FullTailNeedsNoCopy) {
  Box box(config(Policy::PagedCow, 8));
  SeqId a = box.create();
  box.append(a, range(0, 8));
  SeqId b = box.fork(a);
  box.append(b, {50});
  EXPECT_EQ(box.m->stats().cow_copies, 0u);
  EXPECT_EQ(box.m->stats().active_pages, 3u);
}

TEST(Cow, CopyOnWriteOutOfMemoryLeavesTheSharedPage) {
  Box box(config(Policy::PagedCow, 1));
  SeqId a = box.create();
  box.append(a, range(0, 2));
  SeqId b = box.fork(a);
  Stats before = box.m->stats();
  EXPECT_EQ(box.append(b, {9}), Status::OutOfMemory);
  expect_only_ooms_changed(before, box.m->stats());
  EXPECT_EQ(box.m->release(a), Status::Ok);
  EXPECT_EQ(box.append(b, {9}), Status::Ok);
}

TEST(Prefix, ForkWithoutCowSharesOnlyIndexedLeadingPages) {
  Box box(config(Policy::PagedPrefix, 8));
  SeqId a = box.create();
  box.append(a, range(0, 10));
  SeqId b = box.fork(a);
  Stats s = box.m->stats();
  EXPECT_EQ(s.fork_copies, 1u);
  EXPECT_EQ(s.copied_tokens, 2u);
  EXPECT_EQ(s.shared_pages, 2u);
  EXPECT_EQ(box.pages(a)[0], box.pages(b)[0]);
  EXPECT_NE(box.pages(a)[2], box.pages(b)[2]);
}

TEST(Prefix, HitLeavesAtLeastOnePromptToken) {
  Box box(config(Policy::PagedPrefixCow, 16));
  box.prompt(range(0, 9));
  uint32_t hit = 99;
  box.prompt(range(0, 8), &hit);
  EXPECT_EQ(hit, 4u);
  box.prompt(range(0, 9), &hit);
  EXPECT_EQ(hit, 8u);
  box.prompt(range(1, 9), &hit);
  EXPECT_EQ(hit, 0u);
}

TEST(Prefix, LookupNeedsABlockBoundaryAndAnIndexedTail) {
  Box box(config(Policy::PagedPrefixCow, 16));
  box.prompt(range(0, 12));
  SeqId a = box.create();
  box.append(a, range(0, 2));
  EXPECT_EQ(box.m->match_prefix(a, range(2, 12)), 0u);
  SeqId b = box.create();
  box.append(b, range(0, 4));
  EXPECT_EQ(box.m->match_prefix(b, range(4, 8)), 0u);
  Stats s = box.m->stats();
  EXPECT_EQ(s.lookups, 3u);
  EXPECT_EQ(s.seal_dups, 1u);
}

TEST(Prefix, DuplicateBlocksStayPrivateAndStopTheChain) {
  Box box(config(Policy::PagedPrefixCow, 16));
  for (int i = 0; i < 2; ++i) {
    SeqId id = box.create();
    box.append(id, range(0, 8));
  }
  Stats s = box.m->stats();
  EXPECT_EQ(s.seals, 4u);
  EXPECT_EQ(s.seal_dups, 1u);
  EXPECT_EQ(s.active_pages, 4u);
}

TEST(Prefix, EvictsTheTailOfAReleasedChainFirst) {
  Box box(config(Policy::PagedPrefixCow, 3));
  SeqId a = box.prompt(range(0, 12));
  box.m->release(a);
  EXPECT_EQ(box.m->stats().cached_pages, 3u);
  SeqId b = box.create();
  box.append(b, range(100, 4));
  EXPECT_EQ(box.m->stats().evictions, 1u);
  SeqId c = box.create();
  EXPECT_EQ(box.m->match_prefix(c, range(0, 13)), 8u);
  EXPECT_EQ(box.m->stats().cached_pages, 0u);
}

TEST(Prefix, WithoutKeepCachedReleasedPagesAreForgotten) {
  Config cfg = config(Policy::PagedPrefixCow, 8);
  cfg.keep_cached = false;
  Box box(cfg);
  SeqId a = box.prompt(range(0, 12));
  box.m->release(a);
  EXPECT_EQ(box.m->stats().free_pages, 8u);
  uint32_t hit = 99;
  box.prompt(range(0, 13), &hit);
  EXPECT_EQ(hit, 0u);
}

TEST(Prefix, HitsStopAtMaxSequenceLength) {
  Config cfg = config(Policy::PagedPrefixCow, 16);
  cfg.max_seq_tokens = 10;
  Box box(cfg);
  box.prompt(range(0, 10));
  SeqId id = box.create();
  EXPECT_EQ(box.m->match_prefix(id, range(0, 20)), 8u);
}

TEST(Pending, BlocksAreInvisibleUntilSealed) {
  Box box(config(Policy::PagedPrefixCow, 16));
  SeqId a = box.create();
  box.append(a, range(0, 9), false);
  EXPECT_EQ(box.m->stats().seals, 0u);
  EXPECT_EQ(box.m->stats().shared_pages, 0u);
  uint32_t hit = 99;
  box.prompt(range(0, 9), &hit);
  EXPECT_EQ(hit, 0u);
  EXPECT_EQ(box.m->seal(a), Status::Ok);
  box.prompt(range(0, 9), &hit);
  EXPECT_EQ(hit, 8u);
}

TEST(Pending, SecondSealOfTheSameBlockIsADuplicate) {
  Box box(config(Policy::PagedPrefixCow, 16));
  SeqId a = box.create();
  SeqId b = box.create();
  box.append(a, range(0, 4), false);
  box.append(b, range(0, 4), false);
  box.m->seal(b);
  box.m->seal(a);
  Stats s = box.m->stats();
  EXPECT_EQ(s.seals, 2u);
  EXPECT_EQ(s.seal_dups, 1u);
  SeqId c = box.create();
  EXPECT_EQ(box.m->match_prefix(c, range(0, 5)), 4u);
  EXPECT_EQ(box.pages(c)[0], box.pages(b)[0]);
}

TEST(Pending, AnOwnPendingBlockBlocksLookup) {
  Box box(config(Policy::PagedPrefixCow, 16));
  box.prompt(range(0, 12));
  SeqId a = box.create();
  box.append(a, range(0, 4), false);
  EXPECT_EQ(box.m->match_prefix(a, range(4, 9)), 0u);
  box.m->seal(a);
  EXPECT_EQ(box.m->match_prefix(a, range(4, 9)), 0u);
}

TEST(Pending, ReleaseDropsPendingBlocks) {
  Box box(config(Policy::PagedPrefixCow, 8));
  SeqId a = box.create();
  box.append(a, range(0, 8), false);
  box.m->release(a);
  Stats s = box.m->stats();
  EXPECT_EQ(s.seals, 0u);
  EXPECT_EQ(s.cached_pages, 0u);
  EXPECT_EQ(s.free_pages, 8u);
}

TEST(Pending, ForkSealsTheParentFirst) {
  for (Policy p : {Policy::PagedPrefix, Policy::PagedPrefixCow}) {
    Box box(config(p, 16));
    SeqId a = box.create();
    box.append(a, range(0, 10), false);
    SeqId b = box.fork(a);
    Stats s = box.m->stats();
    EXPECT_EQ(s.seals, 2u);
    EXPECT_EQ(box.pages(a)[0], box.pages(b)[0]);
    EXPECT_EQ(box.pages(a)[1], box.pages(b)[1]);
    EXPECT_EQ(s.fork_copies, p == Policy::PagedPrefix ? 1u : 0u);
  }
}

TEST(Pending, ForkSealsEvenWhenItRunsOutOfMemory) {
  Box box(config(Policy::PagedPrefix, 3));
  SeqId a = box.create();
  box.append(a, range(0, 6), false);
  box.append(box.create(), range(50, 1));
  Stats before = box.m->stats();
  SeqId out = 0;
  EXPECT_EQ(box.m->fork(a, 0, &out), Status::OutOfMemory);
  Stats after = box.m->stats();
  EXPECT_EQ(after.seals, 1u);
  EXPECT_EQ(after.ooms, before.ooms + 1);
  EXPECT_EQ(after.forks, 0u);
}

TEST(Pending, EmptyAppendSealsWithoutCopying) {
  Box box(config(Policy::PagedPrefixCow, 2));
  SeqId a = box.create();
  box.append(a, range(0, 4), false);
  box.append(a, {}, true);
  EXPECT_EQ(box.m->stats().seals, 1u);
  box.append(a, range(4, 1));
  SeqId b = box.fork(a);
  EXPECT_EQ(box.append(b, {}), Status::Ok);
  Stats s = box.m->stats();
  EXPECT_EQ(s.cow_copies, 0u);
  EXPECT_EQ(s.appends, 4u);
}

TEST(Prefix, SharedPrefixSavesTheClosedFormNumberOfPages) {
  for (uint32_t b : {1u, 3u, 4u, 16u}) {
    for (size_t shared : {size_t{0}, size_t{5}, size_t{16}, size_t{37}}) {
      uint64_t pages[2];
      for (int policy = 0; policy < 2; ++policy) {
        Config cfg = config(policy ? Policy::PagedPrefixCow : Policy::Paged, 4096);
        cfg.geom.block_tokens = b;
        cfg.pool_bytes = 4096 * cfg.geom.page_bytes();
        Box box(cfg);
        for (Token i = 0; i < 7; ++i) {
          auto toks = range(0, shared);
          auto own = range(1000 + 100 * i, 1 + 3 * i);
          toks.insert(toks.end(), own.begin(), own.end());
          box.prompt(toks);
        }
        pages[policy] = box.m->stats().active_pages;
      }
      EXPECT_EQ(pages[0] - pages[1], 6 * (shared / b)) << "b " << b << " shared " << shared;
    }
  }
}

TEST(Contig, FirstFitTakesTheLowestAddressAndBestFitTheTightestHole) {
  for (bool best : {false, true}) {
    Config cfg = config(Policy::ContigReserve, 25);
    cfg.max_seq_tokens = 100;
    cfg.best_fit = best;
    Box box(cfg);
    SeqId a = box.create(30);
    box.create(10);
    SeqId c = box.create(20);
    box.create(10);
    box.m->release(a);
    box.m->release(c);
    SeqId e = box.create(15);
    EXPECT_EQ(box.m->view(e).base, (best ? 40u : 0u) * kGeom.token_bytes());
  }
}

TEST(Contig, ReportsExtentsUnusableSpaceAndTop) {
  Config cfg = config(Policy::ContigReserve, 25);
  cfg.max_seq_tokens = 40;
  Box box(cfg);
  SeqId a = box.create(30);
  box.create(10);
  SeqId c = box.create(20);
  box.create(10);
  box.m->release(a);
  box.m->release(c);
  Stats s = box.m->stats();
  EXPECT_EQ(s.regions, 2u);
  EXPECT_EQ(s.reserved_tokens, 20u);
  EXPECT_EQ(s.free_tokens, 80u);
  EXPECT_EQ(s.free_extents, 3u);
  EXPECT_EQ(s.largest_free_tokens, 30u);
  EXPECT_EQ(s.unusable_free_tokens, 80u);
  EXPECT_EQ(s.top_tokens, 70u);
  EXPECT_EQ(s.peak_reserved_bytes, 70 * kGeom.token_bytes());
}

TEST(Contig, ReleasingNeighboursMergesFreeSpace) {
  Config cfg = config(Policy::ContigReserve, 4);
  cfg.max_seq_tokens = 4;
  Box box(cfg);
  std::vector<SeqId> ids;
  for (int i = 0; i < 4; ++i) ids.push_back(box.create());
  box.m->release(ids[0]);
  box.m->release(ids[2]);
  EXPECT_EQ(box.m->stats().free_extents, 2u);
  box.m->release(ids[1]);
  EXPECT_EQ(box.m->stats().free_extents, 1u);
  box.m->release(ids[3]);
  EXPECT_EQ(box.m->stats().largest_free_tokens, 16u);
  EXPECT_EQ(box.m->stats().free_extents, 1u);
}

TEST(ContigReserve, ReservesTheHintAndRejectsLongerAppends) {
  Box box(config(Policy::ContigReserve, 32));
  SeqId a = box.create(6);
  EXPECT_EQ(box.m->view(a).capacity, 6u);
  EXPECT_EQ(box.append(a, range(0, 7)), Status::TooLong);
  EXPECT_EQ(box.append(a, range(0, 6)), Status::Ok);
  SeqId out = 0;
  EXPECT_EQ(box.m->fork(a, 3, &out), Status::TooLong);
  SeqId b = box.fork(a, 9);
  EXPECT_EQ(box.m->view(b).capacity, 9u);
  EXPECT_EQ(box.m->stats().copied_tokens, 6u);
}

TEST(ContigReserve, ForkOutOfMemoryIsAllOrNothing) {
  Config cfg = config(Policy::ContigReserve, 4);
  cfg.max_seq_tokens = 10;
  Box box(cfg);
  SeqId a = box.create();
  Stats before = box.m->stats();
  SeqId out = 0;
  EXPECT_EQ(box.m->fork(a, 0, &out), Status::OutOfMemory);
  expect_only_ooms_changed(before, box.m->stats());
}

Config realloc_config(uint64_t tokens) {
  Config cfg = config(Policy::ContigRealloc, 1);
  cfg.pool_bytes = tokens * kGeom.token_bytes();
  cfg.realloc_min_tokens = 4;
  return cfg;
}

TEST(ContigRealloc, MovesWhenBlockedAndGrowsInPlaceWhenFree) {
  Box box(realloc_config(64));
  SeqId a = box.create();
  EXPECT_EQ(box.m->view(a).capacity, 0u);
  box.append(a, range(0, 4));
  SeqId b = box.create(1);
  box.append(a, range(4, 1));
  Stats s = box.m->stats();
  EXPECT_EQ(s.realloc_moves, 1u);
  EXPECT_EQ(s.copied_tokens, 4u);
  EXPECT_EQ(s.reserved_tokens, 12u);
  EXPECT_EQ(s.peak_reserved_bytes, 16 * kGeom.token_bytes());
  EXPECT_EQ(s.region_allocs, 3u);
  box.m->release(b);
  box.append(a, range(5, 8));
  s = box.m->stats();
  EXPECT_EQ(s.realloc_inplace, 1u);
  EXPECT_EQ(s.region_allocs, 3u);
  EXPECT_EQ(box.m->view(a).capacity, 16u);
  EXPECT_EQ(box.m->view(a).base, 8 * kGeom.token_bytes());
}

TEST(ContigRealloc, FallsBackToTheExactNeed) {
  Box box(realloc_config(7));
  SeqId a = box.create();
  box.append(a, range(0, 4));
  EXPECT_EQ(box.append(a, range(4, 3)), Status::Ok);
  EXPECT_EQ(box.m->view(a).capacity, 7u);
  Stats before = box.m->stats();
  EXPECT_EQ(box.append(a, range(7, 1)), Status::OutOfMemory);
  expect_only_ooms_changed(before, box.m->stats());
}

TEST(ContigRealloc, RoundsAndClampsCapacity) {
  Config cfg = realloc_config(64);
  cfg.realloc_round_tokens = 6;
  cfg.realloc_growth_pct = 50;
  cfg.max_seq_tokens = 20;
  Box box(cfg);
  SeqId a = box.create(1);
  EXPECT_EQ(box.m->view(a).capacity, 6u);
  box.append(a, range(0, 7));
  EXPECT_EQ(box.m->view(a).capacity, 12u);
  box.append(a, range(7, 12));
  EXPECT_EQ(box.m->view(a).capacity, 20u);
  SeqId b = box.fork(a, 3);
  EXPECT_EQ(box.m->view(b).capacity, 20u);
}

TEST(Meta, GrowsWithPageTablesAndShrinksOnRelease) {
  Box box(config(Policy::Paged, 1024));
  uint64_t empty = box.m->stats().meta_bytes;
  SeqId a = box.create();
  box.append(a, range(0, 4096));
  uint64_t full = box.m->stats().meta_bytes;
  EXPECT_GE(full, empty + 1024 * sizeof(PageId));
  box.m->release(a);
  EXPECT_LT(box.m->stats().meta_bytes, full);
}

}
