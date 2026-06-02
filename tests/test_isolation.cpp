#include "model.hpp"

namespace kvmodel {
namespace {

class Isolation : public testing::TestWithParam<Policy> {};

TEST_P(Isolation, EveryLiveSequenceReadsItsOwnData) {
  uint64_t copied = 0;
  uint64_t hits = 0;
  for (uint64_t seed = 1001; seed <= 1080; ++seed) {
    Config cfg = random_config(GetParam(), seed);
    auto arena = kvpager::make_host_arena(cfg.pool_bytes);
    Lockstep sim(cfg, seed, *arena);
    ASSERT_TRUE(sim.run(800));
    copied += sim.trace.back().stats.copied_tokens;
    hits += sim.trace.back().stats.hit_blocks;
  }
  EXPECT_GT(copied, 0u);
  if (has_prefix(GetParam())) {
    EXPECT_GT(hits, 0u);
  }
}

INSTANTIATE_TEST_SUITE_P(Policies, Isolation, testing::ValuesIn(policies), policy_name);

class Collisions : public testing::TestWithParam<Policy> {};

TEST_P(Collisions, HashBitsChangeOnlyConfirmFails) {
  uint64_t fails = 0;
  for (uint64_t seed = 2001; seed <= 2040; ++seed) {
    Config cfg = random_config(GetParam(), seed);
    cfg.pool_bytes = (8 + seed % 57) * cfg.geom.page_bytes();
    std::vector<Record> base;
    for (uint32_t bits : {64, 1, 3}) {
      cfg.hash_bits = bits;
      auto arena = kvpager::make_host_arena(cfg.pool_bytes);
      Lockstep sim(cfg, seed, *arena);
      ASSERT_TRUE(sim.run(800));
      if (bits == 64) {
        base = std::move(sim.trace);
        continue;
      }
      if (bits == 1) fails += sim.trace.back().stats.confirm_fails;
      ASSERT_EQ(sim.trace.size(), base.size());
      for (size_t i = 0; i < base.size(); ++i) {
        SCOPED_TRACE(testing::Message() << "seed " << seed << " op " << i << " " << describe(cfg));
        ASSERT_EQ(sim.trace[i].status, base[i].status);
        ASSERT_EQ(sim.trace[i].matched, base[i].matched);
        ASSERT_EQ(diff(base[i].stats, sim.trace[i].stats, {"confirm_fails"}), "");
      }
    }
  }
  EXPECT_GT(fails, 0u);
}

INSTANTIATE_TEST_SUITE_P(Policies, Collisions, testing::Values(Policy::PagedPrefix, Policy::PagedPrefixCow), policy_name);

}
}
