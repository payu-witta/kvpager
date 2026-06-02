#include "model.hpp"

namespace kvmodel {
namespace {

class ModelLockstep : public testing::TestWithParam<Policy> {};

TEST_P(ModelLockstep, RandomOperations) {
  Policy policy = GetParam();
  Stats sum;
  uint64_t seen[4] = {};
  for (uint64_t seed = 1; seed <= 200; ++seed) {
    Config cfg = random_config(policy, seed);
    auto arena = kvpager::make_null_arena(cfg.pool_bytes);
    Lockstep sim(cfg, seed, *arena);
    ASSERT_TRUE(sim.run(1200));
    for (const Record& r : sim.trace) ++seen[static_cast<int>(r.status)];
    const Stats& s = sim.trace.back().stats;
    sum.forks += s.forks;
    sum.evictions += s.evictions;
    sum.cow_copies += s.cow_copies;
    sum.fork_copies += s.fork_copies;
    sum.realloc_moves += s.realloc_moves;
    sum.realloc_inplace += s.realloc_inplace;
    sum.hit_blocks += s.hit_blocks;
    sum.seals += s.seals;
    sum.seal_dups += s.seal_dups;
    sum.ooms += s.ooms;
  }
  for (uint64_t n : seen) EXPECT_GT(n, 0u);
  EXPECT_GT(sum.forks, 0u);
  EXPECT_GT(sum.ooms, 0u);
  if (has_prefix(policy)) {
    EXPECT_GT(sum.seals, 0u);
    EXPECT_GT(sum.hit_blocks, 0u);
    EXPECT_GT(sum.seal_dups, 0u);
    EXPECT_GT(sum.evictions, 0u);
  }
  if (has_cow(policy)) EXPECT_GT(sum.cow_copies, 0u);
  else EXPECT_GT(sum.fork_copies, 0u);
  if (policy == Policy::ContigRealloc) {
    EXPECT_GT(sum.realloc_moves, 0u);
    EXPECT_GT(sum.realloc_inplace, 0u);
  }
}

INSTANTIATE_TEST_SUITE_P(Policies, ModelLockstep, testing::ValuesIn(policies), policy_name);

TEST(ModelClosedForm, SharedPrefixSavesWholeBlocks) {
  for (uint32_t b : {1, 2, 3, 4, 8, 16}) {
    for (uint32_t n = 1; n <= 7; ++n) {
      for (uint32_t len = 0; len <= 4 * b + 1; ++len) {
        SCOPED_TRACE(testing::Message() << "b=" << b << " n=" << n << " L=" << len);
        uint64_t active[2] = {};
        for (int shared = 0; shared < 2; ++shared) {
          Config cfg;
          cfg.geom = {2, 2, 4, 2, b};
          cfg.policy = shared ? Policy::PagedPrefixCow : Policy::Paged;
          cfg.pool_bytes = 600 * cfg.geom.page_bytes();
          auto arena = kvpager::make_null_arena(cfg.pool_bytes);
          auto mgr = kvpager::make_manager(cfg, *arena);
          for (uint32_t i = 0; i < n; ++i) {
            std::vector<Token> toks(len);
            for (uint32_t t = 0; t < len; ++t) toks[t] = t % 5;
            toks.insert(toks.end(), 1 + i % 3, 1000 + i);
            SeqId id = 0;
            ASSERT_EQ(mgr->create(0, &id), Status::Ok);
            uint32_t m = mgr->match_prefix(id, toks);
            ASSERT_EQ(m, shared && i > 0 ? len / b * b : 0);
            ASSERT_EQ(mgr->append(id, std::span<const Token>(toks).subspan(m), false), Status::Ok);
            ASSERT_EQ(mgr->seal(id), Status::Ok);
          }
          active[shared] = mgr->stats().active_pages;
        }
        ASSERT_EQ(active[0] - active[1], uint64_t{n - 1} * (len / b));
      }
    }
  }
}

}
}
