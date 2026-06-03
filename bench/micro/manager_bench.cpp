#include <benchmark/benchmark.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

#include "kvpager/kvpager.h"

using namespace kvpager;

namespace {

using Clock = std::chrono::steady_clock;

struct Model {
  const char* name;
  Geometry geom;
  uint64_t pool_bytes;
};

constexpr Model kModels[] = {
  {"g0_qwen25_05b", {24, 2, 64, 2, 16}, uint64_t{6} << 30},
  {"sim_llama31_8b", {32, 8, 128, 2, 16}, uint64_t{80} << 30},
  {"sim_qwen3_8b", {36, 8, 128, 2, 16}, uint64_t{80} << 30},
  {"sim_llama2_7b", {32, 32, 128, 2, 16}, uint64_t{80} << 30}
};
constexpr Policy kPolicies[] = {Policy::ContigReserve, Policy::ContigRealloc, Policy::Paged, Policy::PagedPrefix, Policy::PagedCow, Policy::PagedPrefixCow};
constexpr uint32_t kMaxLen = 4096;
constexpr uint32_t kRestart = 2048;
constexpr int kRepetitions = 7;

void check(Status s) {
  if (s == Status::Ok) return;
  std::fprintf(stderr, "operation failed with status %d\n", static_cast<int>(s));
  std::exit(1);
}

struct Bench {
  std::unique_ptr<Arena> arena;
  std::unique_ptr<Manager> m;
  std::mt19937 rng{1};
  Token next = 0;
  std::vector<Token> buf;

  Bench(Policy p, const Model& model, uint32_t max_seq = kMaxLen, bool best_fit = false) {
    Config cfg;
    cfg.geom = model.geom;
    cfg.policy = p;
    cfg.pool_bytes = model.pool_bytes;
    cfg.max_seq_tokens = max_seq;
    cfg.realloc_min_tokens = 64;
    cfg.best_fit = best_fit;
    arena = make_null_arena(cfg.pool_bytes);
    m = make_manager(cfg, *arena);
    for (int i = 0; i < 8; ++i) prompt(uniform(256, 1024));
    for (int i = 0; has_prefix(p) && i < 64; ++i) check(m->release(prompt(1024)));
  }

  const std::vector<Token>& fresh(size_t n) {
    buf.resize(n);
    for (Token& t : buf) t = next++;
    return buf;
  }

  uint32_t uniform(uint32_t lo, uint32_t hi) { return std::uniform_int_distribution<uint32_t>(lo, hi)(rng); }

  SeqId create(uint32_t reserve = 0) {
    SeqId id = 0;
    check(m->create(reserve, &id));
    return id;
  }

  SeqId prompt(uint32_t n) {
    SeqId id = create();
    check(m->append(id, fresh(n), true));
    return id;
  }

  SeqId fork(SeqId parent) {
    SeqId id = 0;
    check(m->fork(parent, 0, &id));
    return id;
  }
};

double timer_ns() {
  static const double cost = [] {
    std::vector<double> d(100001);
    for (double& x : d) {
      auto a = Clock::now();
      auto b = Clock::now();
      x = std::chrono::duration<double, std::nano>(b - a).count();
    }
    std::nth_element(d.begin(), d.begin() + d.size() / 2, d.end());
    return d[d.size() / 2];
  }();
  return cost;
}

template <class S, class O, class T>
void measure(benchmark::State& state, S&& setup, O&& op, T&& teardown) {
  for (benchmark::IterationCount i = 0; i < state.max_iterations / 10; ++i) {
    setup();
    op();
    teardown();
  }
  std::vector<double> ns;
  ns.reserve(state.max_iterations);
  for (auto _ : state) {
    setup();
    auto a = Clock::now();
    op();
    auto b = Clock::now();
    state.SetIterationTime(std::chrono::duration<double>(b - a).count());
    ns.push_back(std::chrono::duration<double, std::nano>(b - a).count());
    teardown();
  }
  std::sort(ns.begin(), ns.end());
  state.counters["p50_ns"] = ns[(ns.size() - 1) / 2];
  state.counters["p99_ns"] = ns[(ns.size() - 1) * 99 / 100];
  state.counters["timer_ns"] = timer_ns();
}

void none() {}

void create(benchmark::State& state, Policy p, const Model& model) {
  Bench b(p, model);
  SeqId id = 0;
  measure(state, none, [&] { check(b.m->create(0, &id)); }, [&] { check(b.m->release(id)); });
}

enum class Phase { Any, NewBlock, FillBlock };

void decode(benchmark::State& state, Policy p, const Model& model, Phase phase, bool full_cache) {
  Bench b(p, model, kRestart);
  while (full_cache && b.m->stats().free_pages > 0) check(b.m->release(b.prompt(std::min<uint64_t>(1024, b.m->stats().free_pages * model.geom.block_tokens))));
  std::vector<SeqId> ids;
  for (int i = 0; i < 32; ++i) ids.push_back(b.prompt(b.uniform(1, kRestart - 1)));
  size_t i = 0;
  Token tok = 0;
  auto advance = [&] {
    if (b.m->view(ids[i]).tokens >= kRestart) {
      check(b.m->release(ids[i]));
      ids[i] = b.prompt(b.uniform(1, 64));
    }
    i = (i + 1) % ids.size();
  };
  auto step = [&] { check(b.m->append(ids[i], {&tok, 1}, true)); };
  auto setup = [&] {
    uint32_t bt = model.geom.block_tokens;
    while (phase != Phase::Any && b.m->view(ids[i]).tokens % bt != (phase == Phase::NewBlock ? 0 : bt - 1)) {
      tok = b.next++;
      step();
      advance();
    }
    tok = b.next++;
  };
  measure(state, setup, step, advance);
  state.counters["evictions"] = static_cast<double>(b.m->stats().evictions);
}

void decode_step(benchmark::State& state, Policy p, const Model& model, int n) {
  Bench b(p, model, kRestart);
  std::vector<SeqId> ids;
  for (int i = 0; i < n; ++i) ids.push_back(b.prompt(b.uniform(1, kRestart - 1)));
  std::vector<Token> toks;
  auto setup = [&] { toks = b.fresh(n); };
  auto op = [&] {
    for (int i = 0; i < n; ++i) check(b.m->append(ids[i], {&toks[i], 1}, true));
  };
  auto teardown = [&] {
    for (SeqId& id : ids) {
      if (b.m->view(id).tokens < kRestart) continue;
      check(b.m->release(id));
      id = b.prompt(b.uniform(1, 64));
    }
  };
  measure(state, setup, op, teardown);
}

void prompt_append(benchmark::State& state, Policy p, const Model& model, uint32_t n) {
  Bench b(p, model);
  SeqId id = 0;
  auto setup = [&] {
    id = b.create();
    b.fresh(n);
  };
  auto teardown = [&] {
    check(b.m->seal(id));
    check(b.m->release(id));
  };
  measure(state, setup, [&] { check(b.m->append(id, b.buf, false)); }, teardown);
}

void prompt_seal(benchmark::State& state, Policy p, const Model& model, uint32_t n) {
  Bench b(p, model);
  SeqId id = 0;
  auto setup = [&] {
    id = b.create();
    check(b.m->append(id, b.fresh(n), false));
  };
  measure(state, setup, [&] { check(b.m->seal(id)); }, [&] { check(b.m->release(id)); });
}

void fork(benchmark::State& state, Policy p, const Model& model, uint32_t n) {
  Bench b(p, model);
  SeqId parent = b.prompt(n + 5);
  SeqId child = 0;
  measure(state, none, [&] { check(b.m->fork(parent, 0, &child)); }, [&] { check(b.m->release(child)); });
}

void fork_append(benchmark::State& state, Policy p, const Model& model, uint32_t n) {
  Bench b(p, model);
  SeqId parent = b.prompt(n + 5);
  SeqId child = 0;
  Token tok = 0;
  auto setup = [&] {
    child = b.fork(parent);
    tok = b.next++;
  };
  measure(state, setup, [&] { check(b.m->append(child, {&tok, 1}, true)); }, [&] { check(b.m->release(child)); });
}

void release(benchmark::State& state, Policy p, const Model& model, uint32_t n) {
  Bench b(p, model);
  SeqId id = 0;
  measure(state, [&] { id = b.prompt(n); }, [&] { check(b.m->release(id)); }, none);
}

enum class Cache { Active, Cached, Miss };

void match(benchmark::State& state, Policy p, const Model& model, uint32_t n, Cache kind) {
  Bench b(p, model, 0);
  std::vector<Token> toks = b.fresh(n);
  SeqId seed = b.create();
  check(b.m->append(seed, toks, true));
  if (kind == Cache::Cached) check(b.m->release(seed));
  if (kind == Cache::Miss) toks = b.fresh(n);
  auto tail = b.fresh(model.geom.block_tokens);
  toks.insert(toks.end(), tail.begin(), tail.end());
  uint32_t want = kind == Cache::Miss ? 0 : n;
  SeqId id = 0;
  uint32_t got = 0;
  auto teardown = [&] {
    if (got != want) {
      std::fprintf(stderr, "match_prefix returned %u, expected %u\n", got, want);
      std::exit(1);
    }
    check(b.m->release(id));
  };
  measure(state, [&] { id = b.create(); }, [&] { got = b.m->match_prefix(id, toks); }, teardown);
}

void fragmented(benchmark::State& state, Policy p, int regions, bool best_fit) {
  Geometry g = kModels[0].geom;
  Model model{"fragmented", g, (uint64_t{1} << 23) * g.token_bytes()};
  Bench b(p, model, kMaxLen, best_fit);
  std::vector<SeqId> ids;
  for (int i = 0; i < 2 * regions; ++i) ids.push_back(b.create(b.uniform(16, 256)));
  for (int i = 0; i < 2 * regions; i += 2) check(b.m->release(ids[i]));
  SeqId id = 0;
  uint32_t want = 0;
  measure(state, [&] { want = b.uniform(16, 256); }, [&] { check(b.m->create(want, &id)); }, [&] { check(b.m->release(id)); });
  state.counters["free_extents"] = static_cast<double>(b.m->stats().free_extents);
}

void metadata(benchmark::State& state, Policy p, const Model& model) {
  Bench b(p, model, 1024);
  uint64_t seqs = model.pool_bytes / model.geom.token_bytes() / 1024;
  while (b.m->stats().live_seqs + 1 < seqs) b.prompt(1024);
  Stats s;
  for (auto _ : state) s = b.m->stats();
  state.counters["meta_bytes"] = static_cast<double>(s.meta_bytes);
  state.counters["kv_bytes"] = static_cast<double>(s.reserved_bytes);
  state.counters["live_seqs"] = static_cast<double>(s.live_seqs);
}

template <class F>
void add(const std::string& name, int iterations, F fn) {
  auto lo = [](const std::vector<double>& v) { return *std::min_element(v.begin(), v.end()); };
  auto hi = [](const std::vector<double>& v) { return *std::max_element(v.begin(), v.end()); };
  benchmark::RegisterBenchmark(name, fn)->UseManualTime()->Iterations(iterations)->Repetitions(kRepetitions)->ComputeStatistics("min", lo)->ComputeStatistics("max", hi)->Unit(benchmark::kNanosecond);
}

void register_all() {
  for (const Model& model : kModels) {
    for (Policy p : kPolicies) {
      std::string tail = "/" + std::string(to_string(p)) + "/" + model.name;
      const Model* m = &model;
      benchmark::RegisterBenchmark("metadata" + tail, [=](benchmark::State& s) { metadata(s, p, *m); })->Iterations(1);
      add("create" + tail, 50000, [=](benchmark::State& s) { create(s, p, *m); });
      add("decode" + tail, 50000, [=](benchmark::State& s) { decode(s, p, *m, Phase::Any, false); });
      add("decode_new_block" + tail, 20000, [=](benchmark::State& s) { decode(s, p, *m, Phase::NewBlock, false); });
      add("decode_fill_block" + tail, 20000, [=](benchmark::State& s) { decode(s, p, *m, Phase::FillBlock, false); });
      for (int n : {1, 16, 64}) add("decode_step" + tail + "/seqs:" + std::to_string(n), 5000, [=](benchmark::State& s) { decode_step(s, p, *m, n); });
      for (uint32_t n : {512, 2048}) {
        std::string len = "/len:" + std::to_string(n);
        add("prompt_append" + tail + len, 5000, [=](benchmark::State& s) { prompt_append(s, p, *m, n); });
        add("prompt_seal" + tail + len, 5000, [=](benchmark::State& s) { prompt_seal(s, p, *m, n); });
        add("fork" + tail + len, 10000, [=](benchmark::State& s) { fork(s, p, *m, n); });
        add("fork_append" + tail + len, 10000, [=](benchmark::State& s) { fork_append(s, p, *m, n); });
        add("release" + tail + len, 5000, [=](benchmark::State& s) { release(s, p, *m, n); });
      }
      if (!has_prefix(p)) continue;
      add("decode_evict" + tail, 20000, [=](benchmark::State& s) { decode(s, p, *m, Phase::NewBlock, true); });
      for (uint32_t n : {64, 512, 4096}) {
        std::string len = "/len:" + std::to_string(n);
        add("match_hit_active" + tail + len, 20000, [=](benchmark::State& s) { match(s, p, *m, n, Cache::Active); });
        add("match_hit_cached" + tail + len, 20000, [=](benchmark::State& s) { match(s, p, *m, n, Cache::Cached); });
        add("match_miss" + tail + len, 20000, [=](benchmark::State& s) { match(s, p, *m, n, Cache::Miss); });
      }
    }
  }
  for (Policy p : {Policy::ContigReserve, Policy::ContigRealloc}) {
    for (bool best : {false, true}) {
      for (int n : {64, 1024, 8192}) add("alloc_fragmented/" + std::string(to_string(p)) + (best ? "/best_fit" : "/first_fit") + "/regions:" + std::to_string(n), 20000, [=](benchmark::State& s) { fragmented(s, p, n, best); });
    }
  }
}

}

int main(int argc, char** argv) {
  register_all();
  benchmark::Initialize(&argc, argv);
  if (benchmark::ReportUnrecognizedArguments(argc, argv)) return 1;
  benchmark::RunSpecifiedBenchmarks();
  benchmark::Shutdown();
  return 0;
}
