#include <algorithm>
#include <array>
#include <chrono>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "kvpager/kvpager.h"
#include "trace.hpp"

namespace {

using namespace kvpager;
using trace::Event;
using trace::Op;
using Clock = std::chrono::steady_clock;

enum Kind { Create, Fork, Release, Match, Prompt, Seal, Decode, Kinds };

constexpr std::array<const char*, Kinds> kind_names = {"create", "fork", "release", "match_prefix", "append_prompt", "seal", "append_decode"};

constexpr const char* usage =
    "usage: kvreplay --trace FILE --policy NAME --layers N --kv-heads N --head-dim N --pool-bytes N\n"
    "  [--dtype-bytes N] [--block-tokens N] [--max-seq-tokens N] [--keep-cached 0|1] [--hash-bits N]\n"
    "  [--realloc-min N] [--realloc-growth N] [--realloc-round N] [--best-fit 0|1] [--oracle-length 0|1]\n"
    "  [--arena null|host|cuda] [--device N] [--samples FILE] [--summary FILE] [--warmup N] [--repeats N]\n";

struct Options {
  std::map<std::string, std::string> values;

  std::string text(const std::string& key, const std::string& fallback = "") const {
    auto it = values.find(key);
    return it == values.end() ? fallback : it->second;
  }

  uint64_t number(const std::string& key, uint64_t fallback) const {
    auto it = values.find(key);
    return it == values.end() ? fallback : std::stoull(it->second);
  }

  uint64_t required(const std::string& key) const {
    if (!values.contains(key)) throw std::runtime_error("missing --" + key);
    return number(key, 0);
  }
};

struct Timings {
  std::array<std::vector<uint64_t>, Kinds> call;
  std::vector<uint64_t> copy;
};

Options parse_args(int argc, char** argv) {
  static const std::array known = {"trace", "policy", "layers", "kv-heads", "head-dim", "dtype-bytes", "block-tokens", "pool-bytes", "max-seq-tokens", "keep-cached", "hash-bits", "realloc-min", "realloc-growth", "realloc-round", "best-fit", "oracle-length", "arena", "device", "samples", "summary", "warmup", "repeats"};
  Options o;
  for (int i = 1; i < argc; i += 2) {
    std::string key = argv[i];
    if (!key.starts_with("--") || i + 1 == argc || std::find(known.begin(), known.end(), key.substr(2)) == known.end()) throw std::runtime_error("bad argument " + key);
    o.values[key.substr(2)] = argv[i + 1];
  }
  return o;
}

Policy parse_policy(const std::string& name) {
  for (auto p : {Policy::ContigReserve, Policy::ContigRealloc, Policy::Paged, Policy::PagedPrefix, Policy::PagedCow, Policy::PagedPrefixCow})
    if (to_string(p) == name) return p;
  throw std::runtime_error("unknown policy " + name);
}

Config make_config(const Options& o) {
  Config c;
  c.geom.layers = o.required("layers");
  c.geom.kv_heads = o.required("kv-heads");
  c.geom.head_dim = o.required("head-dim");
  c.geom.dtype_bytes = o.number("dtype-bytes", c.geom.dtype_bytes);
  c.geom.block_tokens = o.number("block-tokens", c.geom.block_tokens);
  c.policy = parse_policy(o.text("policy"));
  c.pool_bytes = o.required("pool-bytes");
  c.max_seq_tokens = o.number("max-seq-tokens", 0);
  c.keep_cached = o.number("keep-cached", 1);
  c.hash_bits = o.number("hash-bits", c.hash_bits);
  c.realloc_min_tokens = o.number("realloc-min", c.realloc_min_tokens);
  c.realloc_growth_pct = o.number("realloc-growth", c.realloc_growth_pct);
  c.realloc_round_tokens = o.number("realloc-round", c.realloc_round_tokens);
  c.best_fit = o.number("best-fit", 0);
  return c;
}

std::unique_ptr<Arena> make_arena(const Options& o, uint64_t bytes) {
  auto kind = o.text("arena", "null");
  if (kind == "null") return make_null_arena(bytes);
  if (kind == "host") return make_host_arena(bytes);
  if (kind == "cuda") return make_cuda_arena(bytes, o.number("device", 0));
  throw std::runtime_error("unknown arena " + kind);
}

uint64_t ns(Clock::time_point from, Clock::time_point to) { return std::chrono::duration_cast<std::chrono::nanoseconds>(to - from).count(); }

class Replayer {
 public:
  Replayer(Manager& m, Arena& arena, bool oracle_length, Timings* times) : m_(m), arena_(arena), oracle_length_(oracle_length), times_(times) {}

  const char* apply(const Event& e) {
    uint32_t hint = oracle_length_ ? e.final_tokens : 0;
    if (e.op == Op::Create || e.op == Op::Fork) {
      SeqId id = 0, parent = 0;
      if (e.op == Op::Fork) {
        auto found = live_.find(e.parent);
        if (found == live_.end()) return "skip";
        parent = found->second;
      }
      auto status = e.op == Op::Create ? timed(Create, [&] { return m_.create(hint, &id); }) : timed(Fork, [&] { return m_.fork(parent, hint, &id); });
      if (status == Status::Ok) live_[e.seq] = id;
      return name(status);
    }
    auto it = live_.find(e.seq);
    if (it == live_.end()) return "skip";
    auto id = it->second;
    if (e.op == Op::Release) {
      live_.erase(it);
      return name(timed(Release, [&] { return m_.release(id); }));
    }
    if (e.op == Op::Seal) return name(timed(Seal, [&] { return m_.seal(id); }));
    std::span<const Token> toks(e.toks);
    size_t step = 1;
    if (e.op == Op::Prompt) {
      toks = toks.subspan(timed(Match, [&] { return m_.match_prefix(id, toks); }));
      step = toks.size();
    }
    for (size_t i = 0; i < toks.size(); i += step) {
      auto status = timed(e.op == Op::Prompt ? Prompt : Decode, [&] { return m_.append(id, toks.subspan(i, step), e.op == Op::Decode); });
      if (status != Status::Ok) {
        live_.erase(e.seq);
        m_.release(id);
        return name(status);
      }
    }
    return "ok";
  }

 private:
  static const char* name(Status s) {
    if (s == Status::Ok) return "ok";
    if (s == Status::OutOfMemory) return "oom";
    if (s == Status::TooLong) return "toolong";
    throw std::runtime_error("manager returned BadSeq for a live sequence");
  }

  template <class F>
  auto timed(Kind kind, F&& call) -> decltype(call()) {
    if (!times_) return call();
    auto copied = m_.stats().copied_tokens;
    auto start = Clock::now();
    auto result = call();
    auto stop = Clock::now();
    times_->call[kind].push_back(ns(start, stop));
    if (m_.stats().copied_tokens != copied) {
      auto resume = Clock::now();
      arena_.sync();
      times_->copy.push_back(ns(start, stop) + ns(resume, Clock::now()));
    }
    return result;
  }

  Manager& m_;
  Arena& arena_;
  bool oracle_length_;
  Timings* times_;
  std::map<uint32_t, SeqId> live_;
};

void write_stats(std::ostream& out, const Stats& s) {
  const char* sep = "";
  out << '{';
  for_each_stat(s, [&](const char* key, uint64_t x) {
    out << sep << '"' << key << "\":" << x;
    sep = ",";
  });
  out << '}';
}

void write_percentiles(std::ostream& out, std::vector<uint64_t> x) {
  std::sort(x.begin(), x.end());
  auto at = [&](size_t pct) { return x.empty() ? 0 : x[(x.size() * pct + 99) / 100 - 1]; };
  out << "{\"n\":" << x.size() << ",\"p50_ns\":" << at(50) << ",\"p99_ns\":" << at(99) << '}';
}

void write_timings(std::ostream& out, const Timings& t) {
  out << '{';
  for (int k = 0; k < Kinds; ++k) {
    out << '"' << kind_names[k] << "\":";
    write_percentiles(out, t.call[k]);
    out << ',';
  }
  out << "\"copying_ops_with_sync\":";
  write_percentiles(out, t.copy);
  out << '}';
}

uint64_t clock_overhead_ns() {
  std::vector<uint64_t> x(100000);
  for (auto& d : x) {
    auto start = Clock::now();
    d = ns(start, Clock::now());
  }
  std::nth_element(x.begin(), x.begin() + x.size() / 2, x.end());
  return x[x.size() / 2];
}

void run(const Options& o) {
  auto events = replay::read_trace(o.text("trace"));
  auto cfg = make_config(o);
  bool oracle_length = o.number("oracle-length", 0);
  auto arena = make_arena(o, cfg.pool_bytes);

  std::ofstream samples;
  if (auto path = o.text("samples"); !path.empty()) {
    samples.open(path, std::ios::binary);
    if (!samples) throw std::runtime_error("cannot write " + path);
    samples << "event,t_us,op,seq,status";
    for_each_stat(Stats{}, [&](const char* key, uint64_t) { samples << ',' << key; });
    samples << '\n';
  }

  auto m = make_manager(cfg, *arena);
  Replayer replayer(*m, *arena, oracle_length, nullptr);
  for (size_t i = 0; i < events.size(); ++i) {
    const auto& e = events[i];
    auto status = replayer.apply(e);
    if (!samples.is_open()) continue;
    samples << i << ',' << e.t_us << ',' << static_cast<char>(e.op) << ',' << e.seq << ',' << status;
    for_each_stat(m->stats(), [&](const char*, uint64_t x) { samples << ',' << x; });
    samples << '\n';
  }
  arena->sync();
  if (samples.is_open() && !samples.flush()) throw std::runtime_error("failed writing samples");
  auto final_stats = m->stats();
  m.reset();

  std::vector<Timings> repeats;
  auto warmup = o.number("warmup", 1);
  for (uint64_t r = 0; r < o.number("repeats", 0) + (o.number("repeats", 0) ? warmup : 0); ++r) {
    auto timed_manager = make_manager(cfg, *arena);
    Timings t;
    Replayer timed_replayer(*timed_manager, *arena, oracle_length, &t);
    for (const auto& e : events) timed_replayer.apply(e);
    arena->sync();
    if (r >= warmup) repeats.push_back(std::move(t));
  }

  auto path = o.text("summary");
  std::ofstream file;
  if (!path.empty()) file.open(path, std::ios::binary);
  std::ostream& out = path.empty() ? std::cout : file;
  out << "{\"events\":" << events.size() << ",\"final\":";
  write_stats(out, final_stats);
  if (!repeats.empty()) {
    out << ",\"clock_overhead_ns\":" << clock_overhead_ns() << ",\"repeats\":[";
    for (size_t r = 0; r < repeats.size(); ++r) {
      if (r) out << ',';
      write_timings(out, repeats[r]);
    }
    out << ']';
  }
  out << "}\n";
  if (!out.flush()) throw std::runtime_error("failed writing the summary");
}

}

int main(int argc, char** argv) {
  try {
    if (argc == 2 && std::string_view(argv[1]) == "--help") {
      std::cout << usage;
      return 0;
    }
    run(parse_args(argc, argv));
  } catch (const std::exception& e) {
    std::cerr << "kvreplay: " << e.what() << '\n' << usage;
    return 1;
  }
}
