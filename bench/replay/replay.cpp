#include <algorithm>
#include <array>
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

constexpr const char* usage =
    "usage: kvreplay --trace FILE --policy NAME --layers N --kv-heads N --head-dim N --pool-bytes N\n"
    "  [--dtype-bytes N] [--block-tokens N] [--max-seq-tokens N] [--keep-cached 0|1] [--hash-bits N]\n"
    "  [--realloc-min N] [--realloc-growth N] [--realloc-round N] [--best-fit 0|1] [--oracle-length 0|1]\n"
    "  [--arena null|host|cuda] [--device N] [--samples FILE] [--summary FILE]\n";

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

Options parse_args(int argc, char** argv) {
  static const std::array known = {"trace", "policy", "layers", "kv-heads", "head-dim", "dtype-bytes", "block-tokens", "pool-bytes", "max-seq-tokens", "keep-cached", "hash-bits", "realloc-min", "realloc-growth", "realloc-round", "best-fit", "oracle-length", "arena", "device", "samples", "summary"};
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

class Replayer {
 public:
  Replayer(Manager& m, bool oracle_length) : m_(m), oracle_length_(oracle_length) {}

  const char* apply(const Event& e) {
    uint32_t hint = oracle_length_ ? e.final_tokens : 0;
    if (e.op == Op::Create || e.op == Op::Fork) {
      SeqId id = 0, parent = 0;
      if (e.op == Op::Fork) {
        auto found = live_.find(e.parent);
        if (found == live_.end()) return "skip";
        parent = found->second;
      }
      auto status = e.op == Op::Create ? m_.create(hint, &id) : m_.fork(parent, hint, &id);
      if (status == Status::Ok) live_[e.seq] = id;
      return name(status);
    }
    auto it = live_.find(e.seq);
    if (it == live_.end()) return "skip";
    auto id = it->second;
    if (e.op == Op::Release) {
      live_.erase(it);
      return name(m_.release(id));
    }
    if (e.op == Op::Seal) return name(m_.seal(id));
    std::span<const Token> toks(e.toks);
    size_t step = 1;
    if (e.op == Op::Prompt) {
      toks = toks.subspan(m_.match_prefix(id, toks));
      step = toks.size();
    }
    for (size_t i = 0; i < toks.size(); i += step) {
      auto status = m_.append(id, toks.subspan(i, step), e.op == Op::Decode);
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

  Manager& m_;
  bool oracle_length_;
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
  Replayer replayer(*m, oracle_length);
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

  auto path = o.text("summary");
  std::ofstream file;
  if (!path.empty()) file.open(path, std::ios::binary);
  std::ostream& out = path.empty() ? std::cout : file;
  out << "{\"events\":" << events.size() << ",\"final\":";
  write_stats(out, m->stats());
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
