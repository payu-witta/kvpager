#pragma once

#include <charconv>
#include <fstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "kvpager/trace.h"

namespace replay {

class Fields {
 public:
  explicit Fields(std::string_view line) : rest_(line) {}

  std::string_view word() {
    if (done_) throw std::runtime_error("missing field");
    auto cut = rest_.find(' ');
    auto head = rest_.substr(0, cut);
    done_ = cut == std::string_view::npos;
    if (!done_) rest_.remove_prefix(cut + 1);
    return head;
  }

  template <class T>
  T number() {
    auto s = word();
    T x{};
    auto [end, err] = std::from_chars(s.data(), s.data() + s.size(), x);
    if (err != std::errc{} || end != s.data() + s.size()) throw std::runtime_error("bad number");
    return x;
  }

  bool done() const { return done_; }

 private:
  std::string_view rest_;
  bool done_ = false;
};

inline kvpager::trace::Event parse_event(std::string_view line) {
  using kvpager::trace::Op;
  Fields f(line);
  kvpager::trace::Event e;
  e.t_us = f.number<uint64_t>();
  auto op = f.word();
  if (op.size() != 1 || std::string_view("CPKDFR").find(op[0]) == std::string_view::npos) throw std::runtime_error("unknown op");
  e.op = static_cast<Op>(op[0]);
  e.seq = f.number<uint32_t>();
  if (e.op == Op::Fork) e.parent = f.number<uint32_t>();
  if (e.op == Op::Create || e.op == Op::Fork) e.final_tokens = f.number<uint32_t>();
  if (e.op == Op::Prompt || e.op == Op::Decode) {
    auto n = f.number<uint32_t>();
    if (n == 0) throw std::runtime_error("empty token list");
    e.toks.resize(n);
    for (auto& tok : e.toks) tok = f.number<kvpager::Token>();
  }
  if (!f.done()) throw std::runtime_error("trailing fields");
  return e;
}

inline std::vector<kvpager::trace::Event> read_trace(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) throw std::runtime_error("cannot open " + path);
  std::string line;
  if (!std::getline(in, line) || line != "kvtrace " + std::to_string(kvpager::trace::kVersion)) throw std::runtime_error(path + ": not a version 2 trace");
  std::vector<kvpager::trace::Event> events;
  for (size_t number = 2; std::getline(in, line); ++number) {
    if (line.starts_with('#')) continue;
    if (line.starts_with("meta ") && events.empty()) continue;
    try {
      events.push_back(parse_event(line));
      if (events.size() > 1 && events.back().t_us < events[events.size() - 2].t_us) throw std::runtime_error("time goes backwards");
    } catch (const std::runtime_error& e) {
      throw std::runtime_error(path + ":" + std::to_string(number) + ": " + e.what());
    }
  }
  return events;
}

}
