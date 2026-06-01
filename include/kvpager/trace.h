#pragma once

#include <cstdint>
#include <vector>

#include "kvpager/kvpager.h"

namespace kvpager::trace {

inline constexpr int kVersion = 2;

enum class Op : char { Create = 'C', Prompt = 'P', Seal = 'K', Decode = 'D', Fork = 'F', Release = 'R' };

struct Event {
  uint64_t t_us = 0;
  Op op = Op::Create;
  uint32_t seq = 0;
  uint32_t parent = 0;
  uint32_t final_tokens = 0;
  std::vector<Token> toks;
};

}
