#pragma once

#include <algorithm>
#include <cstdint>

#include "kvpager/kvpager.h"

namespace kvpager {

template <class F>
void for_each_row_run(const Geometry& g, const SeqView& v, uint32_t layer, uint32_t first, uint32_t count, F&& f) {
  uint64_t row = g.row_bytes();
  for (uint32_t kv = 0; kv < 2; ++kv) {
    for (uint32_t h = 0; h < g.kv_heads; ++h) {
      for (uint32_t i = 0; i < count;) {
        uint32_t t = first + i;
        uint64_t slab;
        uint32_t n = 1;
        if (v.pages.empty()) {
          slab = v.base + t * g.token_bytes() + g.token_offset(layer, kv, h);
        } else {
          uint32_t slot = t % g.block_tokens;
          n = std::min(g.block_tokens - slot, count - i);
          slab = v.pages[t / g.block_tokens] * g.page_bytes() + g.page_offset(layer, kv, h, slot);
        }
        f(slab, (uint64_t{h} * count + i) * row, n * row, kv);
        i += n;
      }
    }
  }
}

}
