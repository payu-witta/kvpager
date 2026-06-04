#pragma once

#include <cstdint>

#include "kvpager/kvpager.h"

namespace kvpager {

struct AttentionBatch {
  uint32_t batch = 0;
  uint32_t q_heads = 0;
  uint32_t max_len = 0;
  const void* query = nullptr;
  const uint32_t* lengths = nullptr;
  float* out = nullptr;
};

void attention_dense(const Geometry& g, const AttentionBatch& a, const void* k, const void* v);
void attention_paged(const Geometry& g, const AttentionBatch& a, const void* slab, uint32_t layer, const PageId* tables, uint32_t table_stride);
void copy_pages(void* slab, const PageId* src, const PageId* dst, uint32_t n, uint64_t page_bytes);

}
