#pragma once

#include <cstdint>

#define KVPAGER_STATS(X) \
  X(live_seqs) \
  X(live_tokens) \
  X(logical_blocks) \
  X(active_pages) \
  X(shared_pages) \
  X(cached_pages) \
  X(free_pages) \
  X(filled_tokens) \
  X(regions) \
  X(reserved_tokens) \
  X(free_tokens) \
  X(free_extents) \
  X(largest_free_tokens) \
  X(unusable_free_tokens) \
  X(top_tokens) \
  X(reserved_bytes) \
  X(used_bytes) \
  X(peak_reserved_bytes) \
  X(meta_bytes) \
  X(creates) \
  X(forks) \
  X(releases) \
  X(appends) \
  X(appended_tokens) \
  X(page_allocs) \
  X(region_allocs) \
  X(evictions) \
  X(cow_copies) \
  X(fork_copies) \
  X(realloc_moves) \
  X(realloc_inplace) \
  X(copied_tokens) \
  X(lookups) \
  X(lookup_blocks) \
  X(hit_blocks) \
  X(seals) \
  X(seal_dups) \
  X(confirm_fails) \
  X(ooms)

namespace kvpager {

struct Stats {
#define X(name) uint64_t name = 0;
  KVPAGER_STATS(X)
#undef X
};

template <class F>
void for_each_stat(const Stats& s, F&& f) {
#define X(name) f(#name, s.name);
  KVPAGER_STATS(X)
#undef X
}

}
