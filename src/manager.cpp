#include <limits>
#include <stdexcept>

#include "managers.hpp"

namespace kvpager {

std::unique_ptr<Manager> make_manager(const Config& cfg, Arena& arena) {
  const Geometry& g = cfg.geom;
  if (!g.layers || !g.kv_heads || !g.head_dim || !g.dtype_bytes || !g.block_tokens) throw std::invalid_argument("geometry fields must be nonzero");
  bool paged = is_paged(cfg.policy);
  if (cfg.pool_bytes < (paged ? g.page_bytes() : g.token_bytes())) throw std::invalid_argument("pool_bytes is too small");
  if (paged && cfg.pool_bytes / g.page_bytes() >= std::numeric_limits<PageId>::max()) throw std::invalid_argument("pool_bytes holds too many pages");
  if (cfg.hash_bits < 1 || cfg.hash_bits > 64) throw std::invalid_argument("hash_bits must be in 1..64");
  if (!cfg.realloc_round_tokens) throw std::invalid_argument("realloc_round_tokens must be nonzero");
  if (cfg.policy == Policy::ContigReserve && !cfg.max_seq_tokens) throw std::invalid_argument("contig_reserve needs max_seq_tokens");
  if (arena.data() && arena.bytes() < cfg.pool_bytes) throw std::invalid_argument("arena is smaller than pool_bytes");
  return paged ? make_paged_manager(cfg, arena) : make_contig_manager(cfg, arena);
}

}
