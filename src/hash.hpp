#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace kvpager {

inline uint64_t murmur64a(const void* key, size_t len, uint64_t seed) {
  constexpr uint64_t m = 0xc6a4a7935bd1e995;
  constexpr int r = 47;
  const auto* p = static_cast<const unsigned char*>(key);
  uint64_t h = seed ^ (len * m);
  for (; len >= 8; len -= 8, p += 8) {
    uint64_t k;
    std::memcpy(&k, p, 8);
    k *= m;
    k ^= k >> r;
    k *= m;
    h ^= k;
    h *= m;
  }
  if (len) {
    uint64_t k = 0;
    std::memcpy(&k, p, len);
    h ^= k;
    h *= m;
  }
  h ^= h >> r;
  h *= m;
  h ^= h >> r;
  return h;
}

}
