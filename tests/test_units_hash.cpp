#include <gtest/gtest.h>

#include "hash.hpp"

namespace {

TEST(Hash, MatchesPublishedVerificationValue) {
  uint8_t key[256] = {};
  uint8_t hashes[256 * 8] = {};
  for (int i = 0; i < 256; ++i) {
    key[i] = static_cast<uint8_t>(i);
    uint64_t h = kvpager::murmur64a(key, i, 256 - i);
    std::memcpy(&hashes[i * 8], &h, 8);
  }
  uint64_t final = kvpager::murmur64a(hashes, sizeof hashes, 0);
  EXPECT_EQ(static_cast<uint32_t>(final), 0x1F0D3804u);
}

}
