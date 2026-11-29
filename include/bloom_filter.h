#ifndef ECE759_BLOOM_FILTER_H
#define ECE759_BLOOM_FILTER_H

#include "common.h"

#include <array>
#include <cstdint>
#include <vector>

constexpr std::uint32_t BLOOM_BIT_COUNT = 8192;
constexpr std::uint32_t BLOOM_HASH_COUNT = 3;

using BloomFilter =
    std::array<std::uint32_t, BLOOM_BIT_COUNT / 32>;

// Use exactly the same position calculation on the CPU and GPU.
#ifdef __CUDACC__
__host__ __device__
#endif
inline std::uint32_t bloom_position(const Digest& digest,
                                   std::uint32_t seed) {
    std::uint32_t hash = 2166136261u ^ seed;

    for (std::size_t i = 0; i < MD5_DIGEST_SIZE; ++i) {
        hash ^= digest.bytes[i];
        hash *= 16777619u;
    }

    hash ^= hash >> 16;
    return hash % BLOOM_BIT_COUNT;
}

// false means definitely absent; true requires exact comparison.
#ifdef __CUDACC__
__host__ __device__
#endif
inline bool bloom_might_contain(const Digest& digest,
                               const std::uint32_t* bits) {
    // Use the same seeds as the builder: 0, 1, and 2.
    for (std::uint32_t seed = 0; seed < BLOOM_HASH_COUNT; ++seed) {
        const std::uint32_t position = bloom_position(digest, seed);

        const std::uint32_t word_index = position / 32;
        const std::uint32_t bit_index = position % 32;

        const std::uint32_t mask = std::uint32_t{1} << bit_index;

        // A zero bit proves that the digest is absent.
        if ((bits[word_index] & mask) == 0) {
            return false;
        }
    }

    // All three bits are set. An exact comparison is still required.
    return true;
}

// Build the filter on the CPU.
BloomFilter build_bloom(const std::vector<Target>& targets);

#endif  // ECE759_BLOOM_FILTER_H
