#include "common.h"

#include <array>
#include <cstdint>
#include <vector>

constexpr std::uint32_t BLOOM_BIT_COUNT = 8192;
constexpr std::array<std::uint32_t, 3> BLOOM_SEEDS{0u, 1u, 2u};

// Map a 16-byte digest to a position in the Bloom filter.
std::uint32_t bloom_position(const Digest& digest,
                             std::uint32_t seed) {
    std::uint32_t hash = 2166136261u ^ seed;

    // Mix each byte so that the entire digest contributes to the hash.
    for (std::size_t i = 0; i < MD5_DIGEST_SIZE; ++i) {
        hash ^= digest.bytes[i];
        hash *= 16777619u;
    }

    // Mix the high bits into the low bits.
    hash ^= hash >> 16;

    return hash % BLOOM_BIT_COUNT;
}

// Build the Bloom filter from all target digests.
std::array<std::uint32_t, BLOOM_BIT_COUNT / 32>
build_bloom(const std::vector<Target>& targets) {
    // Each uint32_t stores 32 bits. {} initializes all bits to zero.
    std::array<std::uint32_t, BLOOM_BIT_COUNT / 32> bits{};

    for (const Target& target : targets) {
        const Digest& digest = target.digest;

        // Compute three positions for each digest.
        for (std::uint32_t seed : BLOOM_SEEDS) {
            const std::uint32_t position =
                bloom_position(digest, seed);

            const std::uint32_t word_index = position / 32;
            const std::uint32_t bit_index = position % 32;

            // Set the corresponding bit to 1 while preserving the other bits.
            bits[word_index] |= (std::uint32_t{1} << bit_index);
        }
    }

    return bits;
}
