#include "bloom_filter.h"

BloomFilter build_bloom(const std::vector<Target>& targets) {
    BloomFilter bits{};

    for (const Target& target : targets) {
        for (std::uint32_t seed = 0; seed < BLOOM_HASH_COUNT; ++seed) {
            const std::uint32_t position =
                bloom_position(target.digest, seed);

            const std::uint32_t word_index = position / 32;
            const std::uint32_t bit_index = position % 32;

            bits[word_index] |= (std::uint32_t{1} << bit_index);
        }
    }

    return bits;
}
