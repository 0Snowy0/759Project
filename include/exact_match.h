#ifndef ECE759_EXACT_MATCH_H
#define ECE759_EXACT_MATCH_H

#include "common.h"

// Compare all 16 binary bytes of two MD5 digests.
#ifdef __CUDACC__
__host__ __device__
#endif
inline bool digest_equal_exact(const Digest& a, const Digest& b) {
    for (std::size_t i = 0; i < MD5_DIGEST_SIZE; ++i) {
        if (a.bytes[i] != b.bytes[i]) {
            return false;
        }
    }
    return true;
}

// Find the next matching target at or after begin.
// Return target_count if no matching target remains.
// The return value is an array position, not a target ID.
#ifdef __CUDACC__
__host__ __device__
#endif
inline std::size_t find_next_exact_target(
    const Digest& candidate,
    const Target* targets,
    std::size_t target_count,
    std::size_t begin = 0) {
    for (std::size_t j = begin; j < target_count; ++j) {
        if (digest_equal_exact(candidate, targets[j].digest)) {
            return j;
        }
    }
    return target_count;
}

#endif  // ECE759_EXACT_MATCH_H
