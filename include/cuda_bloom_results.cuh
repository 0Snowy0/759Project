#ifndef ECE759_CUDA_BLOOM_RESULTS_CUH
#define ECE759_CUDA_BLOOM_RESULTS_CUH

#include <cuda_runtime.h>
#include "bloom_filter.h"
#include "exact_match.h"

// Before launch: results[j] = {targets[j].id, 0u, 0}.
// Only the thread that claims this target writes its candidate index.
// During the kernel, found is a claim flag, not a ready-to-read flag.
// Read the complete results only after the producing kernel has finished.
// Any matching absolute index is allowed; the minimum is not guaranteed.
__device__ inline void record_target_match(
    SearchResult& result,
    CandidateIndex candidate_index,
    unsigned int* found_count = nullptr) {

    if (atomicCAS(&result.found, 0u, 1u) == 0u) {
        result.candidate_index = candidate_index;

        // Count each target slot exactly once, including duplicate digests.
        if (found_count != nullptr) atomicAdd(found_count, 1u);
    }
}

// Record every matching target, including duplicate digests with different IDs.
// This function can also be used by a direct kernel without Bloom filtering.
__device__ inline void record_exact_matches(
    const Digest& digest,
    CandidateIndex candidate_index,
    const Target* targets,
    std::size_t target_count,
    SearchResult* results,
    unsigned int* found_count = nullptr) {

    for (std::size_t j =
             find_next_exact_target(digest, targets, target_count);
         j < target_count;
         j = find_next_exact_target(
             digest, targets, target_count, j + 1)) {

        record_target_match(results[j], candidate_index, found_count);
    }
}

// candidate_index must already be the absolute index, including start_index.
// results[j] corresponds to targets[j]; target IDs are not array offsets.
__device__ inline void bloom_lookup_and_record(
    const Digest& digest,
    CandidateIndex candidate_index,
    const std::uint32_t* bits,
    const Target* targets,
    std::size_t target_count,
    SearchResult* results,
    unsigned int* found_count = nullptr) {

    if (target_count == 0 ||
        !bloom_might_contain(digest, bits)) {
        return;
    }

    record_exact_matches(
        digest, candidate_index, targets, target_count, results, found_count);
}

#endif  // ECE759_CUDA_BLOOM_RESULTS_CUH
