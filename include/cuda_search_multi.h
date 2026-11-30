#ifndef ECE759_CUDA_SEARCH_MULTI_H
#define ECE759_CUDA_SEARCH_MULTI_H

#include "cpu_search.h"

// Dedicated CUDA multi-target entry point. This does not change the existing
// CPU single-target signatures or the other team's CUDA single-target work.
struct CudaMultiOptions {
    SearchMode mode = SearchMode::Benchmark;
    int threads_per_block = 256;
    int max_blocks = 4096;
    CandidateIndex chunk_candidates = 1ULL << 20;
};

struct CudaMultiStats {
    CandidateIndex hashes_computed = 0;
    double elapsed_seconds = 0.0;  // Host wall time incl. transfers and launches.
    double kernel_seconds = 0.0;   // CUDA event timing of kernels only.
    CandidateIndex chunks_launched = 0;
    std::size_t found_targets = 0;
    int threads_per_block = 0;
    int blocks_last_launch = 0;
};

// Each valid candidate is hashed ONCE and the digest is checked against every
// target. With SearchMode::Benchmark, the *entire* requested range is searched
// even if all targets match; hashes_computed == config.candidate_count.
// Recovery can finish early when all targets are found. It never requires the
// smallest matching index (see common.h). Results are returned in input order.
//
// target_count=0 is a no-op; in that case targets/results may both be null.
// Target IDs must be unique, with target_count <= UINT_MAX. A zero-candidate
// search initializes all results to not-found without launching a GPU kernel.
// Throws std::invalid_argument for invalid inputs and std::runtime_error for
// CUDA failures. The caller must provide an NVIDIA CUDA-capable GPU.
void search_cuda_multi_direct(const SearchConfig& config, const Target* targets,
                              std::size_t target_count, SearchResult* results,
                              const CudaMultiOptions& options,
                              CudaMultiStats& stats);

#endif  // ECE759_CUDA_SEARCH_MULTI_H
