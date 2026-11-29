#ifndef ECE759_GPU_KEYSPACE_H
#define ECE759_GPU_KEYSPACE_H

#include "common.h"

// These helpers intentionally compile with ordinary C++ as well as NVCC.
// Having one conversion routine for host tests and device execution prevents
// disagreement over character order, leading zeros, and absolute indices.
#if defined(__CUDACC__)
#define ECE759_HOST_DEVICE __host__ __device__
#else
#define ECE759_HOST_DEVICE
#endif

// Convert an absolute index to a fixed-length candidate. The caller guarantees
// 0 <= absolute_index < charset_size^password_length and a valid SearchConfig.
// This uses exactly the same base-N, right-to-left order as index_to_password.
ECE759_HOST_DEVICE inline void gpu_index_to_password(CandidateIndex absolute_index,
                                                      const SearchConfig& config,
                                                      char* password) {
    for (int position = config.password_length - 1; position >= 0; --position) {
        password[position] = config.charset[absolute_index % config.charset_size];
        absolute_index /= config.charset_size;
    }
    password[config.password_length] = '\0';
}

// For a grid with 'total_threads' CUDA threads, thread t owns offsets
// t, t + total_threads, t + 2 * total_threads, ... below 'candidate_count'.
// Each offset is owned by exactly one thread. start_index is applied exactly
// once *after* this relative offset is calculated.
ECE759_HOST_DEVICE inline CandidateIndex gpu_grid_stride_offset(
    CandidateIndex thread_id, CandidateIndex iteration, CandidateIndex total_threads) {
    return thread_id + iteration * total_threads;
}

#undef ECE759_HOST_DEVICE
#endif  // ECE759_GPU_KEYSPACE_H
