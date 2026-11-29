#ifndef ECE759_CPU_SEARCH_H
#define ECE759_CPU_SEARCH_H

#include "common.h"
#include <string>

enum class SearchMode { Recovery, Benchmark };

struct SearchStats {
    CandidateIndex hashes_computed = 0;
    double elapsed_seconds = 0.0;
    int threads_used = 0;
};

// Invalid length, charset, range, or hex input throws std::invalid_argument.
CandidateIndex search_space_size(const SearchConfig& config);
void validate_search_config(const SearchConfig& config);
Digest digest_from_hex(const std::string& hex);
std::string digest_to_hex(const Digest& digest);
double hashes_per_second(const SearchStats& stats);

// The common.h entry points use Recovery mode. These overloads also return stats.
// Accept one or more targets; zero targets is a no-op.
// Recovery stops after all targets are found. Benchmark scans the full range
// and returns the smallest matching index for each target.
void search_sequential(const SearchConfig& config, const Target* targets,
                       std::size_t target_count, SearchResult* results,
                       SearchMode mode, SearchStats& stats);

void search_openmp(const SearchConfig& config, const Target* targets,
                   std::size_t target_count, SearchResult* results,
                   int num_threads, SearchMode mode, SearchStats& stats);

#endif  // ECE759_CPU_SEARCH_H
