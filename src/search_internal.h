#ifndef ECE759_SEARCH_INTERNAL_H
#define ECE759_SEARCH_INTERNAL_H

#include "cpu_search.h"
#include <chrono>
#include <stdexcept>

inline bool prepare_single_target(const SearchConfig& config, const Target* targets,
                                  std::size_t target_count, SearchResult* results,
                                  SearchMode mode) {
    validate_search_config(config);
    if (mode != SearchMode::Recovery && mode != SearchMode::Benchmark) {
        throw std::invalid_argument("Invalid search mode");
    }
    if (target_count == 0) return false;
    if (target_count != 1) {
        throw std::invalid_argument("CPU search currently supports one target");
    }
    if (!targets || !results) {
        throw std::invalid_argument("Target and result pointers must not be null");
    }
    results[0] = {targets[0].id, 0, 0};
    return true;
}

inline double elapsed_since(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

#endif  // ECE759_SEARCH_INTERNAL_H
