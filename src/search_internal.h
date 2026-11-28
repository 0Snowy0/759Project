#ifndef ECE759_SEARCH_INTERNAL_H
#define ECE759_SEARCH_INTERNAL_H

#include "cpu_search.h"
#include <chrono>
#include <stdexcept>
#include <unordered_set>

inline bool prepare_search(const SearchConfig& config, const Target* targets,
                           std::size_t target_count, SearchResult* results,
                           SearchMode mode) {
    validate_search_config(config);
    if (mode != SearchMode::Recovery && mode != SearchMode::Benchmark) {
        throw std::invalid_argument("Invalid search mode");
    }
    if (target_count == 0) return false;
    if (!targets || !results) {
        throw std::invalid_argument("Target and result pointers must not be null");
    }
    std::unordered_set<TargetId> ids;
    for (std::size_t i = 0; i < target_count; ++i) {
        if (!ids.insert(targets[i].id).second) {
            throw std::invalid_argument("Target IDs must be unique");
        }
    }
    for (std::size_t i = 0; i < target_count; ++i) {
        results[i] = {targets[i].id, 0, 0};
    }
    return true;
}

inline double elapsed_since(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

#endif  // ECE759_SEARCH_INTERNAL_H
