#include "search_internal.h"

#include <cstring>

double hashes_per_second(const SearchStats& stats) {
    if (stats.elapsed_seconds <= 0.0) return 0.0;
    return static_cast<double>(stats.hashes_computed) / stats.elapsed_seconds;
}

void search_sequential(const SearchConfig& config, const Target* targets,
                       std::size_t target_count, SearchResult* results) {
    SearchStats stats;
    search_sequential(config, targets, target_count, results, SearchMode::Recovery, stats);
}

void search_sequential(const SearchConfig& config, const Target* targets,
                       std::size_t target_count, SearchResult* results,
                       SearchMode mode, SearchStats& stats) {
    stats = {};
    if (!prepare_search(config, targets, target_count, results, mode)) return;

    stats.threads_used = 1;
    std::size_t found_count = 0;
    char password[MAX_PASSWORD_LENGTH + 1];
    Digest digest;
    const auto start = std::chrono::steady_clock::now();
    for (CandidateIndex offset = 0; offset < config.candidate_count; ++offset) {
        const CandidateIndex index = config.start_index + offset;
        index_to_password(index, config, password);
        md5_cpu(password, config.password_length, digest);
        ++stats.hashes_computed;
        for (std::size_t i = 0; i < target_count; ++i) {
            if (std::memcmp(digest.bytes, targets[i].digest.bytes, MD5_DIGEST_SIZE) == 0 &&
                !results[i].found) {
                results[i] = {targets[i].id, 1, index};
                ++found_count;
            }
        }
        if (mode == SearchMode::Recovery && found_count == target_count) break;
    }
    stats.elapsed_seconds = elapsed_since(start);
}
