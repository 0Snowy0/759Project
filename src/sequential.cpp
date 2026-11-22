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
    if (!prepare_single_target(config, targets, target_count, results, mode)) return;

    stats.threads_used = 1;
    char password[MAX_PASSWORD_LENGTH + 1];
    Digest digest;
    const auto start = std::chrono::steady_clock::now();
    for (CandidateIndex offset = 0; offset < config.candidate_count; ++offset) {
        const CandidateIndex index = config.start_index + offset;
        index_to_password(index, config, password);
        md5_cpu(password, config.password_length, digest);
        ++stats.hashes_computed;
        if (std::memcmp(digest.bytes, targets[0].digest.bytes, MD5_DIGEST_SIZE) == 0) {
            if (!results[0].found) results[0] = {targets[0].id, 1, index};
            if (mode == SearchMode::Recovery) break;
        }
    }
    stats.elapsed_seconds = elapsed_since(start);
}
