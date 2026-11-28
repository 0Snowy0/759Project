#include "search_internal.h"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <omp.h>

void search_openmp(const SearchConfig& config, const Target* targets,
                   std::size_t target_count, SearchResult* results, int num_threads) {
    SearchStats stats;
    search_openmp(config, targets, target_count, results, num_threads,
                  SearchMode::Recovery, stats);
}

void search_openmp(const SearchConfig& config, const Target* targets,
                   std::size_t target_count, SearchResult* results,
                   int num_threads, SearchMode mode, SearchStats& stats) {
    stats = {};
    if (num_threads < 0) throw std::invalid_argument("Thread count must be >= 0");
    if (!prepare_search(config, targets, target_count, results, mode)) return;

    const int requested_threads = num_threads == 0 ? omp_get_max_threads() : num_threads;
    std::atomic<std::size_t> found_count(0);
    CandidateIndex hashes = 0;
    const bool recovery = mode == SearchMode::Recovery;
    const auto start = std::chrono::steady_clock::now();

    #pragma omp parallel num_threads(requested_threads) reduction(+:hashes)
    {
        const int team_size = omp_get_num_threads();
        #pragma omp single
        stats.threads_used = team_size;

        // One contiguous range per thread. Inner loops can break on recovery.
        #pragma omp for schedule(static)
        for (int part = 0; part < team_size; ++part) {
            const CandidateIndex size = config.candidate_count / team_size;
            const CandidateIndex remainder = config.candidate_count % team_size;
            const CandidateIndex begin = size * part +
                std::min(static_cast<CandidateIndex>(part), remainder);
            const CandidateIndex end = begin + size +
                (static_cast<CandidateIndex>(part) < remainder ? 1 : 0);
            char password[MAX_PASSWORD_LENGTH + 1];
            Digest digest;
            for (CandidateIndex offset = begin; offset < end; ++offset) {
                if (recovery && found_count.load(std::memory_order_relaxed) == target_count) break;
                const CandidateIndex index = config.start_index + offset;
                index_to_password(index, config, password);
                md5_cpu(password, config.password_length, digest);
                ++hashes;
                for (std::size_t i = 0; i < target_count; ++i) {
                    if (std::memcmp(digest.bytes, targets[i].digest.bytes,
                                    MD5_DIGEST_SIZE) == 0) {
                        // Matches are rare; only result writes need a lock.
                        #pragma omp critical(cpu_search_results)
                        {
                            if (!results[i].found) {
                                results[i] = {targets[i].id, 1, index};
                                found_count.fetch_add(1, std::memory_order_relaxed);
                            } else if (index < results[i].candidate_index) {
                                results[i].candidate_index = index;
                            }
                        }
                    }
                }
            }
        }
    }
    // The parallel region has joined, so the result and counts are ready.
    stats.elapsed_seconds = elapsed_since(start);
    stats.hashes_computed = hashes;
}
