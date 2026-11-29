#include "cpu_search.h"

#include <algorithm>
#include <cstring>
#include <iostream>
#include <limits>
#include <omp.h>
#include <stdexcept>
#include <vector>

namespace {

void check(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

template <typename Function>
void expect_invalid(Function operation) {
    try {
        operation();
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("Expected std::invalid_argument");
}

SearchConfig make_config(const char* charset, int length,
                         CandidateIndex start, CandidateIndex count) {
    SearchConfig config{};
    config.password_length = length;
    config.charset_size = static_cast<std::uint32_t>(std::strlen(charset));
    std::memcpy(config.charset, charset, config.charset_size + 1);
    config.start_index = start;
    config.candidate_count = count;
    return config;
}

Target target_at(const SearchConfig& config, CandidateIndex index, TargetId id) {
    char password[MAX_PASSWORD_LENGTH + 1];
    index_to_password(index, config, password);
    Target target{id, {}};
    md5_cpu(password, config.password_length, target.digest);
    return target;
}

void run_search(int threads, const SearchConfig& config, const Target* targets,
                std::size_t count, SearchResult* results, SearchMode mode,
                SearchStats& stats) {
    if (threads == 0) search_sequential(config, targets, count, results, mode, stats);
    else search_openmp(config, targets, count, results, threads, mode, stats);
}

void check_matches(const SearchConfig& config, const std::vector<Target>& targets,
                   const std::vector<CandidateIndex>& indices,
                   const std::vector<SearchResult>& results) {
    for (std::size_t i = 0; i < targets.size(); ++i) {
        check(results[i].target_id == targets[i].id, "Target IDs or result order changed");
        check(results[i].found == 1 && results[i].candidate_index == indices[i],
              "Multi-target search returned the wrong index");
        const Target recovered = target_at(config, results[i].candidate_index, 0);
        check(std::memcmp(recovered.digest.bytes, targets[i].digest.bytes,
                          MD5_DIGEST_SIZE) == 0, "Recovered password failed MD5 verification");
    }
}

void test_target_counts() {
    const auto config = make_config(CHARSET_DIGITS, 4, 137, 523);
    const int counts[] = {1, 16, 64, 256};
    const int thread_counts[] = {0, 1, 2, 4, 8};
    const SearchMode modes[] = {SearchMode::Recovery, SearchMode::Benchmark};
    for (int count : counts) {
        std::vector<Target> targets;
        std::vector<CandidateIndex> indices;
        for (int i = 0; i < count; ++i) {
            const CandidateIndex index = config.start_index + (37 * i + 11) % 523;
            indices.push_back(index);
            targets.push_back(target_at(config, index, 1000 + 3 * i));
        }
        const CandidateIndex serial_recovery_count =
            *std::max_element(indices.begin(), indices.end()) - config.start_index + 1;
        for (int threads : thread_counts) {
            for (SearchMode mode : modes) {
                std::vector<SearchResult> results(targets.size());
                SearchStats stats;
                run_search(threads, config, targets.data(), targets.size(), results.data(),
                           mode, stats);
                check_matches(config, targets, indices, results);
                check(stats.elapsed_seconds > 0, "Search timing was not recorded");
                if (mode == SearchMode::Benchmark) {
                    check(stats.hashes_computed == config.candidate_count,
                          "Benchmark must hash every candidate exactly once");
                } else if (threads <= 1) {
                    check(stats.hashes_computed == serial_recovery_count,
                          "Recovery must wait until every target is found");
                } else {
                    check(stats.hashes_computed >= targets.size() &&
                          stats.hashes_computed <= config.candidate_count,
                          "Parallel recovery hash count is outside the actual range");
                }
            }
        }
    }
    std::cout << "Multi-target counts 1/16/64/256 passed\n";
}

void test_missing_and_reset() {
    auto config = make_config(CHARSET_DIGITS, 3, 11, 37);
    const CandidateIndex indices[] = {11, 47, 48, 0};
    std::vector<Target> targets;
    for (std::size_t i = 0; i < 4; ++i) {
        targets.push_back(target_at(config, indices[i], 90 + 7 * i));
    }
    const int thread_counts[] = {0, 1, 4, 8};
    const SearchMode modes[] = {SearchMode::Recovery, SearchMode::Benchmark};
    for (int threads : thread_counts) {
        for (SearchMode mode : modes) {
            std::vector<SearchResult> results(4, SearchResult{999, 1, 999});
            SearchStats stats;
            run_search(threads, config, targets.data(), targets.size(), results.data(),
                       mode, stats);
            check(stats.hashes_computed == 37, "A missing target must prevent early exit");
            for (std::size_t i = 0; i < 4; ++i) {
                check(results[i].target_id == targets[i].id, "Result ID was not reset");
                check(results[i].found == (i < 2 ? 1u : 0u), "Wrong FOUND/NOT FOUND result");
                if (i < 2) check(results[i].candidate_index == indices[i], "Wrong boundary index");
            }
            auto empty_match_range = config;
            empty_match_range.start_index = 50;
            empty_match_range.candidate_count = 9;
            run_search(threads, empty_match_range, targets.data(), targets.size(), results.data(),
                       mode, stats);
            check(stats.hashes_computed == 9, "Failed search did not finish its range");
            for (const auto& result : results) check(!result.found, "Stale match survived another call");
        }
    }
}

void test_duplicate_digests_and_wrappers() {
    const auto config = make_config(CHARSET_DIGITS, 3, 11, 37);
    const std::vector<Target> targets = {
        target_at(config, 12, std::numeric_limits<TargetId>::max()),
        target_at(config, 47, 800), target_at(config, 12, 0), target_at(config, 12, 17)
    };
    const std::vector<CandidateIndex> indices = {12, 47, 12, 12};
    const int thread_counts[] = {0, 1, 4, 8};
    const SearchMode modes[] = {SearchMode::Recovery, SearchMode::Benchmark};
    for (int threads : thread_counts) {
        std::vector<SearchResult> results(targets.size());
        SearchStats stats;
        for (SearchMode mode : modes) {
            run_search(threads, config, targets.data(), targets.size(), results.data(), mode, stats);
            check_matches(config, targets, indices, results);
        }
        if (threads == 0) search_sequential(config, targets.data(), targets.size(), results.data());
        else search_openmp(config, targets.data(), targets.size(), results.data(), threads);
        check_matches(config, targets, indices, results);
    }

    const auto large_range = make_config(CHARSET_DIGITS, 7, 0, 1000000);
    std::vector<Target> repeated;
    for (int i = 0; i < 64; ++i) repeated.push_back(target_at(large_range, 0, 1000 + i));
    std::vector<SearchResult> results(repeated.size());
    SearchStats stats;
    for (int repeat = 0; repeat < 20; ++repeat) {
        search_openmp(large_range, repeated.data(), repeated.size(), results.data(), 4,
                      SearchMode::Recovery, stats);
        for (std::size_t i = 0; i < results.size(); ++i) {
            check(results[i].target_id == repeated[i].id && results[i].found &&
                  results[i].candidate_index == 0, "Duplicate digest recovery lost a target");
        }
        check(stats.hashes_computed >= 1 && stats.hashes_computed < large_range.candidate_count,
              "Recovery failed to exit after all duplicate targets were found");
    }
}

void test_empty_small_and_large_ranges() {
    const auto high_range = make_config(CHARSET_ALPHANUMERIC, 7, 3521614606189ULL, 19);
    const std::vector<CandidateIndex> indices = {
        high_range.start_index, high_range.start_index + 7, 3521614606207ULL
    };
    std::vector<Target> targets;
    for (std::size_t i = 0; i < indices.size(); ++i) {
        targets.push_back(target_at(high_range, indices[i], 5 + i));
    }
    const int thread_counts[] = {0, 1, 4, 8};
    const SearchMode modes[] = {SearchMode::Recovery, SearchMode::Benchmark};
    for (int threads : thread_counts) {
        std::vector<SearchResult> results(targets.size());
        SearchStats stats;
        for (SearchMode mode : modes) {
            run_search(threads, high_range, targets.data(), targets.size(), results.data(), mode, stats);
            check_matches(high_range, targets, indices, results);
            if (mode == SearchMode::Benchmark) check(stats.hashes_computed == 19, "64-bit count mismatch");
            auto empty = high_range;
            empty.start_index = search_space_size(empty);
            empty.candidate_count = 0;
            run_search(threads, empty, targets.data(), targets.size(), results.data(), mode, stats);
            check(stats.hashes_computed == 0, "Empty range computed a hash");
            for (std::size_t i = 0; i < results.size(); ++i) {
                check(results[i].target_id == targets[i].id && !results[i].found,
                      "Empty range did not reset results");
            }
            run_search(threads, empty, nullptr, 0, nullptr, mode, stats);
            check(stats.hashes_computed == 0 && stats.elapsed_seconds == 0,
                  "Zero targets must be a no-op");
        }
    }

    const auto one_candidate = make_config(CHARSET_DIGITS, 1, 7, 1);
    const Target same_password[] = {target_at(one_candidate, 7, 9), target_at(one_candidate, 7, 3)};
    SearchResult results[2]{};
    SearchStats stats;
    search_openmp(one_candidate, same_password, 2, results, 8, SearchMode::Benchmark, stats);
    check(results[0].found && results[1].found && stats.hashes_computed == 1,
          "More threads or targets than candidates failed");
}

void test_invalid_targets() {
    const auto config = make_config(CHARSET_DIGITS, 2, 0, 10);
    Target targets[] = {target_at(config, 1, 5), target_at(config, 2, 5)};
    SearchResult results[2]{};
    SearchStats stats;
    for (int threads : {0, 4}) {
        expect_invalid([&] {
            run_search(threads, config, targets, 2, results, SearchMode::Recovery, stats);
        });
        targets[1].id = 6;
        expect_invalid([&] {
            run_search(threads, config, nullptr, 2, results, SearchMode::Recovery, stats);
        });
        expect_invalid([&] {
            run_search(threads, config, targets, 2, nullptr, SearchMode::Recovery, stats);
        });
        targets[1].id = 5;
    }
}

}  // namespace

int main() {
    omp_set_dynamic(0);
    omp_set_num_threads(4);
    test_target_counts();
    test_missing_and_reset();
    test_duplicate_digests_and_wrappers();
    test_empty_small_and_large_ranges();
    test_invalid_targets();
    std::cout << "Multi-target CPU tests passed\n";
}
