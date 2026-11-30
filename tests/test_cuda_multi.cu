#include "cuda_search_multi.h"
#include "gpu_keyspace.h"

#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using SearchFunction = decltype(&search_cuda_multi_direct);

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

SearchConfig make_config(
    const char* charset,
    int length,
    CandidateIndex start,
    CandidateIndex count) {

    SearchConfig config{};
    config.password_length = length;

    config.charset_size =
        static_cast<std::uint32_t>(std::strlen(charset));

    std::memcpy(
        config.charset, charset, config.charset_size + 1);

    config.start_index = start;
    config.candidate_count = count;
    return config;
}

Target make_target(const std::string& password, TargetId id) {
    Target target{id, {}};
    md5_cpu(password.data(), password.size(), target.digest);
    return target;
}

Target at_index(
    const SearchConfig& config,
    CandidateIndex index,
    TargetId id) {

    char candidate[MAX_PASSWORD_LENGTH + 1];
    index_to_password(index, config, candidate);
    return make_target(candidate, id);
}

template <typename Operation>
void expect_invalid(Operation operation) {
    try {
        operation();
    } catch (const std::invalid_argument&) {
        return;
    }

    throw std::runtime_error("Expected std::invalid_argument");
}

void check_small_range(SearchFunction search) {
    const SearchConfig config =
        make_config(CHARSET_DIGITS, 2, 11, 37);

    const std::vector<Target> targets = {
        at_index(config, 11, 101),
        at_index(config, 12, 102),
        at_index(config, 17, 103),
        at_index(config, 47, 104),
        make_target("99", 105)
    };

    for (SearchMode mode :
         {SearchMode::Benchmark, SearchMode::Recovery}) {
        for (int block : {32, 64, 128, 256}) {
            for (CandidateIndex chunk : {1ULL, 7ULL, 32ULL, 100ULL}) {
                CudaMultiOptions options;
                options.mode = mode;
                options.threads_per_block = block;
                options.max_blocks = 2;
                options.chunk_candidates = chunk;

                std::vector<SearchResult> results(targets.size());
                CudaMultiStats stats;

                search(
                    config,
                    targets.data(),
                    targets.size(),
                    results.data(),
                    options,
                    stats);

                require(
                    stats.hashes_computed == 37,
                    "Unfound target must force a complete search");

                require(
                    stats.found_targets == 4,
                    "Wrong matched-target count");

                require(
                    stats.chunks_launched >= 1,
                    "Expected at least one launch");

                for (int j = 0; j < 4; ++j) {
                    require(
                        results[j].found == 1 &&
                        results[j].target_id == targets[j].id,
                        "Found flag or target ID mismatch");
                }

                const CandidateIndex indices[] = {11, 12, 17, 47};

                for (int j = 0; j < 4; ++j) {
                    require(
                        results[j].candidate_index == indices[j],
                        "Incorrect absolute index near chunk boundary");
                }

                require(
                    results[4].found == 0 &&
                    results[4].target_id == 105,
                    "Outside target must not be reported");
            }
        }
    }
}

void check_recovery(SearchFunction search) {
    const SearchConfig config =
        make_config(CHARSET_LOWERCASE, 3, 20, 200);

    const std::vector<Target> targets = {
        at_index(config, 20, 21),
        at_index(config, 28, 22),
        at_index(config, 42, 23)
    };

    std::vector<SearchResult> results(targets.size());

    CudaMultiOptions options;
    options.mode = SearchMode::Recovery;
    options.threads_per_block = 32;
    options.chunk_candidates = 5;

    CudaMultiStats stats;

    search(
        config,
        targets.data(),
        targets.size(),
        results.data(),
        options,
        stats);

    require(
        stats.found_targets == targets.size(),
        "Recovery did not find all targets");

    require(
        stats.hashes_computed >= targets.size() &&
        stats.hashes_computed < config.candidate_count,
        "Recovery hash-count or early-exit mismatch");

    require(
        results[0].candidate_index == 20 &&
        results[1].candidate_index == 28 &&
        results[2].candidate_index == 42,
        "Recovery returned wrong indices");

    // Duplicated digests are valid as long as IDs are unique.
    std::vector<Target> repeated = {targets[0], targets[0]};
    repeated[1].id = 987;

    for (SearchMode mode :
         {SearchMode::Benchmark, SearchMode::Recovery}) {
        options.mode = mode;

        search(
            config,
            repeated.data(),
            repeated.size(),
            results.data(),
            options,
            stats);

        require(
            results[0].found &&
            results[1].found &&
            stats.found_targets == 2,
            "Multiple targets with same digest were not all matched");

        if (mode == SearchMode::Benchmark) {
            require(
                stats.hashes_computed == config.candidate_count,
                "Benchmark must hash entire candidate range");
        } else {
            require(
                stats.chunks_launched == 1 &&
                stats.hashes_computed >= 1 &&
                stats.hashes_computed <= options.chunk_candidates,
                "Duplicate targets must count separately for early exit");
        }
    }
}

void check_large_indices(SearchFunction search) {
    const auto config =
        make_config(CHARSET_ALPHANUMERIC, 7, 3521614606197ULL, 11);

    const std::vector<Target> targets = {
        at_index(config, config.start_index, 71),
        at_index(config, config.start_index + 10, 72)
    };

    std::vector<SearchResult> results(targets.size());

    CudaMultiOptions options;
    options.mode = SearchMode::Benchmark;
    options.chunk_candidates = 4;

    CudaMultiStats stats;

    search(
        config,
        targets.data(),
        targets.size(),
        results.data(),
        options,
        stats);

    require(
        stats.hashes_computed == 11 &&
        stats.found_targets == 2,
        "64-bit space did not complete");

    require(
        results[0].candidate_index == config.start_index &&
        results[1].candidate_index == 3521614606207ULL,
        "64-bit candidate index was truncated");
}

void check_chunked_search(SearchFunction search) {
    const auto config =
        make_config(CHARSET_DIGITS, 5, 137, 4099);

    const std::vector<Target> targets = {
        at_index(config, 137, 9001),
        at_index(config, 4235, 7),
        at_index(config, 137, 31),
        at_index(config, 2048, 62),
        make_target("99999", 4000000000u)
    };

    const CandidateIndex expected[] = {137, 4235, 137, 2048};

    CudaMultiOptions options;
    options.threads_per_block = 32;
    options.max_blocks = 2;
    options.chunk_candidates = 257;

    for (SearchMode mode :
         {SearchMode::Benchmark, SearchMode::Recovery}) {
        options.mode = mode;

        std::vector<SearchResult> results(targets.size());
        CudaMultiStats stats;

        search(
            config,
            targets.data(),
            targets.size(),
            results.data(),
            options,
            stats);

        require(
            stats.hashes_computed == config.candidate_count,
            "Chunked search must hash the full range with an absent target");

        require(
            stats.chunks_launched == 16,
            "Incorrect chunk count");

        require(
            stats.found_targets == 4,
            "Incorrect chunked match count");

        for (std::size_t j = 0; j < targets.size(); ++j) {
            require(
                results[j].target_id == targets[j].id,
                "Sparse target ID changed");

            if (j < 4) {
                require(
                    results[j].found == 1 &&
                    results[j].candidate_index == expected[j],
                    "Incorrect chunked-search result");
            } else {
                require(
                    results[j].found == 0,
                    "Absent target was reported");
            }
        }
    }
}

void check_edges_and_validation(SearchFunction search) {
    auto config = make_config(CHARSET_DIGITS, 1, 10, 0);

    CudaMultiOptions options;
    CudaMultiStats stats;
    SearchResult result{999, 1u, 123};
    Target target = make_target("0", 55);

    search(config, &target, 1, &result, options, stats);

    require(
        result.target_id == 55 &&
        !result.found &&
        stats.chunks_launched == 0,
        "Empty interval must clear stale results without a kernel");

    search(config, nullptr, 0, nullptr, options, stats);

    require(
        stats.hashes_computed == 0 &&
        stats.chunks_launched == 0,
        "Zero targets must be a no-op");

    config.start_index = 0;
    config.candidate_count = 1;

    expect_invalid([&] {
        search(config, nullptr, 1, &result, options, stats);
    });

    expect_invalid([&] {
        search(config, &target, 1, nullptr, options, stats);
    });

    std::vector<Target> dup_ids{target, target};
    SearchResult two_results[2]{};

    expect_invalid([&] {
        search(
            config, dup_ids.data(), 2, two_results, options, stats);
    });

    CudaMultiOptions invalid = options;
    invalid.chunk_candidates = 0;

    expect_invalid([&] {
        search(config, &target, 1, &result, invalid, stats);
    });

    invalid = options;
    invalid.threads_per_block = 0;

    expect_invalid([&] {
        search(config, &target, 1, &result, invalid, stats);
    });

    config.candidate_count = 11;

    expect_invalid([&] {
        search(config, &target, 1, &result, options, stats);
    });
}

}  // namespace

int main() {
    for (bool bloom : {false, true}) {
        const SearchFunction search = bloom
            ? search_cuda_multi_bloom
            : search_cuda_multi_direct;

        check_small_range(search);
        check_recovery(search);
        check_large_indices(search);
        check_chunked_search(search);
        check_edges_and_validation(search);

        std::cout
            << "CUDA multi-target "
            << (bloom ? "bloom" : "direct")
            << ": all tests passed\n";
    }
}
