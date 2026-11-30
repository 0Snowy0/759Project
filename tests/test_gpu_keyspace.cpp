#include "cpu_search.h"
#include "gpu_keyspace.h"

#include <algorithm>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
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

void check_conversion() {
    const char* charsets[] = {CHARSET_DIGITS, CHARSET_LOWERCASE, CHARSET_ALPHANUMERIC};
    for (const char* charset : charsets) {
        for (int length = 1; length <= 7; ++length) {
            const SearchConfig config = make_config(charset, length, 0, 0);
            const CandidateIndex n = search_space_size(config);
            const CandidateIndex test_indices[] = {0, 1, 2, 9, 10, 25, 26,
                                                   61, 62, n / 2, n - 2, n - 1};
            for (CandidateIndex index : test_indices) {
                if (index >= n) continue;
                char gpu_candidate[MAX_PASSWORD_LENGTH + 1];
                char cpu_candidate[MAX_PASSWORD_LENGTH + 1];
                gpu_index_to_password(index, config, gpu_candidate);
                index_to_password(index, config, cpu_candidate);
                require(std::strcmp(gpu_candidate, cpu_candidate) == 0,
                        "GPU generator and CPU generator disagree");
            }
        }
    }
    const auto digits = make_config(CHARSET_DIGITS, 3, 0, 1000);
    char password[MAX_PASSWORD_LENGTH + 1];
    gpu_index_to_password(12, digits, password);
    require(std::string(password) == "012", "Leading zeros must be preserved");
    const auto mixed = make_config(CHARSET_ALPHANUMERIC, 7, 0, 0);
    gpu_index_to_password(search_space_size(mixed) - 1, mixed, password);
    require(std::string(password) == "9999999", "62^7 final candidate mismatch");
}

void check_partition(CandidateIndex count, CandidateIndex lanes, CandidateIndex start) {
    std::vector<unsigned int> seen(static_cast<std::size_t>(count), 0);
    for (CandidateIndex lane = 0; lane < lanes; ++lane) {
        for (CandidateIndex iteration = 0;; ++iteration) {
            const CandidateIndex offset = gpu_grid_stride_offset(lane, iteration, lanes);
            if (offset >= count) break;
            // Absolute index is start + offset; start must not change partitioning.
            require(start + offset >= start, "Absolute offset overflow");
            ++seen[static_cast<std::size_t>(offset)];
        }
    }
    for (unsigned int hits : seen) {
        require(hits == 1, "Candidate was skipped or visited by multiple threads");
    }
}

}  // namespace

int main() {
    check_conversion();
    for (CandidateIndex count : {0ULL, 1ULL, 2ULL, 7ULL, 37ULL, 1000ULL}) {
        for (CandidateIndex lanes : {1ULL, 2ULL, 3ULL, 4ULL, 31ULL, 32ULL, 64ULL, 256ULL}) {
            check_partition(count, lanes, 0);
            check_partition(count, lanes, 12345);
        }
    }
    std::cout << "GPU keyspace conversion and grid-stride partitions passed (CPU-side)\n";
}
