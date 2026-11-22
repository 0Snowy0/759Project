#include "cpu_search.h"

#include <cstring>
#include <iostream>
#include <limits>
#include <omp.h>
#include <stdexcept>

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

Target make_target(const std::string& password, TargetId id = 0) {
    Target target{id, {}};
    md5_cpu(password.data(), password.size(), target.digest);
    return target;
}

std::string password_at(CandidateIndex index, const SearchConfig& config) {
    char password[MAX_PASSWORD_LENGTH + 1];
    index_to_password(index, config, password);
    return password;
}

void run_search(bool parallel, const SearchConfig& config, const Target* targets,
                std::size_t count, SearchResult* results, SearchMode mode,
                SearchStats& stats) {
    if (parallel) search_openmp(config, targets, count, results, 4, mode, stats);
    else search_sequential(config, targets, count, results, mode, stats);
}

void test_md5() {
    const struct { const char* input; const char* hex; } vectors[] = {
        {"a", "0cc175b9c0f1b6a831c399e269772661"},
        {"ab", "187ef4436122d1cc2f40dc2b92f0eba0"},
        {"abc", "900150983cd24fb0d6963f7d28e17f72"},
        {"abcd", "e2fc714c4727ee9395f324cd2e7f331f"},
        {"abcde", "ab56b4d92b40713acc5af89985d4b786"},
        {"abcdef", "e80b5017098950fc58aad83c8c14978e"},
        {"abcdefg", "7ac66c0f148de9519b8bd264312c4d64"},
        {"message", "78e731027d8fd50ed642340b7c9a63b3"},
        {"1234567", "fcea920f7412b5da7be0cf42b8c93759"}
    };
    for (const auto& vector : vectors) {
        const Digest digest = make_target(vector.input).digest;
        check(digest_to_hex(digest) == vector.hex, "MD5 vector mismatch");
        const Digest parsed = digest_from_hex(vector.hex);
        check(std::memcmp(parsed.bytes, digest.bytes, MD5_DIGEST_SIZE) == 0,
              "Binary digest mismatch");
    }
    check(digest_to_hex(digest_from_hex("900150983CD24FB0D6963F7D28E17F72")) ==
          vectors[2].hex, "Uppercase hex rejected");
    expect_invalid([] { digest_from_hex("abc"); });
    expect_invalid([] { digest_from_hex("g00150983cd24fb0d6963f7d28e17f72"); });
    Digest digest{};
    expect_invalid([&] { md5_cpu("", 0, digest); });
    expect_invalid([&] { md5_cpu("12345678", 8, digest); });
    expect_invalid([&] { md5_cpu(nullptr, 1, digest); });
    const char buffer[] = {'x', 'a', 'b', 'c', 'x'};
    md5_cpu(buffer + 1, 3, digest);
    check(digest_to_hex(digest) == vectors[2].hex, "MD5 read beyond the input length");
    std::cout << "MD5 tests passed\n";
}

void test_password_generator() {
    const char* charsets[] = {CHARSET_DIGITS, CHARSET_LOWERCASE, CHARSET_ALPHANUMERIC};
    for (const char* charset : charsets) {
        for (int length = 1; length <= 7; ++length) {
            const auto config = make_config(charset, length, 0, 0);
            check(password_at(0, config) == std::string(length, charset[0]),
                  "First candidate mismatch");
            check(password_at(search_space_size(config) - 1, config) ==
                  std::string(length, charset[config.charset_size - 1]),
                  "Last candidate mismatch");
        }
    }
    const auto lowercase = make_config(CHARSET_LOWERCASE, 2, 20, 7);
    check(password_at(0, lowercase) == "aa", "Index should be absolute");
    check(password_at(1, lowercase) == "ab", "Wrong rightmost character");
    check(password_at(25, lowercase) == "az" && password_at(26, lowercase) == "ba",
          "Lowercase carry mismatch");
    const auto digits = make_config(CHARSET_DIGITS, 3, 0, 1000);
    check(password_at(12, digits) == "012", "Leading zero lost");
    auto mixed = make_config(CHARSET_ALPHANUMERIC, 2, 0, 3844);
    check(password_at(25, mixed) == "az" && password_at(26, mixed) == "aA" &&
          password_at(52, mixed) == "a0" && password_at(62, mixed) == "ba",
          "Alphanumeric order mismatch");
    mixed.password_length = 7;
    check(search_space_size(mixed) == 3521614606208ULL, "Search space needs 64 bits");

    auto invalid = digits;
    invalid.password_length = 0;
    expect_invalid([&] { validate_search_config(invalid); });
    invalid.password_length = 8;
    expect_invalid([&] { validate_search_config(invalid); });
    invalid = digits;
    invalid.charset_size = 0;
    expect_invalid([&] { validate_search_config(invalid); });
    invalid = digits;
    invalid.charset[0] = 'x';
    expect_invalid([&] { validate_search_config(invalid); });
    invalid = digits;
    invalid.start_index = 1000;
    invalid.candidate_count = 0;
    validate_search_config(invalid);
    invalid.candidate_count = 1;
    expect_invalid([&] { validate_search_config(invalid); });
    invalid.start_index = std::numeric_limits<CandidateIndex>::max();
    expect_invalid([&] { validate_search_config(invalid); });
    invalid.start_index = 1;
    invalid.candidate_count = std::numeric_limits<CandidateIndex>::max();
    expect_invalid([&] { validate_search_config(invalid); });
    std::cout << "Password generator tests passed\n";
}

void test_search(bool parallel) {
    auto config = make_config(CHARSET_LOWERCASE, 3, 20, 17);
    const Target target{37, digest_from_hex("900150983cd24fb0d6963f7d28e17f72")};
    SearchResult result{};
    SearchStats stats;
    run_search(parallel, config, &target, 1, &result, SearchMode::Recovery, stats);
    check(result.found && result.candidate_index == 28 && result.target_id == 37,
          "Search failed to find abc");
    check(parallel ? (stats.hashes_computed >= 1 && stats.hashes_computed <= 17) :
                     (stats.hashes_computed == 9 && stats.threads_used == 1),
          "Recovery count mismatch");
    run_search(parallel, config, &target, 1, &result, SearchMode::Benchmark, stats);
    check(result.found && result.candidate_index == 28 && stats.hashes_computed == 17,
          "Benchmark did not finish the range");
    check(stats.elapsed_seconds > 0 && hashes_per_second(stats) ==
          stats.hashes_computed / stats.elapsed_seconds, "Wrong timing or throughput");

    config.start_index = 29;
    run_search(parallel, config, &target, 1, &result, SearchMode::Recovery, stats);
    check(!result.found && result.target_id == 37 && stats.hashes_computed == 17,
          "Failed search returned a stale result or wrong count");
    config.start_index = 17576;
    config.candidate_count = 0;
    run_search(parallel, config, &target, 1, &result, SearchMode::Benchmark, stats);
    check(!result.found && stats.hashes_computed == 0, "Empty search failed");
    run_search(parallel, config, nullptr, 0, nullptr, SearchMode::Recovery, stats);
    check(stats.hashes_computed == 0 && stats.elapsed_seconds == 0,
          "Zero targets should be a no-op");

    config = make_config(CHARSET_LOWERCASE, 3, 28, 1);
    if (parallel) search_openmp(config, &target, 1, &result);
    else search_sequential(config, &target, 1, &result);
    check(result.found && result.candidate_index == 28, "common.h API failed");
    expect_invalid([&] { run_search(parallel, config, &target, 2, &result,
                                    SearchMode::Recovery, stats); });
    expect_invalid([&] { run_search(parallel, config, nullptr, 1, &result,
                                    SearchMode::Recovery, stats); });
    expect_invalid([&] { run_search(parallel, config, &target, 1, nullptr,
                                    SearchMode::Recovery, stats); });
    expect_invalid([&] { run_search(parallel, config, &target, 1, &result,
                                    static_cast<SearchMode>(2), stats); });
    config.start_index = 17576;
    expect_invalid([&] { run_search(parallel, config, &target, 1, &result,
                                    SearchMode::Recovery, stats); });

    config = make_config(CHARSET_ALPHANUMERIC, 7, 3521614606197ULL, 11);
    const Target last = make_target("9999999");
    run_search(parallel, config, &last, 1, &result, SearchMode::Benchmark, stats);
    check(result.found && result.candidate_index == 3521614606207ULL &&
          stats.hashes_computed == 11, "Search truncated a 64-bit range");
    std::cout << (parallel ? "OpenMP" : "Sequential") << " tests passed\n";
}

void test_openmp_partitions() {
    auto config = make_config(CHARSET_DIGITS, 2, 11, 37);
    SearchResult result{};
    SearchStats stats;
    const int thread_counts[] = {1, 2, 4, 8};
    const SearchMode modes[] = {SearchMode::Recovery, SearchMode::Benchmark};
    for (int threads : thread_counts) {
        // Each index must be searched, including partition boundaries.
        for (CandidateIndex index = 11; index < 48; ++index) {
            const Target target = make_target(password_at(index, config), 19);
            for (SearchMode mode : modes) {
                search_openmp(config, &target, 1, &result, threads, mode, stats);
                check(result.found && result.target_id == 19 && result.candidate_index == index,
                      "OpenMP partition missed a candidate");
                check(stats.hashes_computed >= 1 && stats.hashes_computed <= 37 &&
                      stats.threads_used >= 1 && stats.threads_used <= threads,
                      "Wrong OpenMP count or thread count");
                if (mode == SearchMode::Benchmark) {
                    check(stats.hashes_computed == 37, "OpenMP benchmark stopped early");
                }
            }
        }
        const Target outside = make_target("99");
        for (SearchMode mode : modes) {
            search_openmp(config, &outside, 1, &result, threads, mode, stats);
            check(!result.found && stats.hashes_computed == 37, "OpenMP failed-search count");
        }
    }
    config = make_config(CHARSET_DIGITS, 7, 0, 1000000);
    const Target first = make_target("0000000");
    search_openmp(config, &first, 1, &result, 1, SearchMode::Recovery, stats);
    check(result.found && stats.hashes_computed == 1, "OpenMP recovery did not stop early");
    for (int repeat = 0; repeat < 20; ++repeat) {
        search_openmp(config, &first, 1, &result, 4, SearchMode::Recovery, stats);
        check(result.found && result.candidate_index == 0 && stats.hashes_computed >= 1 &&
              stats.hashes_computed < config.candidate_count, "Parallel recovery failed");
    }
    config = make_config(CHARSET_DIGITS, 1, 0, 1);
    const Target zero = make_target("0");
    search_openmp(config, &zero, 1, &result, 8, SearchMode::Benchmark, stats);
    check(result.found && stats.hashes_computed == 1, "More threads than candidates failed");
    expect_invalid([&] { search_openmp(config, &zero, 1, &result, -1); });
    std::cout << "OpenMP partition and recovery tests passed\n";
}

}  // namespace

int main() {
    omp_set_dynamic(0);
    omp_set_num_threads(4);
    test_md5();
    test_password_generator();
    test_search(false);
    test_search(true);
    test_openmp_partitions();
    SearchStats example{3, 0.5, 1};
    check(hashes_per_second(example) == 6.0, "Throughput must use actual hashes");
    example.elapsed_seconds = 0;
    check(hashes_per_second(example) == 0, "Zero-time throughput should be safe");
}
