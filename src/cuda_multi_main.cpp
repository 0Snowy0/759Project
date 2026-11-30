#include "cuda_search_multi.h"

#include <charconv>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void usage() {
    std::cout <<
        "Usage: md5_multi_cuda --target HEX [--target HEX ...] [options]\n"
        "  --impl direct|bloom          default: direct\n"
        "  --target HEX                 32-digit MD5; repeat for multiple targets\n"
        "  --length 1-7                default: 3\n"
        "  --charset digits|lowercase|alphanumeric   default: lowercase\n"
        "  --start INDEX               default: 0\n"
        "  --count COUNT               default: remaining search space\n"
        "  --mode recovery|benchmark   default: benchmark\n"
        "  --block THREADS             default: 256\n"
        "  --max-blocks BLOCKS         default: 4096\n"
        "  --chunk COUNT               default: 1048576\n"
        "Return codes: 0 = all targets found, 2 = one or more not found,\n"
        "              1 = invalid input or CUDA error.\n";
}

CandidateIndex parse_uint(
    const std::string& value,
    const std::string& name) {

    CandidateIndex output = 0;

    const auto parsed = std::from_chars(
        value.data(), value.data() + value.size(), output);

    if (parsed.ec != std::errc() ||
        parsed.ptr != value.data() + value.size()) {
        throw std::invalid_argument(
            name + " needs an unsigned decimal integer");
    }

    return output;
}

int parse_positive_int(
    const std::string& value,
    const std::string& name) {

    const CandidateIndex number = parse_uint(value, name);

    if (number == 0 ||
        number > static_cast<CandidateIndex>(
            std::numeric_limits<int>::max())) {
        throw std::invalid_argument(
            name + " must be in the range 1..INT_MAX");
    }

    return static_cast<int>(number);
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 1) {
            usage();
            return 1;
        }

        SearchConfig config{};
        config.password_length = 3;

        std::string charset_name = "lowercase";
        std::string implementation = "direct";
        std::vector<std::string> target_hexes;

        CudaMultiOptions options;
        bool count_given = false;

        for (int i = 1; i < argc; ++i) {
            const std::string name = argv[i];

            if (name == "--help") {
                usage();
                return 0;
            }

            if (i + 1 == argc) {
                throw std::invalid_argument("Missing value for " + name);
            }

            const std::string value = argv[++i];

            if (name == "--target") {
                target_hexes.push_back(value);
            } else if (name == "--impl") {
                if (value != "direct" && value != "bloom") {
                    throw std::invalid_argument(
                        "Implementation must be direct or bloom");
                }
                implementation = value;
            } else if (name == "--length") {
                const CandidateIndex length = parse_uint(value, name);

                if (length < MIN_PASSWORD_LENGTH ||
                    length > MAX_PASSWORD_LENGTH) {
                    throw std::invalid_argument(
                        "Password length must be 1-7");
                }

                config.password_length = static_cast<int>(length);
            } else if (name == "--charset") {
                charset_name = value;
            } else if (name == "--start") {
                config.start_index = parse_uint(value, name);
            } else if (name == "--count") {
                config.candidate_count = parse_uint(value, name);
                count_given = true;
            } else if (name == "--mode") {
                if (value == "benchmark") {
                    options.mode = SearchMode::Benchmark;
                } else if (value == "recovery") {
                    options.mode = SearchMode::Recovery;
                } else {
                    throw std::invalid_argument(
                        "Mode must be recovery or benchmark");
                }
            } else if (name == "--block") {
                options.threads_per_block =
                    parse_positive_int(value, name);
            } else if (name == "--max-blocks") {
                options.max_blocks =
                    parse_positive_int(value, name);
            } else if (name == "--chunk") {
                options.chunk_candidates = parse_uint(value, name);

                if (options.chunk_candidates == 0) {
                    throw std::invalid_argument(
                        "Chunk size must be positive");
                }
            } else {
                throw std::invalid_argument("Unknown option: " + name);
            }
        }

        if (target_hexes.empty()) {
            throw std::invalid_argument(
                "At least one --target is required");
        }

        const char* charset = nullptr;

        if (charset_name == "digits") {
            charset = CHARSET_DIGITS;
        } else if (charset_name == "lowercase") {
            charset = CHARSET_LOWERCASE;
        } else if (charset_name == "alphanumeric") {
            charset = CHARSET_ALPHANUMERIC;
        } else {
            throw std::invalid_argument(
                "Unknown charset: " + charset_name);
        }

        config.charset_size =
            static_cast<std::uint32_t>(std::strlen(charset));

        std::memcpy(
            config.charset, charset, config.charset_size + 1);

        const CandidateIndex space = search_space_size(config);

        if (config.start_index > space) {
            throw std::invalid_argument(
                "Start index lies outside the search space");
        }

        if (!count_given) {
            config.candidate_count = space - config.start_index;
        }

        validate_search_config(config);

        std::vector<Target> targets;
        targets.reserve(target_hexes.size());

        for (std::size_t i = 0; i < target_hexes.size(); ++i) {
            if (i > std::numeric_limits<TargetId>::max()) {
                throw std::invalid_argument("Too many target hashes");
            }

            targets.push_back({
                static_cast<TargetId>(i),
                digest_from_hex(target_hexes[i])
            });
        }

        std::vector<SearchResult> results(targets.size());
        CudaMultiStats stats;

        const auto search = implementation == "bloom"
            ? search_cuda_multi_bloom
            : search_cuda_multi_direct;

        search(
            config,
            targets.data(),
            targets.size(),
            results.data(),
            options,
            stats);

        std::cout
            << "========== CUDA MD5 Multi-target "
            << (implementation == "bloom" ? "Bloom" : "Direct")
            << " =========="
            << "\nMode           : "
            << (options.mode == SearchMode::Recovery
                    ? "Recovery" : "Benchmark")
            << "\nPassword Length: " << config.password_length
            << "\nCharset        : "
            << charset_name << " (" << config.charset_size << ')'
            << "\nStart Index    : " << config.start_index
            << "\nCandidate Count: " << config.candidate_count
            << "\nTarget Count   : " << targets.size()
            << "\nThreads/Block  : " << options.threads_per_block
            << "\nMax Blocks     : " << options.max_blocks
            << "\nChunk Candidates: "
            << options.chunk_candidates << '\n';

        for (std::size_t i = 0; i < results.size(); ++i) {
            std::cout
                << "Target " << results[i].target_id << " ("
                << digest_to_hex(targets[i].digest) << "): ";

            if (results[i].found) {
                char password[MAX_PASSWORD_LENGTH + 1];

                index_to_password(
                    results[i].candidate_index, config, password);

                std::cout
                    << "FOUND  password=" << password
                    << " index=" << results[i].candidate_index << '\n';
            } else {
                std::cout << "NOT FOUND\n";
            }
        }

        const double total_throughput =
            stats.elapsed_seconds > 0
                ? static_cast<double>(stats.hashes_computed) /
                      stats.elapsed_seconds
                : 0.0;

        const double kernel_throughput =
            stats.kernel_seconds > 0
                ? static_cast<double>(stats.hashes_computed) /
                      stats.kernel_seconds
                : 0.0;

        std::cout
            << std::setprecision(9)
            << "Hashes Computed: " << stats.hashes_computed
            << "\nFound Targets  : " << stats.found_targets
            << "\nChunks Launched: " << stats.chunks_launched
            << "\nTotal Wall Time: " << stats.elapsed_seconds << " s"
            << "\nKernel Time    : " << stats.kernel_seconds << " s"
            << "\nTotal Throughput : "
            << total_throughput << " hashes/s"
            << "\nKernel Throughput: "
            << kernel_throughput << " hashes/s\n";

        return stats.found_targets == targets.size() ? 0 : 2;
    } catch (const std::exception& error) {
        std::cerr
            << "Error: " << error.what()
            << "\nUse --help for usage.\n";
        return 1;
    }
}
