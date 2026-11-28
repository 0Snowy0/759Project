#include "cpu_search.h"

#include <charconv>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void usage() {
    std::cout <<
        "Usage: md5_search (--target HEX | --targets-file PATH) [options]\n"
        "  --targets-file PATH             one TARGET_ID MD5_HEX pair per line\n"
        "  --impl serial|openmp            default: serial\n"
        "  --length 1-7                    default: 3\n"
        "  --charset digits|lowercase|alphanumeric  default: lowercase\n"
        "  --start INDEX                   default: 0\n"
        "  --count COUNT                   default: remaining search space\n"
        "  --threads COUNT                 default: 0 (OpenMP default)\n"
        "  --mode recovery|benchmark       default: recovery\n"
        "Exit codes: 0 = all targets found, 2 = targets missing, 1 = invalid input.\n";
}

CandidateIndex parse_number(const std::string& text, const std::string& option) {
    CandidateIndex value = 0;
    const auto parsed = std::from_chars(text.data(), text.data() + text.size(), value);
    if (parsed.ec != std::errc() || parsed.ptr != text.data() + text.size()) {
        throw std::invalid_argument(option + " requires an unsigned decimal integer");
    }
    return value;
}

std::vector<Target> read_targets(const std::string& path) {
    std::ifstream file(path);
    if (!file) throw std::invalid_argument("Cannot open targets file: " + path);
    std::vector<Target> targets;
    std::string line;
    std::size_t line_number = 0;
    while (std::getline(file, line)) {
        ++line_number;
        std::istringstream row(line);
        std::string id_text, hex, extra;
        if (!(row >> id_text) || id_text[0] == '#') continue;
        if (!(row >> hex) || (row >> extra)) {
            throw std::invalid_argument("Expected TARGET_ID MD5_HEX at line " +
                                        std::to_string(line_number));
        }
        const CandidateIndex id = parse_number(id_text, "Target ID");
        if (id > std::numeric_limits<TargetId>::max()) {
            throw std::invalid_argument("Target ID is too large");
        }
        targets.push_back({static_cast<TargetId>(id), digest_from_hex(hex)});
    }
    if (file.bad()) throw std::runtime_error("Cannot read targets file: " + path);
    if (targets.empty()) throw std::invalid_argument("Targets file is empty");
    return targets;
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
        std::string implementation = "serial";
        std::string charset_name = "lowercase";
        std::string target_hex;
        std::string targets_file;
        SearchMode mode = SearchMode::Recovery;
        int threads = 0;
        bool count_given = false;
        bool target_given = false;
        bool targets_file_given = false;

        for (int i = 1; i < argc; ++i) {
            const std::string option = argv[i];
            if (option == "--help") {
                usage();
                return 0;
            }
            if (i + 1 == argc) throw std::invalid_argument("Missing value for " + option);
            const std::string value = argv[++i];
            if (option == "--target") {
                target_hex = value;
                target_given = true;
            } else if (option == "--targets-file") {
                targets_file = value;
                targets_file_given = true;
            } else if (option == "--impl") {
                implementation = value;
            } else if (option == "--charset") {
                charset_name = value;
            } else if (option == "--length") {
                const CandidateIndex length = parse_number(value, option);
                if (length < MIN_PASSWORD_LENGTH || length > MAX_PASSWORD_LENGTH) {
                    throw std::invalid_argument("Password length must be 1-7");
                }
                config.password_length = static_cast<int>(length);
            } else if (option == "--start") {
                config.start_index = parse_number(value, option);
            } else if (option == "--count") {
                config.candidate_count = parse_number(value, option);
                count_given = true;
            } else if (option == "--threads") {
                const CandidateIndex count = parse_number(value, option);
                if (count > static_cast<CandidateIndex>(std::numeric_limits<int>::max())) {
                    throw std::invalid_argument("Thread count is too large");
                }
                threads = static_cast<int>(count);
            } else if (option == "--mode") {
                if (value == "recovery") mode = SearchMode::Recovery;
                else if (value == "benchmark") mode = SearchMode::Benchmark;
                else throw std::invalid_argument("Mode must be recovery or benchmark");
            } else {
                throw std::invalid_argument("Unknown option: " + option);
            }
        }
        if (implementation != "serial" && implementation != "openmp") {
            throw std::invalid_argument("Implementation must be serial or openmp");
        }
        if (target_given == targets_file_given) {
            throw std::invalid_argument("Choose exactly one of --target and --targets-file");
        }

        const char* charset;
        if (charset_name == "digits") charset = CHARSET_DIGITS;
        else if (charset_name == "lowercase") charset = CHARSET_LOWERCASE;
        else if (charset_name == "alphanumeric") charset = CHARSET_ALPHANUMERIC;
        else throw std::invalid_argument("Unknown charset: " + charset_name);
        config.charset_size = static_cast<std::uint32_t>(std::strlen(charset));
        std::memcpy(config.charset, charset, config.charset_size + 1);

        const CandidateIndex total = search_space_size(config);
        if (config.start_index > total) {
            throw std::invalid_argument("Start index is outside the search space");
        }
        if (!count_given) config.candidate_count = total - config.start_index;
        const std::vector<Target> targets = target_given
            ? std::vector<Target>{{0, digest_from_hex(target_hex)}} : read_targets(targets_file);
        std::vector<SearchResult> results(targets.size());
        SearchStats stats;
        if (implementation == "serial") {
            search_sequential(config, targets.data(), targets.size(), results.data(), mode, stats);
        } else {
            search_openmp(config, targets.data(), targets.size(), results.data(), threads, mode, stats);
        }

        std::cout << "========== MD5 Password Search ==========\n"
                  << "Implementation : " << (implementation == "serial" ? "Serial" : "OpenMP")
                  << "\nMode           : " << (mode == SearchMode::Recovery ? "Recovery" : "Benchmark")
                  << "\nPassword Length: " << config.password_length
                  << "\nCharset        : " << charset_name << " (" << config.charset_size << ')'
                  << "\nThreads        : " << stats.threads_used
                  << "\nStart Index    : " << config.start_index
                  << "\nCandidate Count: " << config.candidate_count;
        std::size_t found_count = 0;
        for (const auto& result : results) {
            if (result.found) ++found_count;
        }
        if (target_given) {
            std::cout << "\nTarget MD5     : " << digest_to_hex(targets[0].digest) << '\n';
        } else {
            std::cout << "\nTarget Count   : " << targets.size()
                      << "\nTargets Found  : " << found_count << '/' << targets.size() << '\n';
        }
        for (std::size_t i = 0; i < results.size(); ++i) {
            const auto& result = results[i];
            if (targets_file_given) {
                std::cout << "\nTarget ID      : " << result.target_id
                          << "\nTarget MD5     : " << digest_to_hex(targets[i].digest);
            }
            std::cout << "\nResult         : " << (result.found ? "FOUND" : "NOT FOUND");
            if (result.found) {
                char password[MAX_PASSWORD_LENGTH + 1];
                index_to_password(result.candidate_index, config, password);
                std::cout << "\nPassword       : " << password
                          << "\nFound Index    : " << result.candidate_index;
            } else {
                std::cout << "\nPassword       : N/A\nFound Index    : N/A";
            }
            std::cout << '\n';
        }
        std::cout << "\nHashes Computed: " << stats.hashes_computed
                  << std::setprecision(9)
                  << "\nElapsed Time   : " << stats.elapsed_seconds << " seconds"
                  << "\nThroughput     : " << hashes_per_second(stats) << " hashes/sec\n"
                  << "=========================================\n";
        return found_count == targets.size() ? 0 : 2;
    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << "\nUse --help for usage.\n";
        return 1;
    }
}
