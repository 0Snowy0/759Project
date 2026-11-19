#ifndef ECE759_COMMON_H
#define ECE759_COMMON_H

#include <cstddef>
#include <cstdint>

constexpr int MIN_PASSWORD_LENGTH = 1;
constexpr int MAX_PASSWORD_LENGTH = 7;
constexpr std::size_t MAX_CHARSET_SIZE = 62;
constexpr std::size_t MD5_DIGEST_SIZE = 16;

constexpr char CHARSET_DIGITS[] = "0123456789";
constexpr char CHARSET_LOWERCASE[] = "abcdefghijklmnopqrstuvwxyz";
constexpr char CHARSET_ALPHANUMERIC[] =
    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789";

using TargetId = std::uint32_t;
using CandidateIndex = std::uint64_t;

// 16 binary bytes in standard MD5 order.
struct Digest {
    unsigned char bytes[MD5_DIGEST_SIZE];
};

struct SearchConfig {
    int password_length;  // 1-7, fixed for each search.
    char charset[MAX_CHARSET_SIZE + 1];  // Copy a charset above, including '\0'.
    std::uint32_t charset_size;  // 10, 26, or 62; excludes '\0'.
    CandidateIndex start_index;
    CandidateIndex candidate_count;
};

struct Target {
    TargetId id;  // Unique within the target array.
    Digest digest;
};

struct SearchResult {
    TargetId target_id;
    std::uint32_t found;  // 0 or 1. Synchronize writes separately.
    CandidateIndex candidate_index;  // Absolute index; ignore when found == 0.
};

// Search [start_index, start_index + candidate_count). Zero candidates is allowed.
// For N = charset_size^password_length, require start_index <= N and
// candidate_count <= N - start_index.

// Convert an absolute index < N; do not add start_index.
// Fill right to left: take index % charset_size, then divide by charset_size.
// Digits, length 3, index 12 gives "012".
// Output needs password_length + 1 bytes, including the final '\0'.
void index_to_password(CandidateIndex index, const SearchConfig& config,
                       char* password);

// Hash length bytes (1-7), excluding '\0', and write all 16 digest bytes.
// Must be thread-safe when calls use separate outputs.
void md5_cpu(const char* password, std::size_t length, Digest& digest);

// Provide target_count targets and separate storage for target_count results.
// Each call sets results[i].target_id = targets[i].id and found to 0 or 1.
// Store any matching index in the search range; the smallest is not required.
// One target uses target_count = 1. With 0 targets, null pointers are allowed.
// Parallel searches must synchronize writes and finish them before returning.
void search_sequential(const SearchConfig& config, const Target* targets,
                       std::size_t target_count, SearchResult* results);

// num_threads must be >= 0; 0 uses the OpenMP default.
void search_openmp(const SearchConfig& config, const Target* targets,
                   std::size_t target_count, SearchResult* results,
                   int num_threads = 0);

#endif  // ECE759_COMMON_H
