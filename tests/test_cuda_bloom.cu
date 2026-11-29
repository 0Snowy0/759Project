#include <cuda_runtime.h>
#include "bloom_filter.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

void check_cuda(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "%s failed: %s\n",
                     operation, cudaGetErrorString(status));
        std::exit(1);
    }
}

// Each thread queries one precomputed MD5 digest.
__global__ void bloom_query_kernel(
    const Digest* digests, std::size_t count,
    const std::uint32_t* bits, std::uint32_t* possible) {
    const std::size_t i =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;

    if (i >= count) return;

    possible[i] = bloom_might_contain(digests[i], bits) ? 1u : 0u;
}

std::vector<std::uint32_t> query_gpu(
    const BloomFilter& bits, const std::vector<Digest>& queries) {
    std::vector<std::uint32_t> actual(queries.size());
    if (queries.empty()) return actual;

    std::uint32_t* device_bits = nullptr;
    Digest* device_queries = nullptr;
    std::uint32_t* device_actual = nullptr;

    const std::size_t bloom_bytes = bits.size() * sizeof(std::uint32_t);
    const std::size_t query_bytes = queries.size() * sizeof(Digest);
    const std::size_t result_bytes = actual.size() * sizeof(std::uint32_t);

    check_cuda(cudaMalloc(&device_bits, bloom_bytes), "allocate Bloom table");
    check_cuda(cudaMalloc(&device_queries, query_bytes), "allocate queries");
    check_cuda(cudaMalloc(&device_actual, result_bytes), "allocate results");

    check_cuda(cudaMemcpy(device_bits, bits.data(), bloom_bytes,
                          cudaMemcpyHostToDevice), "copy Bloom table");
    check_cuda(cudaMemcpy(device_queries, queries.data(), query_bytes,
                          cudaMemcpyHostToDevice), "copy queries");

    // An unwritten result remains invalid instead of looking like false.
    check_cuda(cudaMemset(device_actual, 0xff, result_bytes),
               "initialize results");

    constexpr unsigned int threads = 128;
    const unsigned int blocks =
        static_cast<unsigned int>((queries.size() + threads - 1) / threads);

    bloom_query_kernel<<<blocks, threads>>>(
        device_queries, queries.size(), device_bits, device_actual);

    check_cuda(cudaGetLastError(), "launch Bloom kernel");
    check_cuda(cudaDeviceSynchronize(), "execute Bloom kernel");

    check_cuda(cudaMemcpy(actual.data(), device_actual, result_bytes,
                          cudaMemcpyDeviceToHost), "copy results");

    check_cuda(cudaFree(device_actual), "free results");
    check_cuda(cudaFree(device_queries), "free queries");
    check_cuda(cudaFree(device_bits), "free Bloom table");

    return actual;
}

// Exact membership is used only by the CPU test to check correctness.
bool is_target(const Digest& digest, const std::vector<Target>& targets) {
    for (const Target& target : targets) {
        if (std::memcmp(digest.bytes, target.digest.bytes,
                        MD5_DIGEST_SIZE) == 0) {
            return true;
        }
    }
    return false;
}

// expected_constant: -1 for normal checks, 0 for empty, 1 for all-one bits.
bool check_case(const char* name, const BloomFilter& bits,
                const std::vector<Target>& targets,
                const std::vector<Digest>& queries,
                int expected_constant = -1) {
    const auto actual = query_gpu(bits, queries);

    std::size_t mismatches = 0;
    std::size_t false_negatives = 0;
    std::size_t false_positives = 0;
    std::size_t rule_errors = 0;
    std::size_t target_queries = 0;

    for (std::size_t i = 0; i < queries.size(); ++i) {
        const std::uint32_t expected =
            bloom_might_contain(queries[i], bits.data()) ? 1u : 0u;

        const bool member = is_target(queries[i], targets);

        if (actual[i] != expected) ++mismatches;
        if (actual[i] > 1u) ++rule_errors;

        if (expected_constant >= 0 &&
            actual[i] != static_cast<std::uint32_t>(expected_constant)) {
            ++rule_errors;
        }

        if (member) {
            ++target_queries;
            if (actual[i] != 1u) ++false_negatives;
        } else if (actual[i] == 1u) {
            ++false_positives;
        }
    }

    // False positives are allowed; false negatives are not.
    const bool passed =
        mismatches == 0 && false_negatives == 0 && rule_errors == 0;

    std::printf(
        "[%s] %s: queries=%zu, target_queries=%zu, "
        "cpu_gpu_mismatches=%zu, false_negatives=%zu, "
        "false_positives=%zu, rule_errors=%zu\n",
        passed ? "PASS" : "FAIL", name, queries.size(), target_queries,
        mismatches, false_negatives, false_positives, rule_errors);

    return passed;
}

int main() {
    // 4099 queries cover multiple blocks and a partially filled final block.
    std::vector<Digest> queries;

    for (int i = 0; i < 4099; ++i) {
        const std::string text = "q" + std::to_string(i);
        Digest digest{};
        md5_cpu(text.data(), text.size(), digest);
        queries.push_back(digest);
    }

    // Select 256 known members spread throughout the query array.
    std::vector<Target> targets;

    for (std::size_t i = 0; i < 256; ++i) {
        targets.push_back({
            static_cast<TargetId>(1000 + i), queries[16 * i]
        });
    }

    const BloomFilter normal = build_bloom(targets);

    // A repeated digest with a different target ID must not change the table.
    targets.push_back({9999, queries[0]});

    if (build_bloom(targets) != normal) {
        std::fprintf(stderr,
                     "[FAIL] duplicate digest changed the Bloom table\n");
        return 1;
    }

    std::printf(
        "[PASS] duplicate digest leaves the Bloom table unchanged\n");

    bool passed = check_case("normal", normal, targets, queries);

    passed = check_case(
        "empty", build_bloom({}), {}, queries, 0) && passed;

    BloomFilter saturated{};
    saturated.fill(~std::uint32_t{0});

    passed = check_case(
        "all-one", saturated, targets, queries, 1) && passed;

    std::printf("%s\n", passed
        ? "All CUDA Bloom tests passed."
        : "CUDA Bloom tests FAILED.");

    return passed ? 0 : 1;
}
