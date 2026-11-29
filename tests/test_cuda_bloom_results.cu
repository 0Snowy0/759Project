#include "cuda_bloom_results.cuh"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static void check_cuda(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        std::fprintf(
            stderr, "%s failed: %s\n",
            operation, cudaGetErrorString(status));
        std::exit(1);
    }
}

template <typename T>
static T* copy_to_gpu(const T* host, std::size_t count) {
    if (count == 0) return nullptr;

    T* device = nullptr;

    check_cuda(
        cudaMalloc(&device, count * sizeof(T)),
        "allocate buffer");

    check_cuda(
        cudaMemcpy(
            device, host, count * sizeof(T),
            cudaMemcpyHostToDevice),
        "copy buffer to GPU");

    return device;
}

static void free_gpu(void* pointer) {
    if (pointer != nullptr) {
        check_cuda(cudaFree(pointer), "free buffer");
    }
}

// Each thread receives a precomputed digest and its absolute candidate index.
// Candidate generation and GPU MD5 belong to the full search kernel.
__global__ void bloom_results_kernel(
    const Digest* queries,
    const CandidateIndex* indices,
    std::size_t query_count,
    const std::uint32_t* bits,
    const Target* targets,
    std::size_t target_count,
    SearchResult* results) {

    const std::size_t i =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x +
        threadIdx.x;

    if (i >= query_count) return;

    bloom_lookup_and_record(
        queries[i], indices[i], bits,
        targets, target_count, results);
}

static bool check_case(
    const char* name,
    const BloomFilter& bits,
    const std::vector<Target>& targets,
    const std::vector<Digest>& queries,
    const std::vector<CandidateIndex>& indices) {

    if (queries.size() != indices.size()) {
        std::fprintf(stderr, "Invalid test input sizes\n");
        std::exit(1);
    }

    // Preserve the target IDs while initializing all results as not found.
    std::vector<SearchResult> actual(targets.size());

    for (std::size_t j = 0; j < targets.size(); ++j) {
        actual[j] = {targets[j].id, 0u, 0};
    }

    auto* device_bits =
        copy_to_gpu(bits.data(), bits.size());

    auto* device_queries =
        copy_to_gpu(queries.data(), queries.size());

    auto* device_indices =
        copy_to_gpu(indices.data(), indices.size());

    auto* device_targets =
        copy_to_gpu(targets.data(), targets.size());

    auto* device_results =
        copy_to_gpu(actual.data(), actual.size());

    if (!queries.empty()) {
        constexpr unsigned int threads = 128;

        const unsigned int blocks =
            static_cast<unsigned int>(
                (queries.size() + threads - 1) / threads);

        // Exercise repeated launches using the same result buffer.
        for (int repeat = 0; repeat < 3; ++repeat) {
            bloom_results_kernel<<<blocks, threads>>>(
                device_queries,
                device_indices,
                queries.size(),
                device_bits,
                device_targets,
                targets.size(),
                device_results);

            check_cuda(
                cudaGetLastError(),
                "launch result kernel");
        }

        // All result writes must finish before the CPU reads them.
        check_cuda(
            cudaDeviceSynchronize(),
            "execute result kernels");
    }

    if (!actual.empty()) {
        check_cuda(
            cudaMemcpy(
                actual.data(),
                device_results,
                actual.size() * sizeof(SearchResult),
                cudaMemcpyDeviceToHost),
            "copy results to CPU");
    }

    free_gpu(device_results);
    free_gpu(device_targets);
    free_gpu(device_indices);
    free_gpu(device_queries);
    free_gpu(device_bits);

    std::size_t errors = 0;
    std::size_t found_targets = 0;

    for (std::size_t j = 0; j < targets.size(); ++j) {
        bool expected_found = false;
        bool valid_index = false;

        // Use an independent CPU oracle that compares all 16 bytes.
        // Any matching supplied index is valid because GPU order is unspecified.
        for (std::size_t i = 0; i < queries.size(); ++i) {
            if (std::memcmp(
                    queries[i].bytes,
                    targets[j].digest.bytes,
                    MD5_DIGEST_SIZE) == 0) {

                expected_found = true;

                if (actual[j].candidate_index == indices[i]) {
                    valid_index = true;
                }
            }
        }

        if (actual[j].target_id != targets[j].id ||
            actual[j].found != (expected_found ? 1u : 0u) ||
            (expected_found && !valid_index)) {

            ++errors;

            std::fprintf(
                stderr,
                "[FAIL] %s: result slot %zu is invalid\n",
                name, j);
        }

        if (actual[j].found == 1u) {
            ++found_targets;
        }
    }

    std::printf(
        "[%s] results-%s: targets=%zu, found=%zu, errors=%zu\n",
        errors == 0 ? "PASS" : "FAIL",
        name,
        targets.size(),
        found_targets,
        errors);

    return errors == 0;
}

static Digest make_digest(const std::string& text) {
    Digest result{};
    md5_cpu(text.data(), text.size(), result);
    return result;
}

int main() {
    std::vector<Digest> queries;
    std::vector<CandidateIndex> indices;

    // Repeated digests make threads in different blocks claim the same slot.
    // Non-contiguous 64-bit indices detect storing the thread index or truncation.
    // These are synthetic index tags, not a generated password search range.
    for (std::size_t i = 0; i < 4099; ++i) {
        queries.push_back(
            make_digest("q" + std::to_string(i % 37)));

        indices.push_back(
            (CandidateIndex{1} << 40) + 7 * i);
    }

    // Use sparse IDs to detect accidental indexing by target ID.
    const std::vector<Target> targets = {
        {9001u, queries[0]},
        {7u, queries[1]},
        {4000000000u, make_digest("absent")},
        {31u, queries[0]},  // Same digest, separate target and result.
        {62u, queries[36]}
    };

    const BloomFilter normal = build_bloom(targets);

    BloomFilter all_one{};
    all_one.fill(~std::uint32_t{0});

    bool passed = check_case(
        "normal", normal, targets, queries, indices);

    passed = check_case(
        "all-one", all_one, targets, queries, indices) && passed;

    passed = check_case(
        "empty-targets", build_bloom({}), {},
        queries, indices) && passed;

    passed = check_case(
        "empty-queries", normal, targets, {}, {}) && passed;

    // Zero is a valid candidate index; found determines whether a match exists.
    const std::vector<Target> zero_targets = {
        {12u, queries[0]},
        {333u, queries[1]}
    };

    passed = check_case(
        "index-zero",
        build_bloom(zero_targets),
        zero_targets,
        {queries[0]},
        {0}) && passed;

    std::printf(
        "%s\n",
        passed
            ? "All CUDA Bloom result tests passed."
            : "CUDA Bloom result tests FAILED.");

    return passed ? 0 : 1;
}
