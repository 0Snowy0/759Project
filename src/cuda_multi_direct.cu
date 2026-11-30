#include "cuda_search_multi.h"
#include "gpu_keyspace.h"
#include "cuda_md5.cuh"
#include "cuda_bloom_results.cuh"

#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

namespace {

void check_cuda(cudaError_t error, const char* operation) {
    if (error != cudaSuccess) {
        throw std::runtime_error(
            std::string(operation) + ": " + cudaGetErrorString(error));
    }
}

template <typename T>
class DeviceBuffer {
public:
    explicit DeviceBuffer(std::size_t size) {
        if (size > std::numeric_limits<std::size_t>::max() / sizeof(T)) {
            throw std::invalid_argument("GPU buffer size overflow");
        }

        if (size != 0) {
            check_cuda(
                cudaMalloc(
                    reinterpret_cast<void**>(&pointer_),
                    size * sizeof(T)),
                "cudaMalloc");
        }
    }

    ~DeviceBuffer() {
        if (pointer_) cudaFree(pointer_);
    }

    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    T* get() const {
        return pointer_;
    }

private:
    T* pointer_ = nullptr;
};

class KernelTimer {
public:
    KernelTimer() {
        check_cuda(cudaEventCreate(&start_), "cudaEventCreate start");

        try {
            check_cuda(cudaEventCreate(&stop_), "cudaEventCreate stop");
        } catch (...) {
            cudaEventDestroy(start_);
            throw;
        }
    }

    ~KernelTimer() {
        cudaEventDestroy(stop_);
        cudaEventDestroy(start_);
    }

    cudaEvent_t start() const {
        return start_;
    }

    cudaEvent_t stop() const {
        return stop_;
    }

private:
    cudaEvent_t start_ = nullptr;
    cudaEvent_t stop_ = nullptr;
};

// Each CUDA thread owns a disjoint grid-stride sequence of candidate offsets.
// Passing the beginning of the current chunk keeps absolute indices correct.
// Compile two variants so the implementation choice is outside the hot loop.
template <bool UseBloom>
__global__ void cuda_multi_kernel(
    SearchConfig config,
    const Target* targets,
    unsigned int target_count,
    const std::uint32_t* bloom_bits,
    SearchResult* results,
    unsigned int* found_count,
    unsigned long long* recovery_hashes,
    CandidateIndex chunk_start,
    CandidateIndex chunk_count,
    bool recovery) {

    const CandidateIndex thread_id =
        static_cast<CandidateIndex>(blockIdx.x) * blockDim.x + threadIdx.x;

    const CandidateIndex stride =
        static_cast<CandidateIndex>(gridDim.x) * blockDim.x;

    unsigned long long local_hashes = 0;

    for (CandidateIndex offset = thread_id;
         offset < chunk_count;
         offset += stride) {

        // Checking every 64 iterations limits global atomic-read overhead.
        // An in-flight chunk may still hash extra candidates after a match.
        if (recovery &&
            ((local_hashes & 63ULL) == 0ULL) &&
            atomicAdd(found_count, 0u) == target_count) {
            break;
        }

        const CandidateIndex absolute_index = chunk_start + offset;

        char password[MAX_PASSWORD_LENGTH + 1];
        gpu_index_to_password(absolute_index, config, password);

        Digest computed{};
        device_md5(
            password,
            static_cast<std::size_t>(config.password_length),
            computed);

        ++local_hashes;

        // Both variants share exact comparison and result recording.
        if constexpr (UseBloom) {
            bloom_lookup_and_record(
                computed,
                absolute_index,
                bloom_bits,
                targets,
                target_count,
                results,
                found_count);
        } else {
            record_exact_matches(
                computed,
                absolute_index,
                targets,
                target_count,
                results,
                found_count);
        }
    }

    // Benchmark mode reports the known full range from the host.
    // Recovery aggregates counts once per thread instead of once per hash.
    if (recovery && local_hashes != 0) {
        atomicAdd(recovery_hashes, local_hashes);
    }
}

void validate_arguments(
    const SearchConfig& config,
    const Target* targets,
    std::size_t target_count,
    SearchResult* results,
    const CudaMultiOptions& options) {

    validate_search_config(config);

    if (options.mode != SearchMode::Recovery &&
        options.mode != SearchMode::Benchmark) {
        throw std::invalid_argument("Invalid CUDA search mode");
    }

    if (options.threads_per_block < 1 ||
        options.max_blocks < 1 ||
        options.chunk_candidates == 0) {
        throw std::invalid_argument(
            "CUDA block size, max blocks, and chunk size must be positive");
    }

    if (target_count > std::numeric_limits<unsigned int>::max()) {
        throw std::invalid_argument("Too many target hashes");
    }

    if (target_count == 0) return;

    if (targets == nullptr || results == nullptr) {
        throw std::invalid_argument(
            "Target and result pointers must not be null");
    }

    std::unordered_set<TargetId> ids;

    for (std::size_t i = 0; i < target_count; ++i) {
        if (!ids.insert(targets[i].id).second) {
            throw std::invalid_argument("Target IDs must be unique");
        }
    }
}

template <bool UseBloom>
void search_cuda_multi_impl(
    const SearchConfig& config,
    const Target* targets,
    std::size_t target_count,
    SearchResult* results,
    const CudaMultiOptions& options,
    CudaMultiStats& stats) {

    stats = {};
    validate_arguments(config, targets, target_count, results, options);

    for (std::size_t i = 0; i < target_count; ++i) {
        results[i] = {targets[i].id, 0u, 0u};
    }

    if (target_count == 0 || config.candidate_count == 0) return;

    int active_device = 0;
    check_cuda(cudaGetDevice(&active_device), "cudaGetDevice");

    cudaDeviceProp properties{};
    check_cuda(
        cudaGetDeviceProperties(&properties, active_device),
        "cudaGetDeviceProperties");

    if (options.threads_per_block > properties.maxThreadsPerBlock) {
        throw std::invalid_argument("CUDA block size exceeds device limit");
    }

    const int max_blocks =
        std::min(options.max_blocks, properties.maxGridSize[0]);

    const auto wall_start = std::chrono::steady_clock::now();

    DeviceBuffer<Target> d_targets(target_count);
    DeviceBuffer<SearchResult> d_results(target_count);
    DeviceBuffer<unsigned int> d_found(1);
    DeviceBuffer<unsigned long long> d_hashes(1);

    DeviceBuffer<std::uint32_t> d_bloom(
        UseBloom ? BLOOM_BIT_COUNT / 32 : 0);

    if constexpr (UseBloom) {
        // Include CPU construction and the upload in the total wall time.
        const std::vector<Target> host_targets(
            targets, targets + target_count);

        const BloomFilter bloom = build_bloom(host_targets);

        check_cuda(
            cudaMemcpy(
                d_bloom.get(),
                bloom.data(),
                bloom.size() * sizeof(std::uint32_t),
                cudaMemcpyHostToDevice),
            "upload Bloom table");
    }

    const std::size_t target_bytes = target_count * sizeof(Target);
    const std::size_t result_bytes = target_count * sizeof(SearchResult);

    check_cuda(
        cudaMemcpy(
            d_targets.get(), targets, target_bytes, cudaMemcpyHostToDevice),
        "upload targets");

    check_cuda(
        cudaMemcpy(
            d_results.get(), results, result_bytes, cudaMemcpyHostToDevice),
        "upload results");

    check_cuda(
        cudaMemset(d_found.get(), 0, sizeof(unsigned int)),
        "initialize found count");

    check_cuda(
        cudaMemset(d_hashes.get(), 0, sizeof(unsigned long long)),
        "initialize hash count");

    KernelTimer timer;

    const bool recovery = options.mode == SearchMode::Recovery;
    CandidateIndex processed = 0;

    while (processed < config.candidate_count) {
        const CandidateIndex chunk_count = std::min(
            options.chunk_candidates,
            config.candidate_count - processed);

        const CandidateIndex required_blocks =
            1 + (chunk_count - 1) /
                    static_cast<CandidateIndex>(options.threads_per_block);

        const int blocks = static_cast<int>(
            std::min(
                required_blocks,
                static_cast<CandidateIndex>(max_blocks)));

        check_cuda(
            cudaEventRecord(timer.start()),
            "record kernel start");

        cuda_multi_kernel<UseBloom><<<blocks, options.threads_per_block>>>(
            config,
            d_targets.get(),
            static_cast<unsigned int>(target_count),
            d_bloom.get(),
            d_results.get(),
            d_found.get(),
            d_hashes.get(),
            config.start_index + processed,
            chunk_count,
            recovery);

        check_cuda(
            cudaGetLastError(),
            "CUDA multi-target kernel launch");

        check_cuda(
            cudaEventRecord(timer.stop()),
            "record kernel stop");

        check_cuda(
            cudaEventSynchronize(timer.stop()),
            "CUDA multi-target kernel execution");

        float milliseconds = 0.0f;

        check_cuda(
            cudaEventElapsedTime(
                &milliseconds, timer.start(), timer.stop()),
            "CUDA multi-target kernel timing");

        stats.kernel_seconds +=
            static_cast<double>(milliseconds) / 1000.0;

        ++stats.chunks_launched;
        stats.blocks_last_launch = blocks;
        processed += chunk_count;

        if (recovery) {
            unsigned int found = 0;

            check_cuda(
                cudaMemcpy(
                    &found,
                    d_found.get(),
                    sizeof(found),
                    cudaMemcpyDeviceToHost),
                "read found count");

            if (found == target_count) break;
        }
    }

    check_cuda(
        cudaMemcpy(
            results, d_results.get(), result_bytes, cudaMemcpyDeviceToHost),
        "download results");

    if (recovery) {
        unsigned long long hashes = 0;

        check_cuda(
            cudaMemcpy(
                &hashes,
                d_hashes.get(),
                sizeof(hashes),
                cudaMemcpyDeviceToHost),
            "read hash count");

        stats.hashes_computed = static_cast<CandidateIndex>(hashes);
    } else {
        stats.hashes_computed = config.candidate_count;
    }

    for (std::size_t i = 0; i < target_count; ++i) {
        stats.found_targets += (results[i].found != 0);
    }

    stats.threads_per_block = options.threads_per_block;

    stats.elapsed_seconds = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - wall_start).count();
}

}  // namespace

void search_cuda_multi_direct(
    const SearchConfig& config,
    const Target* targets,
    std::size_t target_count,
    SearchResult* results,
    const CudaMultiOptions& options,
    CudaMultiStats& stats) {

    search_cuda_multi_impl<false>(
        config, targets, target_count, results, options, stats);
}

void search_cuda_multi_bloom(
    const SearchConfig& config,
    const Target* targets,
    std::size_t target_count,
    SearchResult* results,
    const CudaMultiOptions& options,
    CudaMultiStats& stats) {

    search_cuda_multi_impl<true>(
        config, targets, target_count, results, options, stats);
}
