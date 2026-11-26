// Correctness test for device_md5() (src/cuda_md5.cuh). This does NOT check
// hardcoded hash strings - it runs the same passwords through the existing,
// already-correct md5_cpu() (src/md5_cpu.cpp) on the host and through
// device_md5() on the GPU, then compares the 16 digest bytes directly. That
// way the test can't be wrong about what the "right" hash is; it only has to
// get the CPU/GPU comparison right.

#include "cpu_search.h"
#include "cuda_md5.cuh"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

void check_cuda(cudaError_t result, const char* what) {
    if (result != cudaSuccess) {
        std::fprintf(stderr, "%s failed: %s\n", what, cudaGetErrorString(result));
        std::exit(1);
    }
}

// One thread per test password; each computes its own digest independently.
__global__ void md5_test_kernel(const char* passwords, const int* lengths,
                                int stride, int count, Digest* digests) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    device_md5(passwords + i * stride, static_cast<std::size_t>(lengths[i]), digests[i]);
}

}  // namespace

int main() {
    // Covers both password-length boundaries (1 and 7) and all three
    // charsets this project supports (digits, lowercase, alphanumeric).
    const std::vector<std::string> tests = {
        "a", "z", "0", "9",
        "ab", "abc", "ABC", "a1B",
        "abcdef", "ABCDEFG", "0123456", "zZ9aA0z",
    };

    const int count = static_cast<int>(tests.size());
    const int stride = MAX_PASSWORD_LENGTH;  // 7: fixed-width slot per password

    std::vector<char> host_passwords(static_cast<std::size_t>(count) * stride, 0);
    std::vector<int> host_lengths(static_cast<std::size_t>(count));
    std::vector<Digest> expected(static_cast<std::size_t>(count));

    for (int i = 0; i < count; ++i) {
        const std::string& s = tests[static_cast<std::size_t>(i)];
        host_lengths[static_cast<std::size_t>(i)] = static_cast<int>(s.size());
        std::memcpy(host_passwords.data() + i * stride, s.data(), s.size());
        md5_cpu(s.data(), s.size(), expected[static_cast<std::size_t>(i)]);
    }

    char* device_passwords = nullptr;
    int* device_lengths = nullptr;
    Digest* device_digests = nullptr;
    check_cuda(cudaMalloc(&device_passwords, host_passwords.size()), "cudaMalloc passwords");
    check_cuda(cudaMalloc(&device_lengths, static_cast<std::size_t>(count) * sizeof(int)),
              "cudaMalloc lengths");
    check_cuda(cudaMalloc(&device_digests, static_cast<std::size_t>(count) * sizeof(Digest)),
              "cudaMalloc digests");

    check_cuda(cudaMemcpy(device_passwords, host_passwords.data(), host_passwords.size(),
                          cudaMemcpyHostToDevice), "copy passwords");
    check_cuda(cudaMemcpy(device_lengths, host_lengths.data(),
                          static_cast<std::size_t>(count) * sizeof(int),
                          cudaMemcpyHostToDevice), "copy lengths");

    const int threads_per_block = 32;
    const int blocks = (count + threads_per_block - 1) / threads_per_block;
    md5_test_kernel<<<blocks, threads_per_block>>>(device_passwords, device_lengths,
                                                    stride, count, device_digests);
    check_cuda(cudaGetLastError(), "kernel launch");
    check_cuda(cudaDeviceSynchronize(), "kernel sync");

    std::vector<Digest> actual(static_cast<std::size_t>(count));
    check_cuda(cudaMemcpy(actual.data(), device_digests,
                          static_cast<std::size_t>(count) * sizeof(Digest),
                          cudaMemcpyDeviceToHost), "copy digests back");

    cudaFree(device_passwords);
    cudaFree(device_lengths);
    cudaFree(device_digests);

    bool all_passed = true;
    for (int i = 0; i < count; ++i) {
        const auto idx = static_cast<std::size_t>(i);
        const bool match = std::memcmp(actual[idx].bytes, expected[idx].bytes,
                                       MD5_DIGEST_SIZE) == 0;
        std::printf("[%s] \"%s\" -> GPU %s CPU %s\n", match ? "PASS" : "FAIL",
                   tests[idx].c_str(), digest_to_hex(actual[idx]).c_str(),
                   digest_to_hex(expected[idx]).c_str());
        all_passed = all_passed && match;
    }

    if (all_passed) {
        std::printf("All %d device_md5() cases matched md5_cpu().\n", count);
    }
    return all_passed ? 0 : 1;
}
