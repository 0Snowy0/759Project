#ifndef ECE759_CUDA_MD5_CUH
#define ECE759_CUDA_MD5_CUH

#include "common.h"

// Device-side MD5. This mirrors md5_cpu.cpp (src/md5_cpu.cpp) exactly rather
// than being a separate implementation: every password in this project is
// 1-7 bytes (MIN_PASSWORD_LENGTH..MAX_PASSWORD_LENGTH), so the message plus
// the 0x80 padding byte and the 8-byte bit-length always fit in a single
// 512-bit (16-word) block. There is no multi-block loop to parallelize here,
// so porting the compression function as-is is correct, not a simplification.

namespace cuda_md5_detail {

// Same round constants/rotation counts as md5_cpu.cpp, but declared in
// __constant__ memory instead of an ordinary array. Every thread in a warp
// reads K[i] and ROTATIONS[i] at the *same* i on the same loop iteration
// (the index depends only on the round number, never on thread-specific
// data), so this is exactly the access pattern constant memory is built for:
// one broadcast read serves the whole warp instead of 32 separate loads.
__constant__ std::uint32_t K[64] = {
    0xd76aa478, 0xe8c7b756, 0x242070db, 0xc1bdceee,
    0xf57c0faf, 0x4787c62a, 0xa8304613, 0xfd469501,
    0x698098d8, 0x8b44f7af, 0xffff5bb1, 0x895cd7be,
    0x6b901122, 0xfd987193, 0xa679438e, 0x49b40821,
    0xf61e2562, 0xc040b340, 0x265e5a51, 0xe9b6c7aa,
    0xd62f105d, 0x02441453, 0xd8a1e681, 0xe7d3fbc8,
    0x21e1cde6, 0xc33707d6, 0xf4d50d87, 0x455a14ed,
    0xa9e3e905, 0xfcefa3f8, 0x676f02d9, 0x8d2a4c8a,
    0xfffa3942, 0x8771f681, 0x6d9d6122, 0xfde5380c,
    0xa4beea44, 0x4bdecfa9, 0xf6bb4b60, 0xbebfbc70,
    0x289b7ec6, 0xeaa127fa, 0xd4ef3085, 0x04881d05,
    0xd9d4d039, 0xe6db99e5, 0x1fa27cf8, 0xc4ac5665,
    0xf4292244, 0x432aff97, 0xab9423a7, 0xfc93a039,
    0x655b59c3, 0x8f0ccc92, 0xffeff47d, 0x85845dd1,
    0x6fa87e4f, 0xfe2ce6e0, 0xa3014314, 0x4e0811a1,
    0xf7537e82, 0xbd3af235, 0x2ad7d2bb, 0xeb86d391
};

__constant__ int ROTATIONS[64] = {
    7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22,
    5, 9, 14, 20, 5, 9, 14, 20, 5, 9, 14, 20, 5, 9, 14, 20,
    4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23,
    6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21
};

// __forceinline__ because this is called once per candidate inside the
// hottest loop in the whole project (eventually millions of times per
// thread) - we want it inlined into the caller, not paid for as a real
// function call every time.
__device__ __forceinline__ std::uint32_t rotate_left(std::uint32_t value, int shift) {
    return (value << shift) | (value >> (32 - shift));
}

}  // namespace cuda_md5_detail

// Same contract as md5_cpu() in src/md5_cpu.cpp: length is 1-7 bytes,
// excludes the terminating '\0', and digest.bytes[] is written in standard
// MD5 byte order. Deliberately does NOT validate length the way md5_cpu()
// does (no exceptions on the device) - callers must only pass valid lengths,
// which the search kernels that call this will guarantee by construction.
__device__ __forceinline__ void device_md5(const char* password, std::size_t length,
                                           Digest& digest) {
    using namespace cuda_md5_detail;

    std::uint32_t words[16] = {};
    for (std::size_t i = 0; i < length; ++i) {
        words[i / 4] |= static_cast<std::uint32_t>(
            static_cast<unsigned char>(password[i])) << (8 * (i % 4));
    }
    words[length / 4] |= 0x80u << (8 * (length % 4));
    // Length is at most 7 bytes, so the high 32 bits of the bit length are zero.
    words[14] = static_cast<std::uint32_t>(length * 8);

    std::uint32_t a = 0x67452301;
    std::uint32_t b = 0xefcdab89;
    std::uint32_t c = 0x98badcfe;
    std::uint32_t d = 0x10325476;

    // Deliberately not #pragma unroll'd: fully unrolling all 64 rounds would
    // multiply the code size of this branchy loop and could push register
    // usage per thread up enough to hurt occupancy. Whether unrolling helps
    // or hurts here is exactly the kind of thing to check with Nsight
    // Compute later, not assume.
    for (int i = 0; i < 64; ++i) {
        std::uint32_t f;
        int word_index;
        if (i < 16) {
            f = (b & c) | (~b & d);
            word_index = i;
        } else if (i < 32) {
            f = (d & b) | (~d & c);
            word_index = (5 * i + 1) % 16;
        } else if (i < 48) {
            f = b ^ c ^ d;
            word_index = (3 * i + 5) % 16;
        } else {
            f = c ^ (b | ~d);
            word_index = (7 * i) % 16;
        }
        const std::uint32_t next_b = b + rotate_left(a + f + K[i] + words[word_index],
                                                      ROTATIONS[i]);
        a = d;
        d = c;
        c = b;
        b = next_b;
    }

    const std::uint32_t state[4] = {
        a + 0x67452301u, b + 0xefcdab89u, c + 0x98badcfeu, d + 0x10325476u
    };
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            digest.bytes[4 * i + j] = static_cast<unsigned char>(state[i] >> (8 * j));
        }
    }
}

#endif  // ECE759_CUDA_MD5_CUH
