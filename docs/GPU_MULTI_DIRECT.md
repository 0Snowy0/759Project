# CUDA keyspace partition and multi-target direct search

This module is the **direct-lookup baseline** for the ECE 759 project. It adds a
GPU keyspace generator and multi-target search, without implementing Bloom
filters or changing teammates' CPU / single-target CUDA APIs.

## Files to add

| File | Responsibility |
|---|---|
| `include/gpu_keyspace.h` | Portable 64-bit index-to-password and grid-stride helpers |
| `include/cuda_search_multi.h` | Independent CUDA direct-search API and timing options |
| `src/cuda_multi_direct.cu` | GPU keyspace traversal, MD5 call, direct target comparison, atomic results, host wrapper |
| `src/cuda_multi_main.cpp` | Standalone multi-target CLI |
| `tests/test_gpu_keyspace.cpp` | No-GPU tests for partition coverage and CPU/GPU password order |
| `tests/test_cuda_multi.cu` | Device correctness and boundary tests |
| `tests/run_cuda_multi_test.sh` | Euler GPU Slurm job |
| `Makefile.cuda_multi` | Optional build rules, includes the unchanged shared `Makefile` |
| `benchmarks/run_cuda_multi_bench.py` | Controlled synthetic throughput CSV |

## Build and test

From the repository root (where the existing `Makefile`, `include/`, `src/`,
`tests/` are located):

```sh
# Can run on a normal Linux laptop without CUDA:
make -f Makefile.cuda_multi test_gpu_keyspace
make test

# On a CUDA-enabled GPU compute node with CUDA 12.5 loaded:
make -f Makefile.cuda_multi test_cuda_multi
make -f Makefile.cuda_multi cuda_multi

# On Euler, submit rather than executing a GPU binary on the login node:
sbatch tests/run_cuda_multi_test.sh
```

The existing `Makefile` specifies `NVCCFLAGS = -arch=sm_89` for the Euler
RTX 4000 SFF Ada GPU. If the GPU differs, adjust `NVCCFLAGS` to match
`nvidia-smi --query-gpu=name,compute_cap --format=csv`.

## Standalone example

```sh
./build/md5_multi_cuda \
    --target 900150983cd24fb0d6963f7d28e17f72 \
    --target ab56b4d92b40713acc5af89985d4b786 \
    --charset lowercase --length 3 \
    --start 20 --count 10000 --block 256 \
    --chunk 1024 --mode benchmark
```

The first target is `abc` (index 28); the second is MD5 of `abcde`
(length 5), so the second target is not present in this length-3 search.
The CLI returns code 2 if at least one target is not found. In benchmark
mode, **all 10,000 candidates are hashed** even though `abc` is found.

For a positive multi-target example, use `--charset digits --length 7`, with
`--target 29c3eea3f305d6b823f562ac4be35217` (for `0000000`) and
`--target fcea920f7412b5da7be0cf42b8c93759` (for `1234567`),
`--start 0 --count 2000000`.

## GPU keyspace partitioning

The valid search interval is half open:

```
[start_index, start_index + candidate_count)
```

For B blocks and T threads/block, there are S = B*T GPU threads.
A thread with global ID t processes local offsets:

```
t, t + S, t + 2*S, ...   < candidate_count_for_this_chunk
```

The absolute candidate index is

```
absolute_index = start_index + chunk_processed + local_offset
```

For example, with 8 total threads and 10 candidates, thread 0 takes offsets
0 and 8; thread 1 takes 1 and 9; threads 2-7 each take one. No candidate is
skipped, repeated, or assigned to two threads. All offsets and indices are
`uint64_t`, including the end of the 62^7 search space (3,521,614,606,208).

Conversion to text uses repeated modulo/division by radix, filled right to
left, with leading zeros retained. For a digits length-3 search, absolute
index 12 is `012`; for alphanumeric length-2, index 26 is `aA`.
This is the same enumeration order as the existing CPU implementation.

The host splits the range into chunks (default 2^20 candidates) to avoid
launching a single unbounded kernel. This is **GPU work scheduling**, not a
requirement that the entire keyspace fit in GPU memory: candidates are generated
in registers and not stored globally.

## Multi-target direct lookup

For each candidate, a thread calls the teammate's `device_md5` exactly once.
It then compares all 16 digest bytes to each target (`Target.digest`).
The device does not store a duplicate password list. It only stores the target
array and one `SearchResult` per target.

For each matched target, `atomicCAS` claims the result slot, allowing only one
thread to record the index. An `atomicAdd` increments the number of unique
matched target slots. Two targets with the *same* digest but different IDs are
both returned as found. All results are copied to CPU after kernel completion.
The stored index is any valid matching index, as permitted by `common.h`.

In **benchmark** mode, every candidate in the configured range is hashed,
independently of how many targets have been found. Thus
`hashes_computed == candidate_count`, and throughput is comparable across
runs. In **recovery** mode, work can stop after all targets have been found;
checks are throttled to once per 64 candidates per thread to reduce contention.
Some threads may finish extra in-flight work before observing completion.
If one target is absent, the complete range must still be searched.

This direct algorithm performs O(N) MD5 hashes, O(N*M) digest comparisons,
and O(M) storage for N candidate passwords and M targets. The Bloom filter
extension can reduce most of the M comparisons by filtering non-matches first;
**this module intentionally does not implement Bloom**.

## Performance methodology

Two separately labeled timings are reported:

- `Total Wall Time`: device allocation, target transfer, launches, CPU↔GPU
  synchronization and result transfer (but not CLI parsing/validation).
- `Kernel Time`: time inside CUDA kernels measured with CUDA events.

Both throughput metrics use **candidate MD5 hashes**, not candidate-target
comparisons. Direct-search throughput can decrease when target count increases.
For fair serial/OpenMP/CUDA comparisons use `--mode benchmark` and the same
start, count, length, and charset, with consistent compiler flags. The current
shared CPU CLI is single-target; use its benchmark mode for the one-target
comparison. Use the team's future CPU multi-target API for T > 1.

Create a CSV on a CUDA node:

```sh
python3 benchmarks/run_cuda_multi_bench.py --output cuda_multi_direct.csv
```

This runs a small 7-digit **synthetic** workload, varying candidate count
(10^5, 10^6, 10^7), target count (1, 4, 16), and CUDA block size
(128, 256, 512), with 3 repeats. `--help` exposes smaller experiment choices.
For a profiler comparison, run `ncu` on a manageable benchmark range and
report GPU SM utilization, occupancy, register count, and kernel duration.
Do not report simulated numbers as measured throughput.

## Integration notes / limitations

- Only `src/cuda_multi_direct.cu` includes `src/cuda_md5.cuh` in each executable;
  avoid including that `.cuh` from multiple CUDA translation units because
  it currently *defines* `__constant__` arrays in the header.
- The code uses the current CUDA device (via `cudaGetDevice`) for GPU
  property validation; single-device GPU search only. Multi-GPU partitioning is a separate problem.
- Performance may be dominated by repeated 64-bit integer division in
  index-to-password and linear target comparisons. Profiling should tell us
  whether incremental base-N counters or a Bloom filter is worth optimizing.
- The provided container has `g++` but no NVIDIA CUDA toolkit/GPU. CPU-side
  tests were run here; **device-side kernel execution must still be tested on
  Euler** before treating this as GPU-validated.
- Use only on synthetic targets or hashes that you own / have permission to
  test, as stated in the course project instructions.
