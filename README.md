# 759Project
Optimize brute-force MD5 password search algorithm using sequential CPU execution, OpenMP, and CUDA.

## CPU search

Build and test on Linux or WSL with GCC, Make, and OpenMP:

```sh
make -j4
make test
./build/md5_search --impl serial --target 900150983cd24fb0d6963f7d28e17f72 --length 3 --charset lowercase --start 20 --count 17 --mode recovery
./build/md5_search --impl openmp --target 900150983cd24fb0d6963f7d28e17f72 --length 3 --charset lowercase --start 20 --count 17 --threads 4 --mode benchmark
```

Run `./build/md5_search --help` for all arguments and defaults. Exit codes are
0 for found, 2 for not found, and 1 for invalid input. An empty range is valid.

The functions in `include/common.h` use recovery mode. The overloads in
`include/cpu_search.h` add a mode and statistics. CPU searches accept one target;
zero targets is a no-op and multiple targets are rejected. The CLI uses ID 0.

Recovery stops hashing after a match; benchmark scans the whole range.
Throughput uses actual hashes computed / elapsed seconds. Timing excludes input
validation and CLI output, and includes OpenMP team startup and joining.
Use benchmark mode with the same range and compiler flags for comparisons.
OpenMP uses static partitions; dynamic scheduling is not implemented.
