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
0 if all targets are found, 2 if any are missing, and 1 for invalid input.
An empty range is valid.

For multiple targets, use a file with one `TARGET_ID MD5_HEX` pair per line:

```sh
cat > build/targets.txt <<'EOF'
7 900150983cd24fb0d6963f7d28e17f72
42 4911e516e5aa21d327512e0c8b197616
EOF
./build/md5_search --impl serial --targets-file build/targets.txt --length 3 --start 20 --count 17 --mode benchmark
./build/md5_search --impl openmp --targets-file build/targets.txt --length 3 --start 20 --count 17 --threads 4 --mode benchmark
```

These targets are `abc` (index 28) and `abd` (index 29). Target IDs must be unique
unsigned 32-bit integers. Different IDs may have the same digest; each gets its
own result. Blank lines and lines starting with `#` are allowed. Use either
`--target` or `--targets-file`, not both. Output lists each target and one set of
total search statistics; hash counts are per candidate, not per target comparison.

To run both CPU implementations as a Slurm job, submit from the repository root:

```sh
sbatch benchmark/run_cpu_multi.sh --targets-file build/targets.txt --length 3 --start 20 --count 17
```

The job requests 8 CPUs on the `instruction` partition and runs Serial followed
by OpenMP in benchmark mode with the same input and range. OpenMP uses the
allocated CPU count. Override the allocation with `sbatch -c 4 ...` if needed.
Output goes to `cpu_multi-JOBID.out` and `cpu_multi-JOBID.err`; these logs and
the `build/` directory are ignored by Git.

The functions in `include/common.h` use recovery mode. The overloads in
`include/cpu_search.h` add a mode and statistics. CPU searches accept target/result
arrays; zero targets is a no-op. The single-target CLI uses ID 0.

Recovery stops after all targets are found, or when the range is exhausted.
Benchmark scans the whole range and records the smallest matching index per target.
Throughput uses actual hashes computed / elapsed seconds. Timing excludes input
validation and CLI output, and includes OpenMP team startup and joining.
Use benchmark mode with the same range and compiler flags for comparisons.
OpenMP uses static partitions; dynamic scheduling is not implemented.
