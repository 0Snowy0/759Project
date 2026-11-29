# 759Project
Optimize brute-force MD5 password search algorithm using sequential CPU execution, OpenMP, and CUDA.

## CPU search

Build and test on Linux with GCC, Make, and OpenMP:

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

## Shared dataset and CPU measurements

`data/shared/` contains fixed inputs, not measured results. Its default case uses
seed 759, length 6, alphanumeric charset, start index 0 and 1,000,000 candidates.
The files with 1/16/64/256 targets are prefixes of the same list of 256 distinct
indices. All targets are in the requested range. IDs begin at 0.

- `config.json`: exact charset order, range, seed, sampling method and file checksums.
- `targets_N.txt`: `TARGET_ID MD5_HEX`, accepted by `--targets-file`.
- `expected.csv`: target ID, password, expected candidate index and digest.

CPU and GPU implementations should use the same config and target file, then
check every target against `expected.csv`. The GPU search driver still needs to
read these inputs; this does not add a CUDA search implementation. Python's
standard-library MD5 is used only to generate and verify data, not for CPU search.

Regenerate the checked-in inputs and verify both CLI paths:

```sh
python3 data/generate_targets.py
make -j4
make test
make test_dataset
```

For a quick search check with a separate small dataset:

```sh
python3 data/generate_targets.py --output build/smoke_data --length 4 --charset digits --start 137 --count 4096
python3 benchmark/run_cpu_dataset.py --dataset build/smoke_data --threads 1 2 --modes recovery benchmark --warmups 0 --repeats 1
```

For measurements on the fixed shared dataset, submit from the repository root:

```sh
sbatch benchmark/run_cpu_dataset.sh
```

The job requests 8 CPUs. It runs Serial and OpenMP with 1/2/4/8 threads, separately
checks the single-target CLI and 1-target file path, and covers 16/64/256 targets.
The default is one warmup and five measured runs per configuration in benchmark
mode. Run order is shuffled using the dataset seed. Every run verifies the
returned passwords, indices, thread count and actual hash count before saving a
CSV row. CSV time comes from the search timer, excluding process startup and
printing. Warmups are checked but excluded from the CSV.

Results are written to a new timestamped CSV in `results/`, with config/binary
checksums, Git revision, node, CPU identifier and run parameters. Existing output
files are not overwritten. The CSV and Slurm logs are ignored by Git. Summarize
repeats by median and variation when plotting throughput and Serial/OpenMP speedup.
Keep dataset, API, target count and mode separate when grouping CSV rows;
do not mix recovery timing with benchmark throughput.
The default workload is a starting point; adjust candidate count after a pilot
if runs are too short, and share the newly generated dataset with all backends.

```sh
# Create a different workload without overwriting the shared inputs.
python3 data/generate_targets.py --output build/larger_data --count 10000000
sbatch benchmark/run_cpu_dataset.sh --dataset build/larger_data --repeats 5
```
