#!/usr/bin/env python3
"""Small, reproducible synthetic CUDA multi-target benchmark (CUDA node only).

Run after: make -f Makefile.cuda_multi cuda_multi
  python3 benchmarks/run_cuda_multi_bench.py --output cuda_multi_direct.csv

Target MD5 strings are generated from OUR OWN 7-digit test strings, not obtained
from a leaked database. No actual password lists or external systems are used.
"""

import argparse
import csv
import hashlib
import pathlib
import re
import subprocess
import sys


def get_field(output, label):
    matched = re.search(r"^" + re.escape(label) + r"\s*:\s*(\S+)", output, re.M)
    if matched is None:
        raise RuntimeError(f"Missing '{label}' in output:\n{output}")
    return matched.group(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--program", default="./build/md5_multi_cuda")
    parser.add_argument("--output", default="cuda_multi_direct.csv")
    parser.add_argument("--counts", type=int, nargs="+", default=[100000, 1000000, 10000000])
    parser.add_argument("--targets", type=int, nargs="+", default=[1, 4, 16])
    parser.add_argument("--blocks", type=int, nargs="+", default=[128, 256, 512])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--chunk", type=int, default=1 << 20)
    options = parser.parse_args()
    if options.repeats < 1 or min(options.counts + options.targets + options.blocks) < 1:
        parser.error("All count/target/block/repeat settings must be positive")
    if max(options.counts) > 10000000:
        parser.error("For this synthetic digits/length-7 test, count cannot exceed 10^7")
    if max(options.targets) > min(options.counts):
        parser.error("Target count must not exceed the smallest tested candidate count")

    passwords = [f"{i:07d}" for i in range(max(options.targets))]
    hashes = [hashlib.md5(p.encode("ascii")).hexdigest() for p in passwords]
    fields = ["candidate_count", "target_count", "threads_per_block", "repeat",
              "hashes_computed", "wall_seconds", "kernel_seconds",
              "wall_hashes_per_sec", "kernel_hashes_per_sec", "found_targets"]
    outpath = pathlib.Path(options.output)
    outpath.parent.mkdir(parents=True, exist_ok=True)
    with outpath.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for count in options.counts:
            for n_targets in options.targets:
                for block in options.blocks:
                    for rep in range(options.repeats):
                        args = [options.program, "--charset", "digits", "--length", "7",
                                "--mode", "benchmark", "--start", "0",
                                "--count", str(count), "--block", str(block),
                                "--chunk", str(options.chunk)]
                        for target_hash in hashes[:n_targets]:
                            args += ["--target", target_hash]
                        result = subprocess.run(args, text=True, capture_output=True)
                        if result.returncode != 0:
                            raise RuntimeError(
                                f"CUDA run failed with code {result.returncode}:\n"
                                f"{result.stdout}\n{result.stderr}")
                        row = dict(candidate_count=count, target_count=n_targets,
                                   threads_per_block=block, repeat=rep,
                                   hashes_computed=int(get_field(result.stdout, "Hashes Computed")),
                                   wall_seconds=float(get_field(result.stdout, "Total Wall Time")),
                                   kernel_seconds=float(get_field(result.stdout, "Kernel Time")),
                                   wall_hashes_per_sec=float(get_field(result.stdout, "Total Throughput")),
                                   kernel_hashes_per_sec=float(get_field(result.stdout, "Kernel Throughput")),
                                   found_targets=int(get_field(result.stdout, "Found Targets")))
                        assert row["hashes_computed"] == count
                        assert row["found_targets"] == n_targets
                        writer.writerow(row)
                        handle.flush()
                        print(f"{count:>9} candidates / {n_targets:>2} targets / "
                              f"{block:>3} threads/block / repeat {rep + 1}: "
                              f"{row['kernel_hashes_per_sec']:.2e} kernel hashes/s")
    print(f"Wrote {outpath}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        sys.exit(f"ERROR: {exc}")
