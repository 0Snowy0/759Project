#!/usr/bin/env python3
"""Compare Direct and Bloom on synthetic 7-digit targets (CUDA node only)."""

import argparse
import csv
import hashlib
import math
import pathlib
import re
import subprocess
import sys


def get_field(output, label):
    match = re.search(r"^" + re.escape(label) + r"\s*:\s*(\S+)", output, re.M)
    if match is None:
        raise RuntimeError(f"Missing '{label}' in output:\n{output}")
    return match.group(1)


def run_once(options, implementation, count, n_targets, block, hashes, rep):
    args = [
        options.program,
        "--impl", implementation,
        "--charset", "digits", "--length", "7",
        "--mode", "benchmark", "--start", "0",
        "--count", str(count), "--block", str(block),
        "--chunk", str(options.chunk),
    ]
    for target_hash in hashes[:n_targets]:
        args += ["--target", target_hash]

    result = subprocess.run(args, text=True, capture_output=True)
    if result.returncode != 0:
        raise RuntimeError(
            f"{implementation} failed: count={count}, targets={n_targets}, "
            f"block={block}, repeat={rep}, exit={result.returncode}\n"
            f"{result.stdout}\n{result.stderr}"
        )

    expected_header = f"CUDA MD5 Multi-target {implementation.title()}"
    if expected_header not in result.stdout:
        raise RuntimeError(f"Unexpected implementation in output:\n{result.stdout}")

    row = dict(
        implementation=implementation,
        candidate_count=count,
        target_count=n_targets,
        threads_per_block=block,
        chunk_candidates=options.chunk,
        repeat=rep,
        hashes_computed=int(get_field(result.stdout, "Hashes Computed")),
        wall_seconds=float(get_field(result.stdout, "Total Wall Time")),
        kernel_seconds=float(get_field(result.stdout, "Kernel Time")),
        wall_hashes_per_sec=float(get_field(result.stdout, "Total Throughput")),
        kernel_hashes_per_sec=float(get_field(result.stdout, "Kernel Throughput")),
        found_targets=int(get_field(result.stdout, "Found Targets")),
    )
    if row["hashes_computed"] != count or row["found_targets"] != n_targets:
        raise RuntimeError(f"Incorrect search counts:\n{result.stdout}")
    for field in (
        "wall_seconds", "kernel_seconds",
        "wall_hashes_per_sec", "kernel_hashes_per_sec",
    ):
        if not math.isfinite(row[field]) or row[field] <= 0:
            raise RuntimeError(f"Invalid {field}: {row[field]}")
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--program", default="./build/md5_multi_cuda")
    parser.add_argument("--output", default="cuda_multi_compare.csv")
    parser.add_argument(
        "--impls", nargs="+", choices=["direct", "bloom"],
        default=["direct", "bloom"],
    )
    parser.add_argument("--counts", type=int, nargs="+", default=[1000000])
    parser.add_argument("--targets", type=int, nargs="+", default=[1, 16, 64, 256, 1024])
    parser.add_argument("--blocks", type=int, nargs="+", default=[256])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--chunk", type=int, default=1 << 20)
    options = parser.parse_args()

    if min(options.counts + options.targets + options.blocks +
           [options.repeats, options.chunk]) < 1:
        parser.error("Counts, targets, blocks, repeats, and chunk must be positive")
    if max(options.counts) > 10000000:
        parser.error("A digits/length-7 search cannot exceed 10^7 candidates")
    if max(options.targets) > min(options.counts):
        parser.error("Target count must not exceed the smallest candidate count")
    if max(options.blocks) > 1024:
        parser.error("Threads per block must not exceed 1024")
    if len(set(options.impls)) != len(options.impls):
        parser.error("Do not repeat an implementation in --impls")

    # Use the same synthetic targets in every Direct/Bloom pair.
    # All targets are inside every requested search interval.
    hashes = [
        hashlib.md5(f"{i:07d}".encode("ascii")).hexdigest()
        for i in range(max(options.targets))
    ]
    fields = [
        "implementation", "candidate_count", "target_count",
        "threads_per_block", "chunk_candidates", "repeat",
        "hashes_computed", "wall_seconds", "kernel_seconds",
        "wall_hashes_per_sec", "kernel_hashes_per_sec", "found_targets",
    ]
    outpath = pathlib.Path(options.output)
    outpath.parent.mkdir(parents=True, exist_ok=True)
    total_runs = (len(options.counts) * len(options.targets) *
                  len(options.blocks) * options.repeats * len(options.impls))
    completed = 0

    # Each invocation is a new process. Timings come from the CUDA program;
    # wall_seconds is its reported search time, not Python subprocess time.
    with outpath.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        handle.flush()
        for count in options.counts:
            for n_targets in options.targets:
                for block in options.blocks:
                    for rep in range(1, options.repeats + 1):
                        # Alternate order to reduce systematic ordering bias.
                        order = options.impls if rep % 2 else options.impls[::-1]
                        for implementation in order:
                            row = run_once(
                                options, implementation, count,
                                n_targets, block, hashes, rep,
                            )
                            writer.writerow(row)
                            handle.flush()
                            completed += 1
                            print(
                                f"[{completed}/{total_runs}] {implementation:6s} / "
                                f"N={count} / targets={n_targets} / "
                                f"block={block} / repeat={rep}: "
                                f"kernel={row['kernel_seconds']:.6g} s, "
                                f"wall={row['wall_seconds']:.6g} s",
                                flush=True,
                            )
    print(f"Wrote {outpath} ({completed} rows)")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        sys.exit(f"ERROR: {exc}")
