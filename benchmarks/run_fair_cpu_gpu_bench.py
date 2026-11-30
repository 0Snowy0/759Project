#!/usr/bin/env python3
"""Reproducible single-/multi-target MD5 performance comparison for ECE 759.

Targets are synthetic: MD5("0000000"), MD5("0000001"), ...; no real account data.
Each search examines exactly [0, candidate_count) in benchmark mode.
Speedup uses the median external process wall time, NOT CUDA kernel-only time.
The CPU binary must support --targets-file when --targets includes 4 or 16.
Only Python standard library is required.
"""

import argparse
import csv
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import random
import re
import socket
import statistics
import subprocess
import sys
import time

FIELDS = [
    "candidate_count", "target_count", "implementation", "threads_requested",
    "threads_used", "cuda_block", "repeat", "hashes_computed", "found_targets",
    "process_wall_seconds", "search_api_seconds", "cuda_kernel_seconds",
    "process_hashes_per_sec", "search_hashes_per_sec", "kernel_hashes_per_sec",
]
SUM_FIELDS = [
    "candidate_count", "target_count", "implementation", "threads_requested",
    "n_repeats", "median_process_wall_seconds", "min_process_wall_seconds",
    "max_process_wall_seconds", "median_search_api_seconds",
    "median_cuda_kernel_seconds", "process_throughput_mhash_s",
    "search_throughput_mhash_s", "kernel_throughput_mhash_s",
    "speedup_vs_serial_process", "speedup_vs_serial_search_api",
]


def field(text, name):
    found = re.search(r"^\s*" + re.escape(name) + r"\s*:\s*(\S+)", text, re.MULTILINE)
    if not found:
        raise ValueError(f"Cannot parse {name!r} from program output:\n{text}")
    return found.group(1)


def run_checked(cmd, env):
    start = time.perf_counter()
    proc = subprocess.run(cmd, env=env, text=True, capture_output=True, check=False)
    elapsed = time.perf_counter() - start
    if proc.returncode != 0:
        raise RuntimeError(
            f"Command failed with exit code {proc.returncode}: {' '.join(cmd)}\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return proc.stdout, elapsed


def run_case(args, impl, n, m, rep, targets_file, hex_digests):
    base = ["--length", "7", "--charset", "digits", "--start", "0",
            "--count", str(n), "--mode", "benchmark"]
    env = os.environ.copy()
    env.update(OMP_DYNAMIC="FALSE", OMP_PROC_BIND="close", OMP_PLACES="cores")

    if impl == "cuda-direct":
        cmd = [str(args.cuda_program), *base, "--block", str(args.cuda_block),
               "--chunk", str(args.chunk), "--max-blocks", str(args.max_blocks)]
        for digest in hex_digests[:m]:
            cmd.extend(["--target", digest])
        req_threads = ""
    elif impl == "serial":
        cmd = [str(args.cpu_program), *base, "--impl", "serial"]
        cmd += (["--target", hex_digests[0]] if m == 1
                else ["--targets-file", str(targets_file)])
        req_threads = 1
    else:
        req_threads = int(impl.split("-")[-1])
        env["OMP_NUM_THREADS"] = str(req_threads)
        cmd = [str(args.cpu_program), *base, "--impl", "openmp",
               "--threads", str(req_threads)]
        cmd += (["--target", hex_digests[0]] if m == 1
                else ["--targets-file", str(targets_file)])

    output, process_wall = run_checked(cmd, env)
    computed = int(field(output, "Hashes Computed"))
    if computed != n:
        raise AssertionError(f"{impl} computed {computed} rather than {n} MD5 hashes")

    if impl == "cuda-direct":
        found_count = int(field(output, "Found Targets"))
        api_seconds = float(field(output, "Total Wall Time"))
        kernel_seconds = float(field(output, "Kernel Time"))
        found_indices = [int(x) for x in re.findall(
            r"^\s*Target\s+\d+\s+\([^\n]*\):\s+FOUND\s+password=\S+\s+index=(\d+)\s*$",
            output, re.MULTILINE,
        )]
        used_threads = ""
    else:
        found_indices = [int(x) for x in re.findall(
            r"^\s*Found Index\s*:\s*(\d+)\s*$", output, re.MULTILINE,
        )]
        found_count = len(found_indices)
        api_seconds = float(field(output, "Elapsed Time"))
        kernel_seconds = ""
        used_threads = int(field(output, "Threads"))
        if used_threads != req_threads:
            raise AssertionError(f"{impl} requested {req_threads} threads but used {used_threads}")

    expected = list(range(m))
    if found_count != m or found_indices != expected:
        raise AssertionError(
            f"{impl}: expected indexes {expected}, got {found_indices}, "
            f"found={found_count}\n{output}"
        )
    if process_wall <= 0 or api_seconds <= 0 or (kernel_seconds != "" and kernel_seconds <= 0):
        raise AssertionError("Invalid nonpositive timing encountered")

    return {
        "candidate_count": n, "target_count": m, "implementation": impl,
        "threads_requested": req_threads, "threads_used": used_threads,
        "cuda_block": args.cuda_block if impl == "cuda-direct" else "",
        "repeat": rep, "hashes_computed": computed, "found_targets": found_count,
        "process_wall_seconds": process_wall, "search_api_seconds": api_seconds,
        "cuda_kernel_seconds": kernel_seconds,
        "process_hashes_per_sec": n / process_wall,
        "search_hashes_per_sec": n / api_seconds,
        "kernel_hashes_per_sec": (n / kernel_seconds) if kernel_seconds != "" else "",
    }


def write_summary(rows, output):
    buckets = {}
    for row in rows:
        key = (int(row["candidate_count"]), int(row["target_count"]), row["implementation"])
        buckets.setdefault(key, []).append(row)

    serial_baselines = {}
    for (n, m, impl), data in buckets.items():
        if impl == "serial":
            serial_baselines[n, m] = (
                statistics.median(float(x["process_wall_seconds"]) for x in data),
                statistics.median(float(x["search_api_seconds"]) for x in data),
            )

    summaries = []
    for (n, m, impl), data in sorted(buckets.items()):
        process_times = [float(x["process_wall_seconds"]) for x in data]
        api_times = [float(x["search_api_seconds"]) for x in data]
        kernel_times = [float(x["cuda_kernel_seconds"]) for x in data
                        if x["cuda_kernel_seconds"] != ""]
        med_process = statistics.median(process_times)
        med_api = statistics.median(api_times)
        med_kernel = statistics.median(kernel_times) if kernel_times else ""
        serial_process, serial_api = serial_baselines[n, m]
        summaries.append({
            "candidate_count": n, "target_count": m, "implementation": impl,
            "threads_requested": data[0]["threads_requested"],
            "n_repeats": len(data),
            "median_process_wall_seconds": med_process,
            "min_process_wall_seconds": min(process_times),
            "max_process_wall_seconds": max(process_times),
            "median_search_api_seconds": med_api,
            "median_cuda_kernel_seconds": med_kernel,
            "process_throughput_mhash_s": n / med_process / 1e6,
            "search_throughput_mhash_s": n / med_api / 1e6,
            "kernel_throughput_mhash_s": (n / med_kernel / 1e6) if med_kernel != "" else "",
            "speedup_vs_serial_process": serial_process / med_process,
            "speedup_vs_serial_search_api": serial_api / med_api,
        })

    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=SUM_FIELDS)
        writer.writeheader()
        writer.writerows(summaries)

    print("\nMedian process-wall speedup (Serial=1.00), same node and identical workload:", flush=True)
    for n in sorted({x["candidate_count"] for x in summaries}):
        for m in sorted({x["target_count"] for x in summaries}):
            matched = [x for x in summaries if x["candidate_count"] == n and x["target_count"] == m]
            print(f"N={n:>9}, targets={m:>2}: " + ", ".join(
                f"{x['implementation']}={x['speedup_vs_serial_process']:.2f}x" for x in matched
            ), flush=True)
    print(f"Summary saved: {output}", flush=True)


def get_metadata(args):
    def safe_output(cmd):
        try:
            return subprocess.run(cmd, capture_output=True, text=True, timeout=8).stdout.strip()
        except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
            return "unavailable"

    try:
        affinity = sorted(os.sched_getaffinity(0))
    except AttributeError:
        affinity = []

    return {
        "datetime_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "hostname": socket.gethostname(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID", "not in Slurm"),
        "slurm_cpus_per_task": os.environ.get("SLURM_CPUS_PER_TASK", "unspecified"),
        "allowed_cpu_ids": affinity,
        "gpu_name": safe_output(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"]),
        "git_commit": safe_output(["git", "rev-parse", "HEAD"]),
        "benchmark_args": vars(args) | {"cpu_program": str(args.cpu_program),
                                         "cuda_program": str(args.cuda_program),
                                         "output": str(args.output)},
        "target_generation": "MD5 of zero-padded 7-digit decimal strings, starting 0000000",
        "timing": "Process wall from Python perf_counter around subprocess.run; API wall from each CLI; kernel wall CUDA events only",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu-program", type=Path, default=Path("./build/md5_search"))
    parser.add_argument("--cuda-program", type=Path, default=Path("./build/md5_multi_cuda"))
    parser.add_argument("--output", type=Path, default=Path("results/fair_cpu_gpu.csv"))
    parser.add_argument("--counts", type=int, nargs="+", default=[100_000, 1_000_000, 10_000_000])
    parser.add_argument("--targets", type=int, nargs="+", default=[1, 4, 16])
    parser.add_argument("--omp-threads", type=int, nargs="+", default=[1, 2, 4])
    parser.add_argument("--cuda-block", type=int, default=128)
    parser.add_argument("--chunk", type=int, default=1 << 20)
    parser.add_argument("--max-blocks", type=int, default=4096)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--seed", type=int, default=759)
    parser.add_argument("--cpu-only", action="store_true", help="Test CPU/OpenMP without a GPU")
    parser.add_argument("--force", action="store_true", help="Overwrite an existing output CSV")
    args = parser.parse_args()

    if not args.counts or min(args.counts) < 1 or max(args.counts) > 10_000_000:
        parser.error("For digits/length=7, --counts must be in 1..10000000")
    if not args.targets or min(args.targets) < 1 or max(args.targets) > min(args.counts):
        parser.error("Target counts must be positive and <= smallest candidate count")
    if (not args.omp_threads or min(args.omp_threads) < 1 or
            args.repeats < 1 or args.warmups < 0 or args.cuda_block < 1 or
            args.chunk < 1 or args.max_blocks < 1):
        parser.error("Invalid threads/repeats/warmups/CUDA configuration")
    if not args.cpu_program.is_file() or (not args.cpu_only and not args.cuda_program.is_file()):
        parser.error("Missing program binary: compile using Makefile.cuda_multi first")
    if args.output.exists() and not args.force:
        parser.error(f"Output already exists: {args.output}; use another --output or --force")

    if max(args.targets) > 1:
        help_text, _ = run_checked([str(args.cpu_program), "--help"], os.environ.copy())
        if "--targets-file" not in help_text:
            parser.error("Your CPU binary lacks --targets-file: update to team's multi-target CPU code and rebuild")

    allowed_cpus = None
    if hasattr(os, "sched_getaffinity"):
        allowed_cpus = len(os.sched_getaffinity(0))
        if max(args.omp_threads) > allowed_cpus:
            parser.error(f"Need {max(args.omp_threads)} CPU threads but affinity allows {allowed_cpus}")
    if args.cpu_only:
        print("CPU-only mode: CUDA omitted (for development tests)", flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    meta_path = args.output.with_name(args.output.stem + "_metadata.json")
    summary_path = args.output.with_name(args.output.stem + "_summary.csv")
    meta_path.write_text(json.dumps(get_metadata(args), indent=2) + "\n", encoding="utf-8")

    target_files = {}
    max_targets = max(args.targets)
    digests = [hashlib.md5(f"{i:07d}".encode("ascii")).hexdigest() for i in range(max_targets)]
    for m in args.targets:
        file_path = args.output.with_name(args.output.stem + f"_targets_{m}.txt")
        file_path.write_text("".join(f"{i} {digests[i]}\n" for i in range(m)), encoding="ascii")
        target_files[m] = file_path

    implementations = ["serial", *[f"openmp-{n}" for n in args.omp_threads]]
    if not args.cpu_only:
        implementations.append("cuda-direct")
    print(f"Running {len(args.counts)*len(args.targets)*len(implementations)*args.repeats} "
          f"timed trials with {allowed_cpus} available logical CPUs", flush=True)
    print(f"All runs use Benchmark mode, length=7, digits, start=0, "
          f"same synthetic targets; seed={args.seed}", flush=True)

    randomizer = random.Random(args.seed)
    for m in args.targets:
        for impl in implementations:
            for _ in range(args.warmups):
                run_case(args, impl, max(1000, m), m, -1, target_files[m], digests)
    print("Warmup checks passed", flush=True)

    rows = []
    with args.output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS)
        writer.writeheader()
        for n in args.counts:
            for m in args.targets:
                for rep in range(args.repeats):
                    order = implementations[:]
                    randomizer.shuffle(order)  # reduce time/order/temperature confounding
                    for impl in order:
                        row = run_case(args, impl, n, m, rep, target_files[m], digests)
                        writer.writerow(row)
                        file.flush()  # keep partial results if Slurm ends early
                        rows.append(row)
                        print(f"N={n:>9} targets={m:>2} {impl:>11} "
                              f"rep={rep+1} process={row['process_wall_seconds']:.6f}s "
                              f"search={row['search_api_seconds']:.6f}s", flush=True)

    write_summary(rows, summary_path)
    print(f"Raw records: {len(rows)}; saved: {args.output}", flush=True)
    print(f"Metadata: {meta_path}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        sys.exit(f"ERROR: {exc}")
