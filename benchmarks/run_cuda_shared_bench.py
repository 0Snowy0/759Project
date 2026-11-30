#!/usr/bin/env python3
"""Validate and benchmark CUDA Direct/Bloom using the team's shared dataset."""

import argparse
import csv
import datetime
import math
import os
from pathlib import Path
import platform
import random
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
# Reuse the existing checksum, charset, target-file and expected-answer checks.
sys.path.insert(0, str(ROOT / "benchmark"))
from run_cpu_dataset import file_hash, load_dataset


def command_text(command):
    try:
        return subprocess.check_output(
            command, cwd=ROOT, text=True, stderr=subprocess.DEVNULL,
            timeout=15).strip()
    except (OSError, subprocess.SubprocessError):
        return "unavailable"


def run_once(args, config, answers, targets, implementation, block):
    command = [str(args.program), "--impl", implementation,
               "--length", str(config["password_length"]),
               "--charset", config["charset_name"],
               "--start", str(config["start_index"]),
               "--count", str(config["candidate_count"]),
               "--mode", "benchmark", "--block", str(block),
               "--chunk", str(args.chunk), "--max-blocks", str(args.max_blocks)]
    # The current CUDA CLI assigns IDs in argument order. load_dataset verifies
    # that these shared files have consecutive IDs 0..size-1 in that order.
    for target_id, digest in targets:
        command += ["--target", digest]
    completed = subprocess.run(command, text=True, capture_output=True,
                               timeout=args.timeout)
    if completed.returncode != 0:
        raise ValueError(f"{implementation} failed ({completed.returncode}):\n"
                         f"{completed.stdout}\n{completed.stderr}")
    output = completed.stdout
    if f"CUDA MD5 Multi-target {implementation.title()}" not in output:
        raise ValueError("Unexpected implementation in CUDA output")

    def field(name):
        match = re.search(r"^" + re.escape(name) + r"\s*:\s*(\S+)", output, re.M)
        if not match:
            raise ValueError(f"Missing CUDA output field: {name}")
        return match.group(1)

    size = len(targets)
    expected_fields = {
        "Mode": "Benchmark", "Charset": config["charset_name"],
        "Password Length": config["password_length"],
        "Start Index": config["start_index"],
        "Candidate Count": config["candidate_count"], "Target Count": size,
        "Threads/Block": block, "Max Blocks": args.max_blocks,
        "Chunk Candidates": args.chunk, "Hashes Computed": config["candidate_count"],
        "Found Targets": size,
        "Chunks Launched": (config["candidate_count"] + args.chunk - 1) // args.chunk,
    }
    for name, expected in expected_fields.items():
        if field(name) != str(expected):
            raise ValueError(f"Unexpected {name}: {field(name)}; expected {expected}")
    matches = re.findall(
        r"^Target (\d+) \(([0-9a-f]{32})\): FOUND\s+password=(\S+) index=(\d+)\s*$",
        output, re.M)
    results = {int(target_id): (digest, password, int(index))
               for target_id, digest, password, index in matches}
    if len(matches) != size or set(results) != set(range(size)):
        raise ValueError("Missing, duplicate or unexpected target results")
    for answer in answers[:size]:
        expected = (answer["md5"], answer["password"], int(answer["candidate_index"]))
        if results[int(answer["target_id"])] != expected:
            raise ValueError(f"Wrong result for target {answer['target_id']}")
    wall = float(field("Total Wall Time"))
    kernel = float(field("Kernel Time"))
    if any(not math.isfinite(t) or t <= 0 for t in (wall, kernel)):
        raise ValueError("Invalid CUDA timing")
    count = config["candidate_count"]
    return dict(hashes_computed=count, found_targets=size,
                chunks_launched=int(field("Chunks Launched")),
                wall_seconds=wall, kernel_seconds=kernel,
                wall_hashes_per_sec=count / wall, kernel_hashes_per_sec=count / kernel)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=ROOT / "data/shared")
    parser.add_argument("--program", type=Path, default=ROOT / "build/md5_multi_cuda")
    parser.add_argument("--targets", type=int, nargs="+", help="Default: all dataset sizes")
    parser.add_argument("--blocks", type=int, nargs="+", default=[256])
    parser.add_argument("--chunk", type=int, default=1048576)
    parser.add_argument("--max-blocks", type=int, default=4096)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--timeout", type=float, default=120)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if (min(args.blocks + [args.chunk, args.max_blocks, args.repeats]) < 1
            or max(args.blocks) > 1024 or args.warmups < 0
            or not math.isfinite(args.timeout) or args.timeout <= 0):
        parser.error("Invalid block, chunk, max-blocks, warmup, repeat or timeout")
    args.dataset, args.program = args.dataset.resolve(), args.program.resolve()
    config, answers = load_dataset(args.dataset)
    sizes = sorted(set(args.targets if args.targets is not None else config["target_counts"]))
    if not sizes or not set(sizes).issubset(config["target_counts"]):
        parser.error("Every target count must exist in dataset config.json")
    target_lists = {
        size: [line.split() for line in (args.dataset / f"targets_{size}.txt").read_text().splitlines()]
        for size in sizes
    }
    metadata = dict(
        commit=command_text(["git", "rev-parse", "HEAD"]),
        working_tree_status=command_text(["git", "status", "--porcelain"]),
        binary_sha256=file_hash(args.program),
        config_sha256=file_hash(args.dataset / "config.json"),
        node=platform.node(),
        gpu_inventory=command_text(["nvidia-smi", "--query-gpu=name,uuid,compute_cap,driver_version",
                                    "--format=csv,noheader"]),
        cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES", "unset"),
        slurm_job_id=os.environ.get("SLURM_JOB_ID", "unset"),
        nvcc_flags=os.environ.get("CUDA_BENCH_NVCCFLAGS", "not_recorded"),
        password_length=config["password_length"], charset=config["charset_name"],
        start_index=config["start_index"], candidate_count=config["candidate_count"],
        mode="benchmark", chunk_candidates=args.chunk, max_blocks=args.max_blocks,
    )
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output = args.output or ROOT / "results" / f"cuda_shared_{stamp}.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    columns = list(metadata) + ["target_count", "target_file_sha256", "implementation",
        "threads_per_block", "repeat", "hashes_computed", "found_targets", "chunks_launched",
        "wall_seconds", "kernel_seconds", "wall_hashes_per_sec", "kernel_hashes_per_sec"]
    jobs = [(size, block, impl) for size in sizes for block in sorted(set(args.blocks))
            for impl in ("direct", "bloom")]
    target_hashes = {size: file_hash(args.dataset / f"targets_{size}.txt") for size in sizes}
    rng = random.Random(config["seed"])
    measured = 0
    # A fresh process is used for every run. Warmups help GPU clock/cache state;
    # they do NOT remove per-process CUDA setup from the reported wall time.
    with output.open("x", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        handle.flush()
        for repeat in range(-args.warmups, args.repeats):
            order = jobs.copy()
            rng.shuffle(order)
            for size, block, impl in order:
                timings = run_once(args, config, answers, target_lists[size], impl, block)
                phase = "warmup" if repeat < 0 else f"repeat={repeat + 1}"
                if repeat >= 0:
                    writer.writerow(dict(metadata, target_count=size,
                        target_file_sha256=target_hashes[size], implementation=impl,
                        threads_per_block=block, repeat=repeat + 1, **timings))
                    handle.flush()
                    measured += 1
                print(f"{phase}: {impl} targets={size} block={block} "
                      f"kernel={timings['kernel_seconds']:.9g}s "
                      f"wall={timings['wall_seconds']:.9g}s; results verified", flush=True)
    print(f"Validated {measured} measured runs; CSV: {output}")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, KeyError, subprocess.SubprocessError) as error:
        sys.exit(f"ERROR: {error}")
