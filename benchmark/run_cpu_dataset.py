#!/usr/bin/env python3
import argparse
import csv
import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import random
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "data"))
from generate_targets import CHARSETS, password_at


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_dataset(directory):
    config = json.loads((directory / "config.json").read_text())
    if config["format_version"] != 1 or config["charset"] != CHARSETS[config["charset_name"]]:
        raise ValueError("Unsupported dataset format or charset order")
    for name in ["expected.csv"] + [f"targets_{n}.txt" for n in config["target_counts"]]:
        if file_hash(directory / name) != config["sha256"][name]:
            raise ValueError(f"Dataset checksum mismatch: {name}")
    with (directory / "expected.csv").open(newline="") as file:
        answers = list(csv.DictReader(file))
    if len(answers) != max(config["target_counts"]):
        raise ValueError("Answer count does not match config")
    start = config["start_index"]
    end = start + config["candidate_count"]
    for position, row in enumerate(answers):
        index = int(row["candidate_index"])
        if int(row["target_id"]) != position or not start <= index < end:
            raise ValueError("Invalid answer ID or candidate index")
        password = password_at(index, config["charset"], config["password_length"])
        if password != row["password"] or hashlib.md5(password.encode("ascii")).hexdigest() != row["md5"]:
            raise ValueError("Answer password, index and digest disagree")
    for size in config["target_counts"]:
        pairs = [line.split() for line in (directory / f"targets_{size}.txt").read_text().splitlines()]
        if pairs != [[row["target_id"], row["md5"]] for row in answers[:size]]:
            raise ValueError("Target files must be prefixes of the answer list")
    return config, answers


def run_once(binary, directory, config, answers, api, size, implementation, threads, mode, timeout):
    command = [str(binary), "--impl", implementation, "--mode", mode,
               "--length", str(config["password_length"]), "--charset", config["charset_name"],
               "--start", str(config["start_index"]), "--count", str(config["candidate_count"]),
               "--threads", str(threads)]
    if api == "single":
        command += ["--target", answers[0]["md5"]]
    else:
        command += ["--targets-file", str(directory / f"targets_{size}.txt")]
    env = dict(os.environ, OMP_DYNAMIC="FALSE")
    completed = subprocess.run(command, text=True, capture_output=True, timeout=timeout, env=env)
    if completed.returncode != 0:
        raise ValueError(f"Search failed: {completed.stderr or completed.stdout}")
    fields, results = {}, {}
    target_id = 0
    for line in completed.stdout.splitlines():
        if ":" not in line:
            continue
        key, value = (part.strip() for part in line.split(":", 1))
        if key == "Target ID":
            target_id = int(value)
        if key in ("Result", "Password", "Found Index"):
            results.setdefault(target_id, {})[key] = value
        else:
            fields[key] = value
    if set(results) != set(range(size)):
        raise ValueError("Missing or unexpected result IDs")
    for row in answers[:size]:
        result = results[int(row["target_id"])]
        if (result["Result"] != "FOUND" or result["Password"] != row["password"] or
                int(result["Found Index"]) != int(row["candidate_index"])):
            raise ValueError(f"Wrong search result for target {row['target_id']}")
    hashes = int(fields["Hashes Computed"])
    seconds = float(fields["Elapsed Time"].split()[0])
    actual_threads = int(fields["Threads"])
    if actual_threads != threads or not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("Unexpected thread count or invalid timing")
    if mode == "benchmark":
        valid_count = hashes == config["candidate_count"]
    elif threads == 1:
        valid_count = hashes == max(int(row["candidate_index"]) for row in answers[:size]) - config["start_index"] + 1
    else:
        valid_count = size <= hashes <= config["candidate_count"]
    if not valid_count:
        raise ValueError("Incorrect actual hash count")
    return hashes, seconds, actual_threads


def main():
    parser = argparse.ArgumentParser(description="Validate CPU results and collect matched-workload timings.")
    parser.add_argument("--dataset", type=Path, default=ROOT / "data/shared")
    parser.add_argument("--binary", type=Path, default=ROOT / "build/md5_search")
    parser.add_argument("--threads", nargs="+", type=int, default=[1, 2, 4, 8])
    parser.add_argument("--modes", nargs="+", choices=["benchmark", "recovery"], default=["benchmark"])
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--timeout", type=float, default=120)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        if args.repeats < 1 or args.warmups < 0 or args.timeout <= 0 or min(args.threads) < 1:
            raise ValueError("Invalid repeat, warmup, timeout or thread count")
        allocated = os.environ.get("SLURM_CPUS_PER_TASK")
        if allocated and max(args.threads) > int(allocated):
            raise ValueError("Requested threads exceed the Slurm CPU allocation")
        directory, binary = args.dataset.resolve(), args.binary.resolve()
        config, answers = load_dataset(directory)
        jobs = []
        cases = [("multi", size) for size in config["target_counts"]]
        if 1 in config["target_counts"]:
            cases.insert(0, ("single", 1))
        for api, size in cases:
            for implementation, threads in [("serial", 1)] + [("openmp", p) for p in sorted(set(args.threads))]:
                for mode in args.modes:
                    jobs.append((api, size, implementation, threads, mode))
        stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        output = args.output or ROOT / "results" / f"cpu_dataset_{stamp}.csv"
        output.parent.mkdir(parents=True, exist_ok=True)
        if output.exists():
            raise ValueError("Output exists; choose a new CSV filename")
        revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True).strip())
        cpu = platform.processor()
        if not cpu and Path("/proc/cpuinfo").exists():
            for line in Path("/proc/cpuinfo").read_text().splitlines():
                if line.startswith("model name"):
                    cpu = line.split(":", 1)[1].strip()
                    break
        metadata = {"commit": revision, "binary_sha256": file_hash(binary),
                    "config_sha256": file_hash(directory / "config.json"),
                    "working_tree_dirty": dirty, "node": platform.node(), "cpu": cpu,
                    "password_length": config["password_length"], "charset": config["charset_name"],
                    "start_index": config["start_index"], "candidate_count": config["candidate_count"]}
        columns = list(metadata) + ["api", "target_count", "implementation", "threads", "mode",
                                    "repeat", "hashes_computed", "elapsed_seconds", "hashes_per_second"]
        rng = random.Random(config["seed"])
        with output.open("x", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=columns)
            writer.writeheader()
            for repeat in range(-args.warmups, args.repeats):
                order = jobs.copy()
                rng.shuffle(order)
                for api, size, implementation, threads, mode in order:
                    hashes, seconds, used = run_once(binary, directory, config, answers, api, size,
                                                    implementation, threads, mode, args.timeout)
                    if repeat >= 0:
                        writer.writerow(dict(metadata, api=api, target_count=size, implementation=implementation,
                                             threads=used, mode=mode, repeat=repeat + 1, hashes_computed=hashes,
                                             elapsed_seconds=seconds, hashes_per_second=hashes / seconds))
                        file.flush()
        print(f"Validated {len(jobs) * args.repeats} measured runs; CSV: {output}")
    except (ValueError, OSError, KeyError, subprocess.SubprocessError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
