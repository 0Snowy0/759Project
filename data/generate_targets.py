#!/usr/bin/env python3
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path

CHARSETS = {
    "digits": "0123456789",
    "lowercase": "abcdefghijklmnopqrstuvwxyz",
    "alphanumeric": "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789",
}
DEFAULT_OUTPUT = Path(__file__).resolve().parent / "shared"


def password_at(index, charset, length):
    password = [charset[0]] * length
    for position in range(length - 1, -1, -1):
        index, digit = divmod(index, len(charset))
        password[position] = charset[digit]
    return "".join(password)


def generate(output, length, charset_name, start, count, seed, target_counts):
    charset = CHARSETS[charset_name]
    counts = sorted(set(target_counts))
    if not 1 <= length <= 7:
        raise ValueError("Length must be 1-7")
    total = len(charset) ** length
    if start < 0 or start > total or count <= 0 or count > total - start:
        raise ValueError("Invalid candidate range")
    if not counts or counts[0] < 1 or counts[-1] > min(count, 2**32):
        raise ValueError("Target counts must be positive and fit the candidate range and IDs")

    # SHA-256 sampling fixes the sequence independently of Python's RNG version.
    indices, seen = [], set()
    counter = 0
    limit = 2**64 - (2**64 % count)
    while len(indices) < counts[-1]:
        raw = hashlib.sha256(f"{seed}:{counter}".encode("ascii")).digest()
        counter += 1
        value = int.from_bytes(raw[:8], "big")
        if value >= limit:
            continue
        index = start + value % count
        if index not in seen:
            indices.append(index)
            seen.add(index)

    answers = []
    for target_id, index in enumerate(indices):
        password = password_at(index, charset, length)
        digest = hashlib.md5(password.encode("ascii")).hexdigest()
        answers.append((target_id, password, index, digest))
    if len({row[3] for row in answers}) != len(answers):
        raise ValueError("Duplicate MD5 digest in generated data; choose another seed")

    contents = {}
    for size in counts:
        contents[f"targets_{size}.txt"] = "".join(
            f"{row[0]} {row[3]}\n" for row in answers[:size])
    stream = io.StringIO(newline="")
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(["target_id", "password", "candidate_index", "md5"])
    writer.writerows(answers)
    contents["expected.csv"] = stream.getvalue()
    config = {
        "format_version": 1,
        "seed": seed,
        "index_sampling": "sha256(seed:counter), first 8 bytes big-endian, rejection sampling",
        "password_length": length,
        "charset_name": charset_name,
        "charset": charset,
        "start_index": start,
        "candidate_count": count,
        "target_counts": counts,
        "sha256": {name: hashlib.sha256(text.encode("ascii")).hexdigest()
                   for name, text in contents.items()},
    }
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    for name, text in contents.items():
        (output / name).write_bytes(text.encode("ascii"))
    (output / "config.json").write_bytes(
        (json.dumps(config, indent=2, sort_keys=True) + "\n").encode("ascii"))
    return config


def main():
    parser = argparse.ArgumentParser(description="Generate shared MD5 search inputs and answers.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--length", type=int, default=6)
    parser.add_argument("--charset", choices=CHARSETS, default="alphanumeric")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--count", type=int, default=1000000)
    parser.add_argument("--seed", type=int, default=759)
    parser.add_argument("--target-counts", nargs="+", type=int, default=[1, 16, 64, 256])
    args = parser.parse_args()
    try:
        generate(args.output, args.length, args.charset, args.start, args.count,
                 args.seed, args.target_counts)
    except (ValueError, OSError) as error:
        parser.exit(1, f"Error: {error}\n")
    print(f"Dataset written to {args.output}")


if __name__ == "__main__":
    main()
