#!/usr/bin/env python3
import csv
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "data"))
sys.path.insert(0, str(ROOT / "benchmark"))
from generate_targets import CHARSETS, generate
from run_cpu_dataset import load_dataset


class DatasetTests(unittest.TestCase):
    def setUp(self):
        (ROOT / "build").mkdir(exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(dir=ROOT / "build")
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name)

    def test_reproducible_and_checked_in_data(self):
        shared = ROOT / "data/shared"
        config, _ = load_dataset(shared)
        generate(self.directory, config["password_length"], config["charset_name"],
                 config["start_index"], config["candidate_count"], config["seed"], config["target_counts"])
        for name in ["config.json"] + list(config["sha256"]):
            self.assertEqual((self.directory / name).read_bytes(), (shared / name).read_bytes())
        _, answers = load_dataset(self.directory)
        self.assertEqual(len({row["candidate_index"] for row in answers}), 256)
        (self.directory / "targets_1.txt").write_text("0 wrong\n")
        with self.assertRaises(ValueError):
            load_dataset(self.directory)

    def test_charsets_lengths_and_large_indices(self):
        for name, charset in CHARSETS.items():
            for length in range(1, 8):
                total = len(charset) ** length
                count = min(1000, total - 1)
                generate(self.directory, length, name, total - count, count, 759, [1])
                _, answers = load_dataset(self.directory)
                self.assertEqual(len(answers[0]["password"]), length)
        for length, start, count, sizes in [(0, 0, 1000, [1]), (8, 0, 1000, [1]),
                                           (3, -1, 100, [1]), (3, 999, 2, [1]),
                                           (3, 0, 16, [256]), (3, 0, 100, [0])]:
            with self.assertRaises(ValueError):
                generate(self.directory, length, "digits", start, count, 759, sizes)

    def test_cpu_cli_integration(self):
        generate(self.directory, 4, "digits", 137, 4096, 759, [1, 16, 64, 256])
        output = self.directory / "timings.csv"
        command = [sys.executable, str(ROOT / "benchmark/run_cpu_dataset.py"),
                   "--dataset", str(self.directory), "--threads", "1", "2",
                   "--modes", "recovery", "benchmark", "--repeats", "1", "--warmups", "0",
                   "--output", str(output)]
        subprocess.run(command, cwd=ROOT, check=True, capture_output=True, text=True)
        with output.open(newline="") as file:
            rows = list(csv.DictReader(file))
        self.assertEqual(len(rows), 30)
        self.assertEqual({row["api"] for row in rows}, {"single", "multi"})
        self.assertEqual({int(row["target_count"]) for row in rows}, {1, 16, 64, 256})
        for row in rows:
            self.assertGreater(float(row["elapsed_seconds"]), 0)
            if row["mode"] == "benchmark":
                self.assertEqual(int(row["hashes_computed"]), 4096)
        # Existing CSV files must not be silently overwritten.
        result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(result.returncode, 1)


if __name__ == "__main__":
    unittest.main()
