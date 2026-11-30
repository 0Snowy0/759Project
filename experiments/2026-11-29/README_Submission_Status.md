# ECE 759 — Verified Results Package

Date: November 29, 2026

## Deliverables

- `ECE759_Final_Presentation_Extended.pptx`: 10-slide presentation preserving the official six content themes while giving the results more space. Speaker notes are embedded.
- `ECE759_Official_6_Slide_Presentation.pptx`: compact version that keeps the exact original six-slide sequence.
- `ECE759_Final_Presentation_Extended.pdf`: PDF preview of extended slides.
- `ECE759_Final_Report_Draft.docx` and `.pdf`: an 11-page English report. **DRAFT:** it documents verified CPU/OpenMP/CUDA Direct results but not any Bloom-vs-Direct experimental results.
- `figures/F01…F09.png`: nine validated charts based on actual experimental data, not illustrative values.
- `figures/fair_configuration_summary.csv` and `cuda_configuration_summary.csv`: grouped median results.
- `figures/validation.json`: verified record counts and consistency checks.
- `data/`: original raw CSVs, source summary and metadata.
- `scripts/analyze_and_plot.py`: regenerates all charts and summary CSVs from the original measured inputs.
- `notes/Presentation_Speaker_Notes_EN_CN.md`: English speaking script and Chinese explanation with possible questions.

## Measurements

- Fair test: 225 measured runs, 45 configurations × 5 repeats; job ID 133584; process-level timing measured around subprocess.run; identical seven-digit numeric candidate ranges for all backends; fixed synthetic MD5 targets and benchmark mode.
- GPU-only test: 81 measured runs, 27 configurations × 3 repeats; GPU kernel timing and API wall timing.
- All 306 recorded experiments satisfy hashes_computed == candidate_count and found_targets == target_count.
- Serial/OpenMP speedup and CUDA end-to-end speedup are calculated using the same **process-wall time** scope, not CUDA kernel time.
- The GPU-only kernel-throughput analysis must not be combined as a process-level speedup denominator.
- CPU allocation in fair run was four *logical* CPU IDs `[0, 1, 48, 49]`; do not call these four independently verified physical cores.

## Key figures

- At N=10 million / 1 target, fair median process times: Serial 1.470717 s, OpenMP-4 0.448501 s, CUDA Direct 0.291645 s.
- Fair CUDA speedup over Serial: 5.042838× (N=10 million / 1 target); OpenMP-4: 3.279184×.
- CUDA was slower at N=100,000: 0.071444× over Serial, end-to-end.
- In GPU-only tuning, N=10 million / 1 target / 128 threads/block gave median kernel throughput 3.630597 billion hashes/s. N=10 million / 16 targets / 128 gave 3.397921 billion hashes/s (6.4% lower).

## Required follow-up before *final* report submission on December 7

1. **Bloom integration:** run a CUDA Bloom filter lookup followed by exact 16-byte digest comparison. Code/test status should be verified on Euler; do not infer completion from a standalone Bloom test file.
2. **Matched Direct vs Bloom benchmark:** use the same start/count, charset, candidate length, target arrays, block size, chunk size, GPU, repeat count and timing scope; record Bloom false positive counts and memory size.
3. **Rebuild this report:** insert verified Bloom data and a fair Direct-vs-Bloom comparison. Clearly distinguish kernel time from process time.
4. **Prepare submission:** review team author names and division of work, validate the code repository/commits, confirm actual slide time limit, freeze code by 12/7 as required, and follow the course's collaboration and AI-use rules.

Course sources: ECE 759 Final Project Kick-off (presentation dates include Dec 4, final report due Dec 7); ECE 759 Proposal Feedback (team advised to add Bloom multi-target extension); official six-slide presentation template.

## Reproduce plots

```
python3 scripts/analyze_and_plot.py \
  --fair data/fair_cpu_gpu_133584.csv \
  --summary data/fair_cpu_gpu_133584_summary.csv \
  --cuda data/cuda_multi_direct.csv \
  --out figures
```

Dependencies: Python 3, numpy, pandas, matplotlib.

The `create_slides.py` and `create_report.py` scripts require the PPTX template and source measurement files at their original `/mnt/data` locations, and can be adapted if moved elsewhere. The plot script above has no such hard-coded paths.
