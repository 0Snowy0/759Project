# Verified ECE 759 results — November 29, 2026

Project: Parallel MD5 Password Search by OpenMP and CUDA.

**Status:** CUDA Direct and CPU/OpenMP comparisons are verified on the reported hardware. The Final Report and slides are drafts; Bloom-filter comparison measurements have not been supplied and are not claimed here.

## Source measurements

- `data/cuda_multi_direct.csv`: 81 measured GPU-only trials; 27 configurations, 3 repeats each.
- `data/fair_cpu_gpu_133584.csv`: 225 measured CPU/OpenMP/CUDA trials; 45 configurations, 5 repeats each.
- `data/fair_cpu_gpu_133584_summary.csv`: speedups based on medians of **external process-wall timings**, not kernel-only timings.
- `data/fair_cpu_gpu_133584_metadata.json`: Slurm job 133584 on euler01.engr.wisc.edu; AMD EPYC 9254; 4 allocated logical CPUs; NVIDIA RTX 4000 Ada Generation; code commit fb1d36440bf6a1ae74a02dc72accfda242e053a5.

All benchmarks use synthetic MD5 targets. The CUDA tuning results and fair process-wall experiment differ in timer scope and must not be conflated.

## Main measured result

For 10,000,000 candidates and one target: median process-wall time Serial CPU 1.470717 s; OpenMP (4 threads) 0.448501 s; CUDA Direct 0.291645 s, i.e. speedups of 3.28x and 5.04x relative to Serial, respectively.

## Graph generation

The chart generation code under `scripts/analyze_and_plot.py` uses numpy, pandas, matplotlib. From repository root:

```bash
python3 experiments/2026-11-29/scripts/analyze_and_plot.py \
    --fair experiments/2026-11-29/data/fair_cpu_gpu_133584.csv \
    --summary experiments/2026-11-29/data/fair_cpu_gpu_133584_summary.csv \
    --cuda experiments/2026-11-29/data/cuda_multi_direct.csv \
    --out experiments/2026-11-29/figures
```

Check chart output or Python dependency availability before committing regenerated figures.

## Source code and submission materials

- `benchmarks/run_fair_cpu_gpu_bench.py` and `tests/run_fair_cpu_gpu_bench.sh` are the reproducible benchmarking driver and Slurm script.
- `figures/F01..F09.png` are measured-result visualizations.
- `../../deliverables/drafts/` contains the slide decks and report drafts; review names, author contributions and Bloom results before final submission.
- Original standalone CUDA Direct code and unit tests are already tracked in the repository `main` branch.

This patch introduces new file paths only and deliberately does not overwrite existing code or the project's `.gitignore`. Project root `results/` remains ignored; verified archival data are under `experiments/`.
