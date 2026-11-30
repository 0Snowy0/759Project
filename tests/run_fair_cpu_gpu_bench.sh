#!/bin/bash
#SBATCH -p instruction
#SBATCH -t 00:30:00
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=4G
#SBATCH -J fair_speedup
#SBATCH -o fair_speedup-%j.out
#SBATCH -e fair_speedup-%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$HOME/759Project}"

module load gcc/13.2.0
module load nvidia/cuda/12.5.0

printf '\n=== Compiler ===\n'
g++ --version | head -n 1
nvcc --version | tail -n 4
printf '\n=== Node / CPU / GPU ===\n'
hostname
lscpu | grep -E 'Model name:|CPU\(s\):|Thread\(s\) per core:|Core\(s\) per socket:' || true
nvidia-smi --query-gpu=name,compute_cap,driver_version --format=csv
printf '\n=== CPU allocation ===\n'
printf 'SLURM_CPUS_PER_TASK=%s\n' "${SLURM_CPUS_PER_TASK:-unset}"

# Rebuild CPU and CUDA with compatible GCC 13 for consistent compiler flags.
make -B -f Makefile.cuda_multi build/md5_search cuda_multi

# The latest team's CPU CLI supports --targets-file for multi-target benchmarks.
if ! ./build/md5_search --help | grep -q -- '--targets-file'; then
  echo 'ERROR: CPU binary has no --targets-file. Merge the current main branch first.' >&2
  exit 1
fi

mkdir -p results
python3 benchmarks/run_fair_cpu_gpu_bench.py \
  --output "results/fair_cpu_gpu_${SLURM_JOB_ID}.csv" \
  --counts 100000 1000000 10000000 \
  --targets 1 4 16 \
  --omp-threads 1 2 4 \
  --cuda-block 128 \
  --chunk 1048576 \
  --repeats 5 \
  --warmups 1

echo '=== FAIR SPEEDUP BENCHMARK COMPLETED ==='
