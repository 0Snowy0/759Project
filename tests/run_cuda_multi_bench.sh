#!/bin/bash
#SBATCH -p instruction
#SBATCH -t 00:20:00
#SBATCH --gres=gpu:1
#SBATCH -c 2
#SBATCH -J cuda_bench
#SBATCH -o cuda_bench-%j.out
#SBATCH -e cuda_bench-%j.err

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"

module load gcc/13.2.0
module load nvidia/cuda/12.5.0

echo "=== GPU Information ==="
nvidia-smi --query-gpu=name,compute_cap,driver_version --format=csv

echo "=== Build CUDA Direct ==="
make -f Makefile.cuda_multi cuda_multi

echo "=== Run Benchmarks ==="
mkdir -p results

python3 benchmarks/run_cuda_multi_bench.py \
  --output results/cuda_multi_direct.csv \
  --counts 100000 1000000 10000000 \
  --targets 1 4 16 \
  --blocks 128 256 512 \
  --repeats 3

echo "=== Benchmark Complete ==="
