#!/usr/bin/env zsh
#SBATCH --partition=instruction
#SBATCH --time=0-00:20:00
#SBATCH --job-name=cuda_multi_bench
#SBATCH --output=cuda_multi_bench-%j.out
#SBATCH --error=cuda_multi_bench-%j.err
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=1

set -e
set -o pipefail
cd "$SLURM_SUBMIT_DIR"

module load nvidia/cuda/12.5.0
module load gcc/12.2.0

nvidia-smi --query-gpu=name,compute_cap --format=csv

python3 -u benchmarks/run_cuda_multi_bench.py \
    --counts 1000000 \
    --targets 1 16 64 256 1024 \
    --blocks 256 \
    --repeats 3 \
    --output results/cuda_multi_compare.csv
