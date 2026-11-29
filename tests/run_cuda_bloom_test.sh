#!/usr/bin/env zsh
#SBATCH --partition=instruction
#SBATCH --time=0-00:10:00
#SBATCH --job-name=cuda_bloom_test
#SBATCH --output=cuda_bloom_test-%j.out
#SBATCH --error=cuda_bloom_test-%j.err
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=1

set -e
set -o pipefail

# Submit this script from the repository root.
cd "$SLURM_SUBMIT_DIR"
module load nvidia/cuda/12.5.0

nvidia-smi --query-gpu=name,compute_cap --format=csv
make test_cuda_bloom
