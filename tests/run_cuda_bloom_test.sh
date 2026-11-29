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
module load gcc/12.2.0

# Use the same compiler for CPU objects and CUDA host code.
BLOOM_CXX="$(command -v g++)"
"$BLOOM_CXX" --version
nvidia-smi --query-gpu=name,compute_cap --format=csv

make -B test_cuda_bloom \
    CXX="$BLOOM_CXX" \
    NVCCFLAGS="-Iinclude -Isrc -O3 -std=c++17 -arch=sm_89 -ccbin=$BLOOM_CXX"
