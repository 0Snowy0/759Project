#!/usr/bin/env zsh
# Submit from the repository root: sbatch tests/run_cuda_shared_bench.sh
#SBATCH --partition=instruction
#SBATCH --time=0-00:20:00
#SBATCH --job-name=cuda_shared
#SBATCH --output=cuda_shared-%j.out
#SBATCH --error=cuda_shared-%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=1

set -eu
set -o pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"

module load nvidia/cuda/12.5.0
module load gcc/12.2.0

GPU_SEARCH_CXX="$(command -v g++)"
"$GPU_SEARCH_CXX" --version
nvidia-smi --query-gpu=name,compute_cap --format=csv

# Match the first CUDA-visible device's compute capability, e.g. 8.9 -> sm_89.
# This avoids assuming every instruction-partition GPU is Ada.
CUDA_BENCH_GPU="${CUDA_VISIBLE_DEVICES:-0}"
CUDA_BENCH_GPU="${CUDA_BENCH_GPU%%,*}"
CUDA_BENCH_CAP="$(nvidia-smi -i "$CUDA_BENCH_GPU" --query-gpu=compute_cap --format=csv,noheader | tr -d '[:space:].')"
[[ "$CUDA_BENCH_CAP" == <-> ]] || { print -u2 "Cannot determine GPU compute capability"; exit 1; }
export CUDA_BENCH_NVCCFLAGS="-Iinclude -Isrc -O3 -std=c++17 -arch=sm_${CUDA_BENCH_CAP} -ccbin=$GPU_SEARCH_CXX"

# Rebuild with one host compiler, then verify the integrated Direct/Bloom paths.
make -B -f Makefile.cuda_multi cuda_multi test_cuda_multi \
    CXX="$GPU_SEARCH_CXX" NVCCFLAGS="$CUDA_BENCH_NVCCFLAGS"

python3 -u benchmarks/run_cuda_shared_bench.py "$@"
