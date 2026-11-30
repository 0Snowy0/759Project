#!/usr/bin/env zsh
# Submit on Euler from the repository root:
#   sbatch tests/run_cuda_multi_test.sh
#SBATCH -p instruction
#SBATCH -t 0-00:10:00
#SBATCH -J cuda_multi_test
#SBATCH -o cuda_multi_test-%j.out
#SBATCH -e cuda_multi_test-%j.err
#SBATCH --gres=gpu:1
#SBATCH -c 1

set -e
set -o pipefail
cd "$SLURM_SUBMIT_DIR"

module load nvidia/cuda/12.5.0
module load gcc/12.2.0

GPU_SEARCH_CXX="$(command -v g++)"
"$GPU_SEARCH_CXX" --version
nvidia-smi --query-gpu=name,compute_cap --format=csv

# Rebuild with one host compiler, then run module and full-search tests.
make -B -f Makefile.cuda_multi \
    test_gpu_keyspace test_cuda_bloom test_cuda_multi cuda_multi \
    CXX="$GPU_SEARCH_CXX" \
    NVCCFLAGS="-Iinclude -Isrc -O3 -std=c++17 -arch=sm_89 -ccbin=$GPU_SEARCH_CXX"

# Both targets lie inside the same 17-candidate search interval.
for implementation in direct bloom; do
    ./build/md5_multi_cuda --impl "$implementation" \
        --length 3 --charset lowercase --start 20 --count 17 \
        --target 900150983cd24fb0d6963f7d28e17f72 \
        --target 4911e516e5aa21d327512e0c8b197616 \
        --mode benchmark --block 128 --chunk 7
done
