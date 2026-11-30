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

module load gcc/13.2.0
module load nvidia/cuda/12.5.0

g++ --version

make -B -f Makefile.cuda_multi test_gpu_keyspace test_cuda_multi
make -f Makefile.cuda_multi cuda_multi
./build/md5_multi_cuda --length 3 --charset lowercase --start 20 --count 17 \
    --target 900150983cd24fb0d6963f7d28e17f72 \
    --mode benchmark --block 128 --chunk 7
