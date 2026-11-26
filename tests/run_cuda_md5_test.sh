#!/usr/bin/env zsh
# Compiles and runs tests/test_cuda_md5.cu on a GPU compute node.
# Submit with: sbatch tests/run_cuda_md5_test.sh
# (Per course rules: do not `bash` this directly on the Euler login node -
# compiling there is fine, but running the resulting binary is not.)
#SBATCH -p instruction
#SBATCH -t 0-00:10:00
#SBATCH -J cuda_md5_test
#SBATCH -o cuda_md5_test-%j.out -e cuda_md5_test-%j.err
#SBATCH --gres=gpu:1 -c 1

# Module name varies by cluster - if this fails, run `module avail 2>&1 | grep -i cuda`
# on the login node to find the right one and update this line.
module load nvidia/cuda/12.5.0

make test_cuda_md5
