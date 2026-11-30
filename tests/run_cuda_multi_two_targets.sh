#!/bin/bash
#SBATCH -p instruction
#SBATCH -t 0-00:10:00
#SBATCH --gres=gpu:1
#SBATCH -c 1
#SBATCH -J multi_two
#SBATCH -o multi_two-%j.out
#SBATCH -e multi_two-%j.err

set -e
module load gcc/13.2.0
module load nvidia/cuda/12.5.0

./build/md5_multi_cuda \
  --charset digits \
  --length 7 \
  --start 0 \
  --count 2000000 \
  --target 29c3eea3f305d6b823f562ac4be35217 \
  --target fcea920f7412b5da7be0cf42b8c93759 \
  --block 256 \
  --mode benchmark
