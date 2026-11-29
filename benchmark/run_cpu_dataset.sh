#!/usr/bin/env bash
# Submit from the repository root: sbatch benchmark/run_cpu_dataset.sh
#SBATCH -p instruction
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH -c 8
#SBATCH -t 0-00:30:00
#SBATCH -J cpu_dataset
#SBATCH -o cpu_dataset-%j.out
#SBATCH -e cpu_dataset-%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root with sbatch}"
export OMP_DYNAMIC=FALSE
make -j"${SLURM_CPUS_PER_TASK:-8}"
python3 benchmark/run_cpu_dataset.py "$@"
