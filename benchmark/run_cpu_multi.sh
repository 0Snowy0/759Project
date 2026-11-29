#!/usr/bin/env bash
# Submit from the repository root with the same options as md5_search.
# Example: sbatch benchmark/run_cpu_multi.sh --targets-file targets.txt --length 3
#SBATCH -p instruction
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH -c 8
#SBATCH -t 0-00:10:00
#SBATCH -J cpu_multi
#SBATCH -o cpu_multi-%j.out
#SBATCH -e cpu_multi-%j.err

set -euo pipefail
if [[ $# -eq 0 ]]; then
    echo "Usage: sbatch benchmark/run_cpu_multi.sh --targets-file PATH [search options]" >&2
    exit 1
fi
cd "${SLURM_SUBMIT_DIR:?Submit this script with sbatch from the repository root}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export OMP_DYNAMIC=FALSE
make -j"$OMP_NUM_THREADS"

for implementation in serial openmp; do
    status=0
    ./build/md5_search "$@" --impl "$implementation" --mode benchmark \
        --threads "$OMP_NUM_THREADS" || status=$?
    # NOT FOUND (2) is a valid search result; still run the other implementation.
    if [[ $status -ne 0 && $status -ne 2 ]]; then exit "$status"; fi
done
exit "$status"
