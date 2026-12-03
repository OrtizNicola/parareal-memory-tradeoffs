#!/bin/bash
#SBATCH --account=s10004
#SBATCH --job-name=pint_serial
#SBATCH --partition=workq
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --hint=nomultithread
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

cd /scratch/$USER/pint/pint-experiments
module load cray-python
source /scratch/$USER/venvs/pint/bin/activate
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

for e in e1_memory e2_regimes e3_coarsening; do
    python -m experiments.$e --full > logs/${e}.txt 2>&1
done
