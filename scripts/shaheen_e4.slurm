#!/bin/bash
#SBATCH --account=s10004
#SBATCH --job-name=pint_e4
#SBATCH --partition=workq
#SBATCH --nodes=1
#SBATCH --ntasks=192
#SBATCH --hint=nomultithread
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

cd /scratch/$USER/pint/pint-experiments
module load cray-python
source /scratch/$USER/venvs/pint/bin/activate
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

for regime in heat advection wave; do
for P in 1 2 4 8 16 32 64 128; do
    srun -n $P python -m experiments.e4_scaling --regime $regime --n 256 --total-steps 1024 \
        > logs/e4_${regime}_P${P}.txt 2>&1
done
done
python -m experiments.e4_scaling --figure
