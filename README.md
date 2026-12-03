# pint-experiments

Python experiments for the AMCS 312 project: parallel-in-time (Parareal) seen as a trade between memory and time.

## Install

Mac:

I use conda for managing my enviroments:

```bash
conda create -n pint python=3.12 numpy scipy matplotlib psutil mpi4py mpich
```

Shaheen III:

```bash
module load cray-python
python -m venv /scratch/$USER/venvs/pint
source /scratch/$USER/venvs/pint/bin/activate
pip install numpy scipy matplotlib psutil
MPICC=cc pip install --no-binary=mpi4py mpi4py
```

## Run

Everything, quick sizes (a few minutes on a laptop):

```bash
scripts/run_mac.sh            
```

One experiment:

```bash
python -m experiments.e2_regimes
python -m experiments.e3_coarsening --full
mpiexec -n 4 python -m experiments.e4_scaling --regime wave
python -m experiments.e4_scaling --figure
```

On Shaheen, copy the folder to `/scratch/$USER/pint/pint-experiments`, then:

```bash
mkdir -p logs
sbatch scripts/shaheen_serial.slurm   # E1 to E3 with --full
sbatch scripts/shaheen_e4.slurm       # E4 with 1 to 128 ranks on one node
```

## Output

Each experiment writes a CSV and its figures to `results/<experiment>/`.

The results in this repo are the Shaheen III runs (`--full`). The console output of those runs is in `logs/`.

## Experiments

| | Question | Varied | Measured |
|---|---|---|---|
| E1 | How much memory does Parareal use, and how does it grow with N? | slices N | memory ledger vs traced allocations, per rank and total, largest problem on one Shaheen node |
| E2 | Do diffusion, advection and waves behave differently? | Courant or diffusion number of the coarse step | iterations K, contraction, speedup bound |
| E3 | Can a coarser grid make the memory grow slower than N? | coarsening factor c | K, error, memory breakdown |
| E4 | Measured efficiency against memory per core | ranks P | wall time, speedup, K, peak memory per rank |


## Some details

- Fine propagator: Crank-Nicolson, several steps per slice. Coarse: one backward Euler step per slice.
- E2 is 1D: K depends on the dimensionless numbers, not on the dimension. E1, E3, E4 are 2D, where the LU fill-in looks more like a real case.
- The speedup bound S = 1/((K+1) cG/cF + K/N) is not a measurement. It ignores communication. It matches how `parareal_mpi.py` and `ex_parareal.c` run (a global reduction ends each iteration). Only E4 measures real speedup.
- K by error needs the sequential solution, so only an experiment can compute it. It is reported next to K_inc, the increment test a real run uses.
- u0 is always stored exactly, also with lossy storage in E3.
- Lossy coarse storage in E3 uses the L2 projection, so that storing an already stored state does not change it. With full weighting it would be smoothed again at every store.
- E4 is parallel in time only. Space-time parallelism is explored in other project using petsc.
