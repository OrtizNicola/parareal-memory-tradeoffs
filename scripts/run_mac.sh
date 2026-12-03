#!/usr/bin/env bash
# Usage: scripts/run_mac.sh [--full]      MAX_P=8 scripts/run_mac.sh
set -euo pipefail
cd "$(dirname "$0")/.."

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
MODE=${1:-}
DEFAULT_P=$(sysctl -n hw.perflevel0.physicalcpu 2>/dev/null || nproc)
MAX_P=${MAX_P:-$DEFAULT_P}
PY=${PYTHON:-python3}

for e in e1_memory e2_regimes e3_coarsening; do
    $PY -m experiments.$e $MODE
done

if $PY -c "import mpi4py" 2>/dev/null; then
    E4_ARGS=""
    [ "$MODE" = "--full" ] && E4_ARGS="--n 256 --total-steps 1024"
    for regime in heat advection wave; do
        P=1
        while [ "$P" -le "$MAX_P" ]; do
            mpiexec -n "$P" $PY -m experiments.e4_scaling --regime "$regime" $E4_ARGS
            P=$((P * 2))
        done
    done
    $PY -m experiments.e4_scaling --figure
else
    echo "mpi4py not found: skipping E4 (pip install mpi4py mpich)"
fi
