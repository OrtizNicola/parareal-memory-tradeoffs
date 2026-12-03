from time import perf_counter

import numpy as np
from mpi4py import MPI


def _apply(M, u):
    return u if M is None else M @ u


def parareal_mpi(comm, u0, fine, coarse, tol=1e-8, maxit=None, restrict=None, prolong=None):
    rank, size = comm.Get_rank(), comm.Get_size()
    maxit = size if maxit is None else maxit
    t = dict(fine=0.0, coarse=0.0, comm=0.0)
    request = None
    t_start = perf_counter()

    def receive():
        if rank == 0:
            return u0.copy()
        buf = np.empty_like(u0)
        t0 = perf_counter()
        comm.Recv(buf, source=rank - 1, tag=1)
        t["comm"] += perf_counter() - t0
        return buf

    def send(u):
        nonlocal request
        if rank == size - 1:
            return
        t0 = perf_counter()
        if request is not None:
            request.Wait()
        request = comm.Isend(u, dest=rank + 1, tag=1)
        t["comm"] += perf_counter() - t0

    def run_coarse(u):
        t0 = perf_counter()
        g = coarse(_apply(restrict, u))
        t["coarse"] += perf_counter() - t0
        return g

    u_in = receive()
    g_old = run_coarse(u_in)
    u_out = _apply(prolong, g_old)
    send(u_out.copy())
    k = 0
    while k < maxit:
        k += 1
        t0 = perf_counter()
        f = fine(u_in)
        t["fine"] += perf_counter() - t0
        u_in = receive()
        g = run_coarse(u_in)
        new = f + _apply(prolong, g - g_old)
        g_old = g
        send(new.copy())
        local = np.linalg.norm(new - u_out) / np.linalg.norm(new)
        u_out = new
        t0 = perf_counter()
        increment = comm.allreduce(local, op=MPI.MAX)
        t["comm"] += perf_counter() - t0
        if increment <= tol:
            break
    if request is not None:
        request.Wait()
    t["total"] = perf_counter() - t_start
    return u_out, k, t
