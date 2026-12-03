import numpy as np
import scipy.sparse.linalg as spla

from .memory import parareal_footprint


class Exact:
    def pack(self, u):
        return u.copy()

    def unpack(self, s):
        return s

    def nbytes(self, size):
        return 8 * size


# stores C-points on a coarse grid as s = (P^T P)^{-1} P^T u and restores them as P s
class L2Projection:
    def __init__(self, P):
        self.P = P
        self.lu = spla.splu((P.T @ P).tocsc())

    def pack(self, u):
        return self.lu.solve(self.P.T @ u)

    def unpack(self, s):
        return self.P @ s

    def nbytes(self, size):
        return 8 * self.P.shape[1]


def _apply(M, u):
    return u if M is None else M @ u


def serial(u0, fine, N):
    states = [u0]
    for _ in range(N):
        states.append(fine(states[-1]))
    return states


def relative_error(states, reference):
    scale = max(np.linalg.norm(r) for r in reference)
    return max(np.linalg.norm(s - r) for s, r in zip(states, reference)) / scale


class Result:
    def __init__(self, **kw):
        self.__dict__.update(kw)

    @property
    def contraction(self):
        e = [x for x in self.errors if x > 1e-14]
        if len(e) < 2:
            return float("nan")
        return (e[-1] / e[0]) ** (1.0 / (len(e) - 1))


def _first_below(values, tol, offset):
    return next((i + offset for i, v in enumerate(values) if v <= tol), None)


def parareal(u0, fine, coarse, N, tol=1e-8, maxit=None, restrict=None, prolong=None,
             store=None, reference=None, criterion="error"):
    if criterion != "increment" and reference is None:
        raise ValueError(f"criterion '{criterion}' needs the reference solution")
    maxit = N if maxit is None else maxit
    store = store or Exact()
    u0 = u0.copy()
    U = [None]
    G = []
    u = u0
    for _ in range(N):
        g = coarse(_apply(restrict, u))
        G.append(g)
        U.append(store.pack(_apply(prolong, g)))
        u = store.unpack(U[-1])

    def state(n):
        return u0 if n == 0 else store.unpack(U[n])

    def unpacked():
        return [state(n) for n in range(N + 1)]

    errors = [relative_error(unpacked(), reference)] if reference is not None else []
    increments = []
    converged = False
    k = 0
    while k < maxit:
        k += 1
        Fv = [store.pack(fine(state(n))) for n in range(N)]
        u = u0
        increment = 0.0
        for n in range(N):
            g = coarse(_apply(restrict, u))
            new = store.unpack(Fv[n]) + _apply(prolong, g - G[n])
            G[n] = g
            old = state(n + 1)
            increment = max(increment, np.linalg.norm(new - old) / np.linalg.norm(new))
            U[n + 1] = store.pack(new)
            u = state(n + 1)
        increments.append(increment)
        if reference is not None:
            errors.append(relative_error(unpacked(), reference))
        error = errors[-1] if errors else 0.0
        done = {"error": error <= tol, "increment": increment <= tol, "both": max(error, increment) <= tol}
        if done[criterion]:
            converged = True
            break

    size = u0.size
    footprint = parareal_footprint(
        N,
        stored_bytes=store.nbytes(size),
        coarse_bytes=8 * G[0].size,
        full_bytes=8 * size,
        fine_op_bytes=fine.nbytes,
        coarse_op_bytes=coarse.nbytes,
    )
    return Result(
        iterations=k,
        converged=converged,
        K_error=_first_below(errors, tol, 0) if errors else None,
        K_increment=_first_below(increments, tol, 1),
        errors=errors,
        increments=increments,
        states=unpacked(),
        memory=footprint,
        cost_ratio=coarse.mean_time / fine.mean_time if fine.calls else float("nan"),
    )


def model_speedup(K, N, cost_ratio):
    return 1.0 / ((K + 1) * cost_ratio + K / N)
