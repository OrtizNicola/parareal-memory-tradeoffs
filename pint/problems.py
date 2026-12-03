import numpy as np
import scipy.sparse as sp

REGIMES = ("heat", "advection", "advection-centered", "wave")


def _identity(n):
    return sp.identity(n, format="csr")


def _second_difference(n):
    h = 1.0 / n
    D = sp.diags([np.ones(n - 1), -2.0 * np.ones(n), np.ones(n - 1)], [-1, 0, 1], format="lil")
    D[0, n - 1] = 1.0
    D[n - 1, 0] = 1.0
    return D.tocsr() / h**2


def _first_difference(n, scheme):
    h = 1.0 / n
    if scheme == "upwind":
        D = sp.diags([-np.ones(n - 1), np.ones(n)], [-1, 0], format="lil")
        D[0, n - 1] = -1.0
        return D.tocsr() / h
    D = sp.diags([-np.ones(n - 1), np.ones(n - 1)], [-1, 1], format="lil")
    D[0, n - 1] = -1.0
    D[n - 1, 0] = 1.0
    return D.tocsr() / (2.0 * h)


def lift(op, n, dim):
    if dim == 1:
        return op.tocsr()
    I = _identity(n)
    if dim == 2:
        return (sp.kron(op, I) + sp.kron(I, op)).tocsr()
    II = sp.kron(I, I)
    return (sp.kron(op, II) + sp.kron(sp.kron(I, op), I) + sp.kron(II, op)).tocsr()


def bump(n, dim, width=0.1):
    x = np.arange(n) / n
    grids = np.meshgrid(*([x] * dim), indexing="ij")
    r2 = sum((g.ravel() - 0.5) ** 2 for g in grids)
    return np.exp(-r2 / (2.0 * width**2))


class Problem:
    def __init__(self, name, A, u0, n, dim, ncomp, params):
        self.name = name
        self.A = A.tocsr()
        self.u0 = u0
        self.n = n
        self.dim = dim
        self.ncomp = ncomp
        self.params = params

    @property
    def size(self):
        return self.A.shape[0]

    @property
    def points(self):
        return self.n**self.dim


def make_problem(name, n, dim=1, nu=0.0, a=1.0, c=1.0, width=0.1):
    L = lift(_second_difference(n), n, dim)
    g = bump(n, dim, width)
    m = n**dim
    if name == "heat":
        return Problem(name, nu * L, g, n, dim, 1, dict(nu=nu))
    if name in ("advection", "advection-centered"):
        if name == "advection" and a < 0:
            raise ValueError("the upwind stencil assumes a >= 0")
        scheme = "upwind" if name == "advection" else "centered"
        D = lift(_first_difference(n, scheme), n, dim)
        return Problem(name, -a * D + nu * L, g, n, dim, 1, dict(a=a, nu=nu))
    if name == "wave":
        A = sp.bmat([[None, _identity(m)], [c**2 * L, None]])
        return Problem(name, A, np.concatenate([g, np.zeros(m)]), n, dim, 2, dict(c=c))
    raise ValueError(f"unknown problem {name}")


def coefficients_for(name, number, n, dt):
    h = 1.0 / n
    if name == "heat":
        return dict(nu=number * h**2 / dt)
    if name.startswith("advection"):
        return dict(a=number * h / dt)
    if name == "wave":
        return dict(c=number * h / dt)
    raise ValueError(f"no dimensionless number defined for {name}")
