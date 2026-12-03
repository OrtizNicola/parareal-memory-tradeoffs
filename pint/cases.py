import tracemalloc
from math import ceil
from types import SimpleNamespace

from .grids import transfer_operators
from .memory import current_rss
from .parareal import parareal
from .problems import coefficients_for, make_problem
from .propagators import Theta


def configure(regime, n, N, number=None, coefficients=None, dim=1, T=1.0, fine_steps=None,
              fine_theta=0.5, coarse_theta=1.0, coarsen=1, with_coarse=True):
    if n % coarsen:
        raise ValueError(f"n = {n} is not divisible by coarsen = {coarsen}")
    dT = T / N
    coeffs = dict(coefficients) if coefficients else coefficients_for(regime, number, n, dT)
    problem = make_problem(regime, n, dim, **coeffs)
    if number is None:
        speed = coeffs.get("a", coeffs.get("c"))
        number = speed * dT * n if speed is not None else coeffs["nu"] * dT * n**2
    m = fine_steps or max(8, ceil(2 * number))
    fine = Theta(problem.A, dT, m, fine_theta)
    restrict = prolong = None
    coarse_problem = problem
    if coarsen > 1:
        coarse_problem = make_problem(regime, n // coarsen, dim, **coeffs)
        restrict, prolong = transfer_operators(n // coarsen, coarsen, dim, problem.ncomp)
    coarse = Theta(coarse_problem.A, dT, 1, coarse_theta) if with_coarse else None
    return SimpleNamespace(problem=problem, coarse_problem=coarse_problem, fine=fine, coarse=coarse,
                           restrict=restrict, prolong=prolong, N=N, T=T, dT=dT, number=number,
                           fine_steps=m, coarsen=coarsen, coefficients=coeffs)


def memory_probe(regime, n, dim, N, number=1.0, fine_steps=2):
    s = configure(regime, n, N, number=number, dim=dim, fine_steps=fine_steps)
    rss0 = current_rss()
    tracemalloc.start()
    res = parareal(s.problem.u0, s.fine, s.coarse, N, maxit=1, tol=0.0, criterion="increment")
    _, traced_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    rss1 = current_rss()
    return dict(footprint=res.memory, traced_peak=traced_peak, rss_growth=rss1 - rss0,
                size=s.problem.size, points=s.problem.points,
                fine_matrix_bytes=s.fine.matrix_nbytes, coarse_matrix_bytes=s.coarse.matrix_nbytes)
