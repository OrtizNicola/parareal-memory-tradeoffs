from time import perf_counter

import scipy.sparse as sp
import scipy.sparse.linalg as spla


def _csr_bytes(M):
    return M.data.nbytes + M.indices.nbytes + M.indptr.nbytes


class Theta:
    def __init__(self, A, interval, steps, theta=0.5):
        dt = interval / steps
        I = sp.identity(A.shape[0], format="csc")
        M = (I - theta * dt * A).tocsc()
        self.lu = spla.splu(M)
        self.B = (I + (1.0 - theta) * dt * A).tocsr() if theta < 1.0 else None
        self.steps = steps
        self.theta = theta
        self.size = A.shape[0]
        explicit = _csr_bytes(self.B) if self.B is not None else 0
        self.nbytes = (_csr_bytes(self.lu.L) + _csr_bytes(self.lu.U) + self.lu.perm_r.nbytes
                       + self.lu.perm_c.nbytes + explicit)
        self.matrix_nbytes = _csr_bytes(M.tocsr()) + explicit
        self.calls = 0
        self.time = 0.0

    def __call__(self, u):
        t0 = perf_counter()
        for _ in range(self.steps):
            u = self.lu.solve(self.B @ u if self.B is not None else u)
        self.time += perf_counter() - t0
        self.calls += 1
        return u

    @property
    def mean_time(self):
        return self.time / max(self.calls, 1)

    def reset_timer(self):
        self.calls = 0
        self.time = 0.0
