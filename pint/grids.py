import scipy.sparse as sp


def interpolation_1d(nc, factor):
    nf = nc * factor
    rows, cols, vals = [], [], []
    for i in range(nf):
        j, r = divmod(i, factor)
        w = r / factor
        rows += [i, i]
        cols += [j % nc, (j + 1) % nc]
        vals += [1.0 - w, w]
    P = sp.csr_matrix((vals, (rows, cols)), shape=(nf, nc))
    P.eliminate_zeros()
    return P


def transfer_operators(nc, factor, dim, ncomp=1):
    P1 = interpolation_1d(nc, factor)
    P = P1
    for _ in range(dim - 1):
        P = sp.kron(P, P1)
    R = P.T / factor**dim
    if ncomp > 1:
        P = sp.block_diag([P] * ncomp)
        R = sp.block_diag([R] * ncomp)
    return R.tocsr(), P.tocsr()
