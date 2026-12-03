import multiprocessing as mp
import resource
import sys
from concurrent.futures import ProcessPoolExecutor

import psutil

MB = 1024.0**2
GB = 1024.0**3
SHAHEEN3_NODE = dict(cores=192, bytes=384 * GB)
SHAHEEN3_BYTES_PER_CORE = SHAHEEN3_NODE["bytes"] / SHAHEEN3_NODE["cores"]


def current_rss():
    return psutil.Process().memory_info().rss


def peak_rss():
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak if sys.platform == "darwin" else peak * 1024


def isolated(fn, **kwargs):
    with ProcessPoolExecutor(max_workers=1, mp_context=mp.get_context("spawn")) as pool:
        return pool.submit(fn, **kwargs).result()


def parareal_footprint(N, stored_bytes, coarse_bytes, full_bytes, fine_op_bytes, coarse_op_bytes):
    aggregate = {
        "C-point states": N * stored_bytes + full_bytes,
        "fine outputs": N * stored_bytes,
        "coarse outputs": N * coarse_bytes,
        "fine operator copies": N * fine_op_bytes,
        "coarse operator copies": N * coarse_op_bytes,
    }
    per_rank = 3 * stored_bytes + coarse_bytes + fine_op_bytes + coarse_op_bytes
    serial = full_bytes + fine_op_bytes
    return dict(
        aggregate=aggregate,
        aggregate_total=sum(aggregate.values()),
        state_total=aggregate["C-point states"] + aggregate["fine outputs"] + aggregate["coarse outputs"],
        per_rank=per_rank,
        serial=serial,
    )
