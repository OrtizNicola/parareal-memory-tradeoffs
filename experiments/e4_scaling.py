# Run once per (ranks, regime) with mpiexec, then build the figure:
#     mpiexec -n 4 python -m experiments.e4_scaling --regime heat
#     python -m experiments.e4_scaling --figure

import argparse

import numpy as np

from pint import report
from pint.memory import MB, SHAHEEN3_BYTES_PER_CORE, current_rss, peak_rss

NAME = "e4_scaling"
COEFFICIENTS = dict(heat=dict(nu=5e-3), advection=dict(a=1.0), wave=dict(c=1.0))
FINAL_TIME = dict(heat=0.1, advection=0.0625, wave=0.0625)


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--regime", default="heat", choices=list(COEFFICIENTS))
    p.add_argument("--n", type=int, default=128, help="grid points per dimension")
    p.add_argument("--dim", type=int, default=2)
    p.add_argument("--total-steps", type=int, default=256, help="fine steps over [0, T], split among the slices")
    p.add_argument("--coarsen", type=int, default=1, help="spatial coarsening factor of the coarse propagator")
    p.add_argument("--tol", type=float, default=1e-8)
    p.add_argument("--repeats", type=int, default=3, help="timed repetitions; the fastest is kept")
    p.add_argument("--figure", action="store_true", help="build the figure from results/e4_scaling/runs.csv")
    return p.parse_args()


def measure(args):
    from mpi4py import MPI

    from pint.cases import configure
    from pint.parareal import model_speedup, serial
    from pint.parareal_mpi import parareal_mpi

    comm = MPI.COMM_WORLD
    rank, P = comm.Get_rank(), comm.Get_size()
    if args.total_steps % P:
        raise ValueError(f"--total-steps {args.total_steps} must be a multiple of the number of ranks {P}")
    rss_import = current_rss()
    s = configure(args.regime, args.n, P, coefficients=COEFFICIENTS[args.regime], dim=args.dim,
                  T=FINAL_TIME[args.regime], fine_steps=args.total_steps // P, coarsen=args.coarsen,
                  with_coarse=P > 1)
    rss_setup = current_rss()

    reference, t_serial = None, None
    if rank == 0:
        times = []
        for _ in range(args.repeats):
            s.fine.reset_timer()
            states = serial(s.problem.u0, s.fine, P)
            times.append(s.fine.time)
        t_serial = min(times)
        reference = states[1:]
        del states
        s.fine.reset_timer()
    t_serial = comm.bcast(t_serial)
    mine = comm.scatter(reference)
    del reference

    row = dict(P=P, regime=args.regime, n=args.n, dim=args.dim, coarsen=args.coarsen,
               total_steps=args.total_steps, fine_steps=args.total_steps // P, t_serial=t_serial,
               repeats=args.repeats)
    if P == 1:
        K, error, t = 0, 0.0, dict(total=t_serial, fine=t_serial, coarse=0.0, comm=0.0)
        cost_ratio = float("nan")
        t_par = t_serial
    else:
        t_par = float("inf")
        for _ in range(args.repeats):
            s.fine.reset_timer()
            s.coarse.reset_timer()
            comm.Barrier()
            u_end, K, t = parareal_mpi(comm, s.problem.u0, s.fine, s.coarse, tol=args.tol,
                                       restrict=s.restrict, prolong=s.prolong)
            t_par = min(t_par, comm.allreduce(t["total"], op=MPI.MAX))
        local = (np.linalg.norm(u_end - mine), np.linalg.norm(mine))
        pairs = comm.gather(local)
        error = max(a for a, _ in pairs) / max(b for _, b in pairs) if rank == 0 else None
        cost_ratio = s.coarse.mean_time / s.fine.mean_time
    mem = comm.gather(dict(setup=rss_setup - rss_import, peak=peak_rss() - rss_import,
                           comm_share=t["comm"] / t["total"]))
    cost_ratio = comm.allreduce(cost_ratio if P > 1 else 0.0, op=MPI.SUM) / P
    if rank != 0:
        return
    setup = np.array([m["setup"] for m in mem]) / MB
    peak = np.array([m["peak"] for m in mem]) / MB
    speedup = t_serial / t_par
    row.update(K=K, error=error, t_parallel=t_par, speedup=speedup, efficiency=speedup / P,
               model_speedup=model_speedup(K, P, cost_ratio) if P > 1 else 1.0, cost_ratio=cost_ratio,
               wait_share=float(np.median([m["comm_share"] for m in mem])),
               setup_MB_median=float(np.median(setup)), peak_MB_median=float(np.median(peak)),
               peak_MB_max=float(peak.max()), aggregate_peak_MB=float(peak.sum()))
    path = report.folder(NAME) / "runs.csv"
    rows = report.load_csv(path) if path.exists() else []
    key = lambda r: (r["P"], r["regime"], r["n"], r["dim"], r["coarsen"], r["total_steps"])
    rows = [r for r in rows if key(r) != key(row)] + [row]
    report.save_csv(path, sorted(rows, key=key))
    print(f"P={P:4d} {args.regime:9s} c={args.coarsen} K={K:3d} speedup={speedup:5.2f} efficiency={speedup / P:.3f} "
          f"model={row['model_speedup']:.2f} peak/rank={row['peak_MB_median']:.1f} MB error={error:.1e}", flush=True)


def figure():
    import matplotlib.pyplot as plt

    rows = report.load_csv(report.folder(NAME) / "runs.csv")
    # speedup against the P = 1 run when it exists
    for r in rows:
        base = next((b for b in rows if b["P"] == 1 and b["regime"] == r["regime"] and b["n"] == r["n"]
                     and b["dim"] == r["dim"] and b["total_steps"] == r["total_steps"]), None)
        if base is not None:
            r["speedup"] = base["t_parallel"] / r["t_parallel"]
            r["efficiency"] = r["speedup"] / r["P"]
    groups = sorted({(r["regime"], r["coarsen"]) for r in rows})
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for regime, c in groups:
        r = sorted([x for x in rows if x["regime"] == regime and x["coarsen"] == c], key=lambda x: x["P"])
        color = report.COLORS[regime]
        ls = "-" if c == 1 else "--"
        label = regime + ("" if c == 1 else f", coarse G at c={c}")
        mem = [x["peak_MB_median"] for x in r]
        axes[0].plot(mem, [x["efficiency"] for x in r], "o" + ls, color=color, label=label)
        for x in r:
            axes[0].annotate(f"P={x['P']}", (x["peak_MB_median"], x["efficiency"]), fontsize=7,
                             textcoords="offset points", xytext=(4, 3))
        base = next((x for x in r if x["P"] == 1), None)
        if base is not None:
            axes[0].plot([base["peak_MB_median"] / x["P"] for x in r], [1.0] * len(r), "o", mfc="none",
                         color=color, label=f"{label}: space-only ideal (M1/P)")
        P = [x["P"] for x in r]
        axes[1].plot(P, [x["speedup"] for x in r], "o" + ls, color=color, label=label + ", measured")
        axes[1].plot(P, [x["model_speedup"] for x in r], ":", color=color)
        axes[2].plot(P, [x["K"] for x in r], "o" + ls, color=color, label=label)
    axes[0].axvline(SHAHEEN3_BYTES_PER_CORE / MB, color="k", ls=":", lw=1)
    axes[0].set_xscale("log")
    axes[0].set_xlabel("peak memory per core [MB] (dotted: Shaheen III, 2 GB/core)")
    axes[0].set_ylabel("parallel efficiency E")
    axes[0].set_title("The space-time knob")
    allP = sorted({x["P"] for x in rows})
    for ax in axes[1:]:
        report.log2_x(ax, allP)
        ax.set_xlabel("time ranks P")
    axes[1].plot(allP, allP, color="gray", lw=0.8, label="ideal")
    axes[1].set_ylabel("speedup (dotted: model)")
    axes[2].set_ylabel("iterations K")
    axes[0].legend(fontsize=7)
    axes[1].legend(fontsize=7)
    report.save(fig, NAME, "efficiency_vs_memory.png")


def main():
    args = parse()
    if args.figure:
        figure()
    else:
        measure(args)


if __name__ == "__main__":
    main()
