import matplotlib.pyplot as plt
import numpy as np

from pint import report
from pint.cases import configure
from pint.parareal import model_speedup, parareal, serial

NAME = "e2_regimes"
QUICK = dict(n=256, N=32, numbers=[0.25, 0.5, 1, 2, 4, 8, 16], history=[1, 8], tol=1e-8)
FULL = dict(n=1024, N=64, numbers=[0.125, 0.25, 0.5, 1, 2, 4, 8, 16, 32], history=[1, 8], tol=1e-8)
REGIMES = ["heat", "advection", "advection-centered", "wave"]


def run(cfg):
    rows, histories = [], {}
    for regime in REGIMES:
        for number in cfg["numbers"]:
            s = configure(regime, cfg["n"], cfg["N"], number=number)
            ref = serial(s.problem.u0, s.fine, s.N)
            r = parareal(s.problem.u0, s.fine, s.coarse, s.N, tol=cfg["tol"], reference=ref, criterion="both")
            K = r.K_error if r.K_error is not None else s.N
            K_inc = r.K_increment if r.K_increment is not None else s.N
            S = model_speedup(K_inc, s.N, r.cost_ratio)
            rows.append(dict(regime=regime, number=float(number), fine_steps=s.fine_steps, K=K, K_inc=K_inc,
                             K_over_N=K / s.N, contraction=r.contraction,
                             cost_ratio=r.cost_ratio, speedup_bound=S, efficiency_bound=S / s.N))
            if number in cfg["history"]:
                histories[(regime, number)] = r.errors
            print(f"{regime:19s} number={number:6.3g}  K={K:3d}  K_inc={K_inc:3d}  "
                  f"contraction={r.contraction:.3f}  S bound={S:.2f}", flush=True)
    return rows, histories


def figures(rows, histories, cfg):
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4))
    for regime in REGIMES:
        r = [x for x in rows if x["regime"] == regime]
        x = [q["number"] for q in r]
        axes[0].plot(x, [q["K"] for q in r], "o-", color=report.COLORS[regime], label=regime)
        axes[1].plot(x, [q["speedup_bound"] for q in r], "o-", color=report.COLORS[regime], label=regime)
    axes[0].axhline(cfg["N"], color="k", ls=":", label="K = N (no gain)")
    axes[0].set_ylabel(f"iterations K to error < {cfg['tol']:.0e}")
    axes[1].axhline(1, color="k", ls=":")
    axes[1].set_ylabel("speedup bound S (model, with K_inc)")
    for ax in axes:
        ax.set_xscale("log", base=2)
        ax.set_xlabel("Courant / diffusion number of the coarse step")
        ax.legend(fontsize=8)
    report.save(fig, NAME, "iterations_vs_number.png")

    fig, axes = plt.subplots(1, len(cfg["history"]), figsize=(5.2 * len(cfg["history"]), 4))
    for ax, number in zip(np.atleast_1d(axes), cfg["history"]):
        for regime in REGIMES:
            e = np.maximum(histories[(regime, number)], 1e-16)
            ax.semilogy(range(len(e)), e, "o-", ms=3, color=report.COLORS[regime], label=regime)
        ax.axhline(cfg["tol"], color="k", ls=":")
        ax.set_xlabel("iteration k")
        ax.set_ylabel("relative C-point error")
        ax.set_title(f"coarse-step number = {number}")
        ax.legend(fontsize=8)
    report.save(fig, NAME, "error_histories.png")


def main():
    args = report.cli().parse_args()
    cfg = FULL if args.full else QUICK
    rows, histories = run(cfg)
    report.save_csv(report.folder(NAME) / "results.csv", rows)
    figures(rows, histories, cfg)


if __name__ == "__main__":
    main()
