import matplotlib.pyplot as plt
import numpy as np

from pint import report
from pint.cases import configure
from pint.memory import MB
from pint.parareal import L2Projection, model_speedup, parareal, serial

NAME = "e3_coarsening"
QUICK = dict(n=128, dim=2, N=16, number=1.0, factors=[1, 2, 4, 8], tol=1e-8)
FULL = dict(n=256, dim=2, N=32, number=1.0, factors=[1, 2, 4, 8, 16], tol=1e-8)
REGIMES = ["heat", "advection", "wave"]
VARIANTS = ["coarse G", "coarse G + coarse storage"]


def run(cfg):
    rows, breakdown = [], {}
    for regime in REGIMES:
        for c in cfg["factors"]:
            s = configure(regime, cfg["n"], cfg["N"], number=cfg["number"], dim=cfg["dim"], coarsen=c)
            ref = serial(s.problem.u0, s.fine, s.N)
            for variant in VARIANTS:
                if variant != VARIANTS[0] and c == 1:
                    continue
                store = L2Projection(s.prolong) if variant == VARIANTS[1] else None
                s.coarse.reset_timer()
                s.fine.reset_timer()
                r = parareal(s.problem.u0, s.fine, s.coarse, s.N, tol=cfg["tol"], restrict=s.restrict,
                             prolong=s.prolong, store=store, reference=ref, criterion="both")
                m = r.memory
                K = r.K_error if r.K_error is not None else s.N
                K_inc = r.K_increment if r.K_increment is not None else s.N
                err_at_inc = r.errors[K_inc] if r.K_increment is not None else float("nan")
                rows.append(dict(regime=regime, variant=variant, factor=c, K=K, K_inc=K_inc,
                                 increment_reached_tol=r.K_increment is not None,
                                 reached_tol=r.K_error is not None, error_at_K_inc=err_at_inc,
                                 final_error=r.errors[-1], min_error=min(r.errors),
                                 aggregate_MB=m["aggregate_total"] / MB, state_MB=m["state_total"] / MB,
                                 per_rank_MB=m["per_rank"] / MB, cost_ratio=r.cost_ratio,
                                 speedup_bound=model_speedup(K_inc, s.N, r.cost_ratio)))
                breakdown[(regime, variant, c)] = {k: v / MB for k, v in m["aggregate"].items()}
                print(f"{regime:9s} {variant:26s} c={c:2d}  K={K:3d}  K_inc={K_inc:3d}  error={r.errors[-1]:.2e}  "
                      f"aggregate={m['aggregate_total'] / MB:8.1f} MB", flush=True)
    for row in rows:
        base = next(x for x in rows if x["regime"] == row["regime"] and x["factor"] == 1)
        row["memory_vs_c1"] = row["aggregate_MB"] / base["aggregate_MB"]
        row["state_memory_vs_c1"] = row["state_MB"] / base["state_MB"]
    return rows, breakdown


def figures(rows, breakdown, cfg):
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4))
    for regime in REGIMES:
        for variant, ls in zip(VARIANTS, ("-", "--")):
            r = [x for x in rows if x["regime"] == regime and (x["variant"] == variant or x["factor"] == 1)]
            c = [x["factor"] for x in r]
            axes[0].plot(c, [x["K"] if x["reached_tol"] else np.nan for x in r], "o" + ls, color=report.COLORS[regime],
                         label=f"{regime}, {variant}")
            axes[1].plot(c, [max(x["final_error"], 1e-16) for x in r], "o" + ls, color=report.COLORS[regime])
    axes[0].axhline(cfg["N"], color="k", ls=":")
    axes[0].set_ylabel("iterations K to error < tol (missing: never)")
    axes[1].set_yscale("log")
    axes[1].axhline(cfg["tol"], color="k", ls=":")
    axes[1].set_ylabel("final error vs sequential fine")
    for ax in axes:
        report.log2_x(ax, cfg["factors"])
        ax.set_xlabel("spatial coarsening factor c")
    axes[0].legend(fontsize=7)
    report.save(fig, NAME, "iterations_and_error.png")

    fig, axes = plt.subplots(2, len(REGIMES), figsize=(5 * len(REGIMES), 7), sharey="row")
    all_parts = list(next(iter(breakdown.values())).keys())
    rows_of_parts = (all_parts, [p for p in all_parts if "operator" not in p])
    for row_axes, parts, title in zip(axes, rows_of_parts, ("everything", "time-parallel states only")):
        for ax, regime in zip(row_axes, REGIMES):
            keys = [(regime, VARIANTS[0], c) for c in cfg["factors"]] + \
                   [(regime, VARIANTS[1], c) for c in cfg["factors"] if c > 1]
            labels = [f"c={k[2]}" + ("\nstore" if k[1] == VARIANTS[1] else "") for k in keys]
            bottoms = np.zeros(len(keys))
            for i, part in enumerate(all_parts):
                if part not in parts:
                    continue
                vals = np.array([breakdown[k][part] for k in keys])
                ax.bar(range(len(keys)), vals, bottom=bottoms, label=part, color=f"C{i}")
                bottoms += vals
            ax.set_xticks(range(len(keys)))
            ax.set_xticklabels(labels, fontsize=8)
            ax.set_title(f"{regime}: {title}")
        row_axes[0].set_ylabel("aggregate memory [MB]")
        row_axes[-1].legend(fontsize=7)
    report.save(fig, NAME, "memory_breakdown.png")


def main():
    args = report.cli().parse_args()
    cfg = FULL if args.full else QUICK
    rows, breakdown = run(cfg)
    report.save_csv(report.folder(NAME) / "results.csv", rows)
    figures(rows, breakdown, cfg)


if __name__ == "__main__":
    main()
