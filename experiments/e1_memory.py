import matplotlib.pyplot as plt
import numpy as np

from pint import report
from pint.cases import memory_probe
from pint.memory import MB, SHAHEEN3_NODE, isolated

NAME = "e1_memory"
QUICK = dict(n=128, dim=2, slices=[2, 4, 8, 16, 32, 64], regimes=["heat", "wave"], krylov_vectors=20)
FULL = dict(n=256, dim=2, slices=[2, 4, 8, 16, 32, 64, 128], regimes=["heat", "wave"], krylov_vectors=20)


def run(cfg):
    rows = []
    for regime in cfg["regimes"]:
        for N in cfg["slices"]:
            m = isolated(memory_probe, regime=regime, n=cfg["n"], dim=cfg["dim"], N=N)
            fp = m["footprint"]
            vector = 8 * m["size"]
            krylov_op = m["fine_matrix_bytes"] + m["coarse_matrix_bytes"] + cfg["krylov_vectors"] * vector
            direct_op = fp["aggregate"]["fine operator copies"] / N + fp["aggregate"]["coarse operator copies"] / N
            row = dict(regime=regime, N=N, unknowns=m["size"],
                       predicted_state_MB=fp["state_total"] / MB,
                       traced_peak_MB=m["traced_peak"] / MB,
                       rss_growth_MB=m["rss_growth"] / MB,
                       per_rank_state_MB=(fp["per_rank"] - direct_op) / MB,
                       operator_direct_MB=direct_op / MB,
                       operator_krylov_MB=krylov_op / MB,
                       serial_direct_MB=fp["serial"] / MB,
                       serial_krylov_MB=(vector + m["fine_matrix_bytes"] + cfg["krylov_vectors"] * vector) / MB)
            row["aggregate_direct_MB"] = row["predicted_state_MB"] + N * row["operator_direct_MB"]
            row["aggregate_krylov_MB"] = row["predicted_state_MB"] + N * row["operator_krylov_MB"]
            row["per_rank_direct_MB"] = row["per_rank_state_MB"] + row["operator_direct_MB"]
            row["per_rank_krylov_MB"] = row["per_rank_state_MB"] + row["operator_krylov_MB"]
            row["measured_over_predicted"] = row["traced_peak_MB"] / row["predicted_state_MB"]
            rows.append(row)
            print(f"{regime:6s} N={N:4d}  predicted {row['predicted_state_MB']:8.1f} MB  "
                  f"traced {row['traced_peak_MB']:8.1f} MB  per-rank (direct) {row['per_rank_direct_MB']:7.1f} MB",
                  flush=True)
    return rows


# largest problem on one node, relative to space-only parallelism, for pt time ranks
def node_capacity(row, solver, pts):
    per_rank = row[f"per_rank_{solver}_MB"] / row["unknowns"]
    serial = row[f"serial_{solver}_MB"] / row["unknowns"]
    return [serial / (pt * per_rank) if pt > 1 else 1.0 for pt in pts]


def figures(rows, cfg):
    fig, axes = plt.subplots(1, len(cfg["regimes"]), figsize=(5.2 * len(cfg["regimes"]), 4), squeeze=False)
    for ax, regime in zip(axes[0], cfg["regimes"]):
        r = [x for x in rows if x["regime"] == regime]
        N = np.array([x["N"] for x in r])
        ax.set_yscale("log")
        report.log2_x(ax, N)
        ax.plot(N, [x["aggregate_direct_MB"] for x in r], "o-", label="aggregate, direct solver")
        ax.plot(N, [x["aggregate_krylov_MB"] for x in r], "s-", label="aggregate, Krylov solver")
        ax.plot(N, [x["predicted_state_MB"] for x in r], "--", color="k", label="time-parallel states (ledger)")
        ax.plot(N, [x["traced_peak_MB"] for x in r], "x", color="k", ms=8, label="time-parallel states (measured)")
        ax.axhline(r[0]["serial_direct_MB"], color="gray", ls=":", label="sequential run, direct")
        ax.set_xlabel("time slices N")
        ax.set_ylabel("memory [MB]")
        ax.set_title(f"{regime}, {r[0]['unknowns']} unknowns")
        ax.legend(fontsize=8)
    report.save(fig, NAME, "aggregate_memory.png")

    pts = [2**k for k in range(int(np.log2(SHAHEEN3_NODE["cores"])) + 1)]
    fig, ax = plt.subplots(figsize=(5.5, 4))
    for regime in cfg["regimes"]:
        row = [x for x in rows if x["regime"] == regime][-1]
        for solver, ls in (("direct", "-"), ("krylov", "--")):
            ax.plot(pts, node_capacity(row, solver, pts), ls, marker="o", ms=3,
                    color=report.COLORS[regime], label=f"{regime}, {solver}")
    ax.set_yscale("log")
    report.log2_x(ax, pts)
    ax.set_xlabel("time ranks Pt on one node (Ps = 192 / Pt)")
    ax.set_ylabel("largest problem / largest with Pt = 1")
    ax.set_title("Problem size one Shaheen III node can hold")
    ax.legend(fontsize=8)
    report.save(fig, NAME, "node_capacity.png")


def main():
    args = report.cli().parse_args()
    cfg = FULL if args.full else QUICK
    rows = run(cfg)
    report.save_csv(report.folder(NAME) / "results.csv", rows)
    figures(rows, cfg)


if __name__ == "__main__":
    main()
