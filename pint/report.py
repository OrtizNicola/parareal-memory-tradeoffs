import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter, ScalarFormatter

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
COLORS = {"heat": "#c0392b", "advection": "#2471a3", "advection-centered": "#17a589", "wave": "#7d3c98"}
plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 160, "axes.grid": True, "grid.alpha": 0.3,
                     "axes.spines.top": False, "axes.spines.right": False, "font.size": 10})


def cli():
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", action="store_true", help="larger sizes (Shaheen or a long run)")
    return parser


def folder(name):
    path = RESULTS / name
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_csv(path, rows):
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def _parse(value):
    for cast in (int, float):
        try:
            return cast(value)
        except ValueError:
            pass
    return {"True": True, "False": False}.get(value, value)


def load_csv(path):
    with open(path) as f:
        return [{k: _parse(v) for k, v in row.items()} for row in csv.DictReader(f)]


def log2_x(ax, values):
    ax.set_xscale("log", base=2)
    ax.set_xticks(values)
    ax.xaxis.set_major_formatter(ScalarFormatter())
    ax.xaxis.set_minor_formatter(NullFormatter())


def save(fig, name, filename):
    fig.tight_layout()
    fig.savefig(folder(name) / filename)
    plt.close(fig)
