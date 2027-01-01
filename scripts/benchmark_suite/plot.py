"""
Figure of the benchmark suite: on each graph, the run time of the fastest
library other than Edsger, divided by that of Edsger.

    python plot.py [results_linux.json] [figure.png]     (needs matplotlib)
"""

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
ASSETS = HERE.parents[1] / "docs" / "source" / "assets"

NAMES = {
    "scipy": "SciPy",
    "graph-tool": "graph-tool",
    "networkit": "NetworKit",
    "igraph": "igraph",
    "rustworkx": "rustworkx",
}
BAR, INK, MUTED, RULE = "#257de0", "#191919", "#666666", "#cccccc"


def leads(data):
    """(graph, library, ratio) of each graph, the largest ratio first."""
    times = {
        (r["graph"], r["library"]): r["time"]
        for r in data["results"]
        if "error" not in r and r["correct"]
    }
    rows = []
    for graph in (g["name"] for g in data["graphs"]):
        others = [(times[graph, lib], lib) for lib in NAMES if (graph, lib) in times]
        if others and (graph, "edsger") in times:
            time, library = min(others)
            rows.append((graph, library, time / times[graph, "edsger"]))
    return sorted(rows, key=lambda row: row[2])


def main(results, figure):
    data = json.loads(results.read_text())
    rows = leads(data)
    fig, ax = plt.subplots(figsize=(7.6, 5.2), dpi=180)
    ax.barh(range(len(rows)), [row[2] for row in rows], height=0.62, color=BAR)
    for y, (_, library, ratio) in enumerate(rows):
        ax.text(ratio + 0.04, y, f"{ratio:.1f}x", va="center", color=INK, fontsize=9)
        ax.text(ratio + 0.34, y, NAMES[library], va="center", color=MUTED, fontsize=9)
    ax.axvline(1, color=INK, lw=1)
    ax.text(1.04, len(rows) - 0.35, "Edsger = 1", ha="left", color=INK, fontsize=9)
    ax.set_yticks(range(len(rows)), [row[0] for row in rows], color=INK, fontsize=9)
    ax.set_xlim(0, max(row[2] for row in rows) + 0.9)
    ax.set_ylim(-0.6, len(rows) + 0.1)
    ax.tick_params(length=0, labelcolor=INK)
    ax.tick_params(axis="x", labelcolor=MUTED, labelsize=9)
    ax.spines[["top", "right", "bottom"]].set_visible(False)
    ax.spines["left"].set_color(RULE)
    ax.set_xlabel(
        "Run time of the fastest other library, divided by that of Edsger",
        color=MUTED,
        fontsize=9,
    )
    version = next(r["version"] for r in data["results"] if r["library"] == "edsger")
    fig.suptitle(
        f"Dijkstra: Edsger {version} and the next fastest library on each graph",
        x=0.02,
        ha="left",
        color=INK,
        fontsize=11,
    )
    fig.tight_layout()
    fig.savefig(figure, facecolor="white")
    print(figure)


if __name__ == "__main__":
    main(
        Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "results_linux.json",
        Path(sys.argv[2]) if len(sys.argv) > 2 else ASSETS / "benchmark_suite.png",
    )
