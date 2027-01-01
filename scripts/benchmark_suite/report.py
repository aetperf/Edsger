"""
Markdown tables of the results of the benchmark suite.

    python report.py [results_linux.json]
"""

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def geometric_mean(values):
    return float(np.exp(np.mean(np.log(values))))


def topology(graph):
    """The graph without the kind of weights."""
    return graph.removesuffix("-real").removesuffix("-int")


def format_time(seconds):
    return f"{seconds:.2f} s" if seconds >= 1 else f"{seconds * 1000:.3g} ms"


def mean_ratio(times, library, graphs):
    """Geometric mean of time / Edsger. The two kinds of weights of a graph are
    averaged first, so that each graph counts once."""
    ratios = {}
    for graph in graphs:
        if (library, graph) in times and ("edsger", graph) in times:
            ratio = times[library, graph] / times["edsger", graph]
            ratios.setdefault(topology(graph), []).append(ratio)
    if not ratios:
        return None, 0
    return geometric_mean([geometric_mean(r) for r in ratios.values()]), len(ratios)


def report(data):
    results = data["results"]
    times = {
        (r["library"], r["graph"]): r["time"]
        for r in results
        if "error" not in r and r["correct"]
    }
    libraries = list(dict.fromkeys(r["library"] for r in results))
    measured = {r["graph"] for r in results}
    graphs = [g for g in data["graphs"] if g["name"] in measured]
    lines = [
        "| Graph | Vertices | Edges | " + " | ".join(libraries) + " |",
        "|---|---:|---:|" + "---:|" * len(libraries),
    ]
    for graph in graphs:
        row = [times.get((library, graph["name"])) for library in libraries]
        best = min((t for t in row if t is not None), default=None)
        cells = [
            "-"
            if t is None
            else f"**{format_time(t)}**"
            if t == best
            else format_time(t)
            for t in row
        ]
        lines.append(
            f"| {graph['name']} | {graph['vertices']:,} | {graph['edges']:,} | "
            + " | ".join(cells)
            + " |"
        )
    names = [g["name"] for g in graphs]
    means = [mean_ratio(times, library, names) for library in libraries]
    cells = ["-" if m is None else f"{m:.2f} ({count})" for m, count in means]
    lines.append(
        "| time / Edsger, geometric mean (graphs) | | | " + " | ".join(cells) + " |"
    )
    lines.append("")
    for r in results:
        where = f"{r['library']} on {r['graph']}"
        if "error" in r:
            lines.append(f"- failed: {where}: {r['error']}")
        elif not r["correct"]:
            lines.append(f"- wrong path lengths: {where}")
        elif r["disturbed"]:
            lines.append(f"- disturbed by other processes: {where}")
    versions = {r["library"]: r["version"] for r in results if "version" in r}
    lines.append(
        f"- {data['cpu']}, {data['date'][:10]}, "
        + ", ".join(f"{k} {v}" for k, v in versions.items())
    )
    return "\n".join(lines)


if __name__ == "__main__":
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "results_linux.json"
    print(report(json.loads(path.read_text())))
