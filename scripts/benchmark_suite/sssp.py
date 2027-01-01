"""
Time the single-source shortest paths of one library on one graph.

Run by run_suite.py, in one process per library and graph. Prints a JSON
object on the last line. Only the computation is timed: not the graph build,
nor the conversion of the result to a NumPy array for the check.
"""

import importlib.metadata
import json
import platform
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd


def chunks(count, size):
    return (slice(i, i + size) for i in range(0, count, size))


# Each function builds the graph, and returns two functions: run(source), which
# is timed, and to_array(result), which is not.


def edsger(edges, n):
    import edsger
    from edsger import Dijkstra

    # the released wheel is measured, never a build of the repository
    location = Path(edsger.__file__).resolve()
    if "site-packages" not in location.parts:
        sys.exit(f"Edsger is not an installed release: {location}")
    graph = Dijkstra(edges, orientation="out", check_edges=False)
    return (lambda s: graph.run(vertex_idx=s, return_inf=True)), np.asarray


def scipy(edges, n):
    from graphs import to_csr
    from scipy.sparse.csgraph import dijkstra

    graph = to_csr(*(edges[c].to_numpy() for c in ("tail", "head", "weight")), n)
    return (
        lambda s: dijkstra(graph, directed=True, indices=s, return_predecessors=False)
    ), np.asarray


def graph_tool(edges, n):
    import graph_tool as gt
    from graph_tool.structure import shortest_distance  # graph-tool 4

    gt.openmp_set_num_threads(1)
    graph = gt.Graph(directed=True)
    graph.add_vertex(n)
    graph.add_edge_list(edges[["tail", "head"]].to_numpy())
    weight = graph.new_edge_property("double")
    weight.a = edges["weight"].to_numpy()
    return (
        lambda s: shortest_distance(
            graph,
            source=graph.vertex(s),
            weights=weight,
            negative_weights=False,
            directed=True,
        )
    ), (lambda dist: np.array(dist.a))


def networkit(edges, n):
    import networkit as nk

    nk.setNumberOfThreads(1)
    graph = nk.GraphFromCoo(
        (
            edges["weight"].to_numpy(),
            (
                edges["tail"].to_numpy().astype(np.uint64),
                edges["head"].to_numpy().astype(np.uint64),
            ),
        ),
        n=n,
        weighted=True,
        directed=True,
    )
    if graph.numberOfEdges() != len(edges):
        sys.exit(f"NetworKit graph with {graph.numberOfEdges()} edges")

    def run(source):
        algorithm = nk.distance.Dijkstra(
            graph, source, storePaths=False, storeNodesSortedByDistance=False
        )
        algorithm.run()
        return np.asarray(algorithm.getDistances(asarray=True))

    return run, lambda dist: np.where(dist >= np.finfo(float).max, np.inf, dist)


def igraph(edges, n):
    import igraph as ig

    graph = ig.Graph(n=n, directed=True)
    pairs = edges[["tail", "head"]].to_numpy()
    for chunk in chunks(len(edges), 10_000_000):  # limits the peak memory
        graph.add_edges(pairs[chunk])
    graph.es["weight"] = edges["weight"].to_numpy()
    return (
        lambda s: graph.distances(
            source=s, weights="weight", mode="out", algorithm="dijkstra"
        )
    ), (lambda dist: np.array(dist[0]))


def rustworkx(edges, n):
    import rustworkx as rx

    graph = rx.PyDiGraph()
    graph.add_nodes_from([None] * n)
    for chunk in chunks(len(edges), 1_000_000):
        columns = (edges[c].iloc[chunk].tolist() for c in ("tail", "head", "weight"))
        graph.extend_from_weighted_edge_list(list(zip(*columns, strict=True)))

    def run(source):
        # the result does not include the source
        return source, rx.dijkstra_shortest_path_lengths(
            graph, source, edge_cost_fn=float
        )

    def to_array(result):
        source, lengths = result
        dist = np.full(n, np.inf)
        dist[np.fromiter(lengths.keys(), np.int64, len(lengths))] = np.fromiter(
            lengths.values(), np.float64, len(lengths)
        )
        dist[source] = 0.0
        return dist

    return run, to_array


LIBRARIES = {
    "edsger": edsger,
    "scipy": scipy,
    "graph-tool": graph_tool,
    "networkit": networkit,
    "igraph": igraph,
    "rustworkx": rustworkx,
}


def version(library):
    if library == "graph-tool":  # not installed by pip
        import graph_tool

        return graph_tool.__version__.split()[0]
    return importlib.metadata.version(library)


def main(library, name, data_dir, repeat):
    path = Path(data_dir) / name
    info = json.loads(path.with_suffix(".json").read_text())
    edges = pd.read_parquet(path.with_suffix(".parquet"))
    reference = np.load(path.with_suffix(".npy"), mmap_mode="r")

    start = perf_counter()
    run, to_array = LIBRARIES[library](edges, info["vertices"])
    build_time = perf_counter() - start
    del edges

    times, correct = [], True
    for i, source in enumerate(info["sources"]):
        runs = []
        for _ in range(repeat):
            # a run shorter than 50 ms is repeated, and the mean is kept
            count, elapsed = 0, 0.0
            while elapsed < 0.05:
                start = perf_counter()
                result = run(source)
                elapsed += perf_counter() - start
                count += 1
            runs.append(elapsed / count)
        times.append(runs)
        correct &= bool(np.allclose(to_array(result), reference[i], rtol=1e-9))
        del result

    print(
        json.dumps(
            {
                "library": library,
                "version": version(library),
                "python": platform.python_version(),
                "numpy": np.__version__,
                "graph": name,
                "build_time": build_time,
                "times": times,
                # mean over the sources of the best run of each one
                "time": float(np.mean([min(runs) for runs in times])),
                "correct": correct,
            }
        )
    )


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]))
