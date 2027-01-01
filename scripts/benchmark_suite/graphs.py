"""
Graphs of the benchmark suite: download, generation and normalisation.

Each graph is written once in the data folder, so that all the libraries are
given the same input:

- <name>.parquet: tail, head (uint32) and weight (float64), sorted by
  (tail, head), with contiguous vertex indices, no self-loop and no parallel
  edge (the smallest weight is kept);
- <name>.json: description, sizes and source vertices;
- <name>.npy: the SciPy path lengths, one row per source, used as reference.

Usage: python graphs.py [GRAPH ...]   (default: all of them)
"""

import json
import os
import sys
import tarfile
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_array
from scipy.sparse.csgraph import dijkstra

DATA_DIR = Path(
    os.getenv("EDSGER_BENCH_DIR", str(Path.home() / "Data/edsger_bench"))
).expanduser()
DIMACS_DIR = Path(
    os.getenv("DIMACS_DATA_DIR", str(Path.home() / "Data/DIMACS_road_networks"))
).expanduser()

SEED = 20270101
SOURCE_COUNT = 3
# a source must reach this share of the vertices: on a directed web or social
# graph, many vertices reach almost nothing, and their run times mean nothing
MIN_REACHED = 0.25

SNAP = "https://snap.stanford.edu/data/"
LDBC = "https://datasets.ldbcouncil.org/graphalytics/"
MBTA = "https://cdn.mbta.com/archive/"


def download(url, folder):
    """Path of the downloaded file; it is only downloaded once."""
    path = DATA_DIR / "raw" / folder / url.rsplit("/", 1)[1]
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"  downloading {url}")
        part = path.with_name(path.name + ".part")
        urllib.request.urlretrieve(url, part)
        part.rename(path)
    return path


# graphs: each function returns (tail, head, weight or None)
# ------


def dimacs(region):
    path = DIMACS_DIR / region / f"USA-road-t.{region}.gr.parquet"
    edges = pd.read_parquet(path).rename(
        columns={"source": "tail", "target": "head", "tt": "weight"}
    )
    return edges["tail"], edges["head"], edges["weight"]


def snap(url, folder):
    edges = pd.read_csv(
        download(url, folder), sep="\t", comment="#", header=None, dtype=np.int64
    )
    return edges[0], edges[1], None


def datagen():
    """Undirected graph with weights: each edge is used in both directions."""
    path = download(LDBC + "datagen-7_5-fb.tar.zst", "datagen-7_5-fb")
    with tarfile.open(path, "r:zst") as tar:
        edges = pd.read_csv(
            tar.extractfile("datagen-7_5-fb.e"),
            sep=" ",
            header=None,
            dtype={0: np.int64, 1: np.int64, 2: np.float64},
        )
    tail, head, weight = (edges[i].to_numpy() for i in range(3))
    return np.r_[tail, head], np.r_[head, tail], np.r_[weight, weight]


def mbta():
    """Transit network of the Boston area, morning peak of a weekday."""
    from edsger.gtfs import from_gtfs

    feed = download(MBTA + "20261210.zip", "mbta")
    edges = from_gtfs(feed, "2026-12-10", "07:00", "09:00").edges
    return edges["tail"], edges["head"], edges["trav_time"]


def grid(side=1024):
    """Square grid, each vertex linked to its 4 neighbours."""
    idx = np.arange(side * side, dtype=np.int64).reshape(side, side)
    a = np.r_[idx[:, :-1].ravel(), idx[:-1].ravel()]
    b = np.r_[idx[:, 1:].ravel(), idx[1:].ravel()]
    return np.r_[a, b], np.r_[b, a], None


def uniform(scale=20, degree=8):
    """Edges between vertices drawn uniformly: no locality at all."""
    rng = np.random.default_rng(SEED)
    n = 1 << scale
    return rng.integers(0, n, n * degree), rng.integers(0, n, n * degree), None


def rmat(scale=20, degree=16):
    """R-MAT graph with the Graph500 parameters and shuffled vertex labels."""
    rng = np.random.default_rng(SEED)
    a, b, c = 0.57, 0.19, 0.19
    count = degree << scale
    tail = np.zeros(count, dtype=np.int64)
    head = np.zeros(count, dtype=np.int64)
    for _ in range(scale):
        r = rng.random(count)
        tail = 2 * tail + (r >= a + b)
        head = 2 * head + (((r >= a) & (r < a + b)) | (r >= a + b + c))
    labels = rng.permutation(1 << scale)
    return labels[tail], labels[head], None


POKEC = SNAP + "soc-pokec-relationships.txt.gz"
BERKSTAN = SNAP + "web-BerkStan.txt.gz"

# name: (family, description, function)
TOPOLOGIES = {
    "road-NY": ("road", "DIMACS road network, New York", lambda: dimacs("NY")),
    "road-USA": ("road", "DIMACS road network, USA", lambda: dimacs("USA")),
    "transit-MBTA": ("transit", "MBTA GTFS feed, Boston, 7-9 am", mbta),
    "grid": ("grid", "square grid, 1024 x 1024", grid),
    "random": ("random", "uniform random, average degree 8", uniform),
    "rmat": ("skewed", "R-MAT, scale 20, edge factor 16", rmat),
    "social-pokec": ("social", "SNAP soc-Pokec", lambda: snap(POKEC, "pokec")),
    "web-BerkStan": (
        "web",
        "SNAP web-BerkStan",
        lambda: snap(BERKSTAN, "web-BerkStan"),
    ),
    "social-datagen": ("social", "LDBC Graphalytics datagen-7.5-fb", datagen),
}
# weights drawn for the graphs that have none. Small integers give many equal
# path lengths, real numbers give almost none.
WEIGHTS = {
    "real": ("uniform in (0, 1]", lambda rng, n: 1.0 - rng.random(n)),
    "int": (
        "integers from 1 to 10",
        lambda rng, n: rng.integers(1, 11, n).astype(np.float64),
    ),
}
WEIGHTED = {"road-NY", "road-USA", "transit-MBTA", "social-datagen"}

GRAPHS = [
    name if name in WEIGHTED else f"{name}-{kind}"
    for name in TOPOLOGIES
    for kind in (("",) if name in WEIGHTED else WEIGHTS)
]


# normalisation
# -------------


def normalise(tail, head, weight):
    """Sorted edges with contiguous vertex indices, without self-loops and
    parallel edges."""
    tail, head = np.asarray(tail, np.int64), np.asarray(head, np.int64)
    keep = tail != head
    tail, head = tail[keep], head[keep]
    n = int(max(tail.max(), head.max())) + 1
    used = np.zeros(n, dtype=bool) if n < 1 << 31 else None
    if used is not None:
        used[tail] = used[head] = True
        new = np.cumsum(used) - 1
        tail, head, n = new[tail], new[head], int(used.sum())
    else:  # sparse labels
        labels = np.unique(np.r_[tail, head])
        tail, head = np.searchsorted(labels, tail), np.searchsorted(labels, head)
        n = len(labels)
    key = tail * n + head
    if weight is None:
        key = np.unique(key)
        return key // n, key % n, None, n
    weight = np.asarray(weight, np.float64)[keep]
    order = np.lexsort((weight, key))
    key, weight = key[order], weight[order]
    first = np.r_[True, key[1:] != key[:-1]]
    key = key[first]
    return key // n, key % n, weight[first], n


def to_csr(tail, head, weight, n):
    """SciPy graph of sorted edges. Built from the CSR arrays: the edges with a
    zero weight are kept."""
    indptr = np.zeros(n + 1, dtype=np.int32)
    np.cumsum(np.bincount(tail, minlength=n), out=indptr[1:])
    return csr_array((weight, head.astype(np.int32), indptr), shape=(n, n))


def choose_sources(graph, n):
    """Seeded random sources that reach enough vertices, with their path
    lengths."""
    rng = np.random.default_rng(SEED)
    sources, lengths = [], []
    for _ in range(200):
        source = int(rng.integers(n))
        if source in sources or graph.indptr[source] == graph.indptr[source + 1]:
            continue
        dist = dijkstra(graph, directed=True, indices=source)
        if np.isfinite(dist).mean() >= MIN_REACHED:
            sources.append(source)
            lengths.append(dist)
        if len(sources) == SOURCE_COUNT:
            return sources, np.array(lengths)
    raise RuntimeError("not enough sources reach the graph")


def write(name, family, description, weights, tail, head, weight, n):
    graph = to_csr(tail, head, weight, n)
    sources, lengths = choose_sources(graph, n)
    reached = np.isfinite(lengths).sum(axis=1).tolist()
    edges = pd.DataFrame(
        {"tail": tail.astype(np.uint32), "head": head.astype(np.uint32)}
    )
    edges["weight"] = weight
    edges.to_parquet(DATA_DIR / f"{name}.parquet")
    np.save(DATA_DIR / f"{name}.npy", lengths)
    info = {
        "name": name,
        "family": family,
        "description": description,
        "weights": weights,
        "vertices": n,
        "edges": len(edges),
        "zero_weights": int((weight == 0).sum()),
        "max_out_degree": int(np.diff(graph.indptr).max()),
        "sources": sources,
        "reached": reached,
    }
    # written last: its presence means that the graph is complete
    (DATA_DIR / f"{name}.json").write_text(json.dumps(info, indent=2) + "\n")
    print(f"  {name}: {n:,} vertices, {len(edges):,} edges, reached {reached}")


def prepare(topology):
    names = [g for g in GRAPHS if g == topology or g.rsplit("-", 1)[0] == topology]
    if all((DATA_DIR / f"{g}.json").exists() for g in names):
        return
    print(topology)
    family, description, build = TOPOLOGIES[topology]
    tail, head, weight, n = normalise(*build())
    if topology in WEIGHTED:
        write(topology, family, description, "supplied", tail, head, weight, n)
        return
    for kind, (text, draw) in WEIGHTS.items():
        weight = draw(np.random.default_rng(SEED), len(tail))
        write(f"{topology}-{kind}", family, description, text, tail, head, weight, n)


if __name__ == "__main__":
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    for topology in sys.argv[1:] or TOPOLOGIES:
        prepare(topology)
