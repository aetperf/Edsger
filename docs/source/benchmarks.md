# Benchmarks

Dijkstra's algorithm is timed on nine graphs of different kinds, with Edsger, [SciPy](https://scipy.org/), [graph-tool](https://graph-tool.skewed.de/), [NetworKit](https://networkit.github.io/), [igraph](https://python.igraph.org/) and [rustworkx](https://www.rustworkx.org/). The Dijkstra code of Edsger was optimized on a road network, so the other graphs tell whether the gain holds elsewhere.

| Graph | Kind | Weights |
|---|---|---|
| `road-NY`, `road-USA` | road networks of the [9th DIMACS challenge](https://archive.dimacs.rutgers.edu/Workshops/Challenge9/) | travel time |
| `transit-MBTA` | transit network of Boston, built from a [GTFS feed](https://www.mbta.com/developers/gtfs) | travel time, many of them zero |
| `grid` | square grid, 1024 x 1024 | drawn |
| `random` | uniform random graph, average degree 8 | drawn |
| `rmat` | R-MAT graph with the Graph500 parameters: a few vertices have a very large degree | drawn |
| `social-pokec` | social network, from [SNAP](https://snap.stanford.edu/data/soc-Pokec.html) | drawn |
| `web-BerkStan` | links between web pages, from [SNAP](https://snap.stanford.edu/data/web-BerkStan.html) | drawn |
| `social-datagen` | synthetic social network, from [LDBC Graphalytics](https://ldbcouncil.org/benchmarks/graphalytics/datasets) | supplied |

The graphs without weights are run with two kinds of drawn weights: `real`, uniform in (0, 1], and `int`, integers from 1 to 10, with which many paths have the same length.

## Results

```{image} assets/benchmark_suite.png
:alt: Run time of the fastest library other than Edsger, divided by that of Edsger, on each graph
:width: 700px
```

Edsger is the fastest on the 14 cases. Its lead depends on the graph: the next library takes from 1.6 times (`rmat-real`) to 2.9 times (`road-USA`) as long. It is smaller on the R-MAT and social graphs than on the road networks and the grid, and smaller with real weights than with small integers.

| Graph | Vertices | Edges | Edsger | SciPy | graph-tool | NetworKit | igraph | rustworkx |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| road-NY | 264,346 | 730,100 | **9.19 ms** | 23.6 ms | 24.3 ms | 35.2 ms | 68.7 ms | 55 ms |
| road-USA | 23,947,347 | 57,708,624 | **1.09 s** | 3.14 s | 4.33 s | 5.77 s | 12.61 s | 8.41 s |
| transit-MBTA | 30,773 | 68,789 | **1.19 ms** | 2.41 ms | 2.25 ms | 2.51 ms | 6.11 ms | 4.4 ms |
| grid-real | 1,048,576 | 4,190,208 | **51.4 ms** | 135 ms | 126 ms | 169 ms | 514 ms | 330 ms |
| grid-int | 1,048,576 | 4,190,208 | **45.4 ms** | 137 ms | 114 ms | 160 ms | 509 ms | 315 ms |
| random-real | 1,048,576 | 8,388,575 | **249 ms** | 538 ms | 574 ms | 657 ms | 1.29 s | 1.13 s |
| random-int | 1,048,576 | 8,388,575 | **155 ms** | 391 ms | 428 ms | 541 ms | 1.24 s | 956 ms |
| rmat-real | 646,044 | 16,086,165 | **168 ms** | 303 ms | 274 ms | 349 ms | 879 ms | 903 ms |
| rmat-int | 646,044 | 16,086,165 | **94.6 ms** | 218 ms | 204 ms | 289 ms | 836 ms | 785 ms |
| social-pokec-real | 1,632,803 | 30,622,564 | **599 ms** | 1.04 s | 1.07 s | 1.24 s | 2.48 s | 2.59 s |
| social-pokec-int | 1,632,803 | 30,622,564 | **331 ms** | 731 ms | 728 ms | 1.02 s | 2.32 s | 2.18 s |
| web-BerkStan-real | 685,230 | 7,600,595 | **43.5 ms** | 110 ms | 125 ms | 164 ms | 454 ms | 250 ms |
| web-BerkStan-int | 685,230 | 7,600,595 | **33.9 ms** | 93.6 ms | 91 ms | 124 ms | 411 ms | 213 ms |
| social-datagen | 633,432 | 68,371,494 | **219 ms** | 400 ms | 466 ms | 530 ms | 2.45 s | 2.22 s |
| Ratio to Edsger, geometric mean | | | 1.00 | 2.31 | 2.41 | 3.08 | 8.04 | 6.18 |

The fastest library is in bold. Measured on 2027-01-01. In the geometric mean, a graph with two kinds of weights counts once.

## Method

- Only released binaries are used: the PyPI wheels, `edsger==0.4.1` included, and the conda-forge package of graph-tool, which is not on PyPI.
- All the libraries are given the same edges: contiguous vertex indices, no self-loop, no parallel edge, sorted by tail and head.
- Each library computes the path lengths from one source to all the vertices, without storing the paths. There are three sources per graph, drawn at random with a fixed seed among the vertices that reach at least a quarter of the graph. The time is the mean over the sources of the best of 3 runs.
- Only this computation is timed: not the graph build, nor the conversion of the result to a NumPy array.
- The path lengths of all the runs were checked against those of SciPy. Those of SciPy were checked against the reference results of LDBC on `social-datagen`, from one source.
- The process is pinned to one performance core, so each library runs on one thread. The libraries are run one at a time, and a run is made again if other processes used more than 1.5 cores.

| Library | Version | Call |
|---|---|---|
| Edsger | 0.4.1 | `Dijkstra(edges).run(vertex_idx=s)` |
| SciPy | 1.18.1 | `scipy.sparse.csgraph.dijkstra(graph, directed=True, indices=s, return_predecessors=False)` |
| graph-tool | 4.8 | `shortest_distance(g, source=g.vertex(s), weights=w, negative_weights=False, directed=True)` |
| NetworKit | 11.3 | `nk.distance.Dijkstra(g, s, storePaths=False, storeNodesSortedByDistance=False).run()` |
| igraph | 1.0.0 | `g.distances(source=s, weights="weight", mode="out", algorithm="dijkstra")` |
| rustworkx | 0.18.1 | `rx.dijkstra_shortest_path_lengths(g, s, edge_cost_fn=float)` |

rustworkx calls a Python function for each edge to get its weight: here it is the `float` type, the weights being stored as Python floats. igraph returns the path lengths as a Python list.

The computer is a laptop with an Intel Core i9-12900H, on Linux 5.15, with Python 3.14. Its timings vary with its temperature: the runs from one source are mostly within a few percent of each other, and up to 23% apart for Edsger on `road-USA`. The timings are from Linux only.

## Memory

The memory is measured on the USA network, as the increase of the resident memory of the process over the loaded edge list: the memory kept by the graph once built, the peak during its build, and the peak during a Dijkstra run, the result included. The peaks are exact: the peak resident memory of the process is reset before each phase. Measured on 2026-12-05, with Edsger 0.4.1, SciPy 1.18.1, graph-tool 3.9, NetworKit 11.3, rustworkx 0.18.1 and igraph 1.0.0.

```{image} assets/dijkstra_memory_comparison.png
:alt: Memory of the graph and of a Dijkstra run on the USA road network, for Edsger, SciPy, graph-tool, NetworKit, igraph and rustworkx
:width: 700px
```

| Library | Graph, kept (GiB) | Graph build, peak (GiB) | Dijkstra run, peak (GiB) |
|---|---:|---:|---:|
| Edsger | 0.73 | 0.73 | 0.20 |
| SciPy | 0.73 | 1.16 | 0.18 |
| graph-tool | 3.54 | 3.54 | 0.54 |
| NetworKit | 5.15 | 6.50 | 0.74 |
| rustworkx | 3.42 | 3.51 | 1.22 |
| igraph | 4.24 | 4.24 | 2.43 |

The compressed graph of Edsger has the size of SciPy's: 0.73 GiB, for the offsets, the heads (32-bit integers) and the weights (64-bit floats). The edges of this network are given sorted by tail and head, with 32-bit vertex indices and no parallel edge, so the build does not need a temporary copy of them. A run needs little more than its result, an array of 23.9 million 64-bit floats (0.18 GiB).

The NetworKit graph is read from its binary file format. The igraph and rustworkx graphs are built by chunks of edges, 10 million and 1 million edges at a time, to limit the peak of the build. rustworkx stores each weight as a Python object, and its result is a mapping from vertex to path length.

## Compilers

On Linux, the compiler has a visible effect on the Dijkstra code. The following timings were taken on the same i9-12900H with the same source code and the same graph, the process being pinned to one core, best of 7 runs.

| Build | Run time (s) |
|---|---:|
| GCC 11, `-march=native` | 1.22 |
| Clang 14, `-march=native` | 1.07 |
| GCC 14, baseline x86-64 | 1.18 |
| Clang 21, baseline x86-64 | 1.08 |

The Linux wheels on PyPI are built as in the last row. The path lengths are bit-identical in the four cases.

## Running the benchmarks

The suite is in [`scripts/benchmark_suite`](https://github.com/aetperf/Edsger/tree/release/scripts/benchmark_suite), with the pinned versions of the libraries and the instructions. It downloads the graphs, except the DIMACS networks: their download and their conversion to Parquet files are described in a [blog post](https://architecture-performance.fr/en/blog/download-some-benchmark-road-networks-for-shortest-paths-algorithms).

The memory was measured with `benchmark_comparison_os.py`, in the [`scripts`](https://github.com/aetperf/Edsger/tree/release/scripts) directory.
