# Benchmarks

Dijkstra's algorithm is timed on three road networks of the [9th DIMACS implementation challenge](https://archive.dimacs.rutgers.edu/Workshops/Challenge9/), with the travel time as edge weight. Edsger is compared with [SciPy](https://scipy.org/), [graph-tool](https://graph-tool.skewed.de/), [NetworKit](https://networkit.github.io/), [rustworkx](https://www.rustworkx.org/) and [igraph](https://python.igraph.org/).

| Network | Vertices | Edges |
|---|---:|---:|
| New York City (NY) | 264,346 | 730,100 |
| Florida (FLA) | 1,070,376 | 2,687,902 |
| USA | 23,947,347 | 57,708,624 |

## Method

Each library computes the shortest path lengths from vertex 1000 to all the vertices, without storing the paths. Only this computation is timed: loading the network and building the graph of each library are left out. The reported time is the smallest of 5 runs. On the NY network, the path lengths of each library were checked against those of SciPy.

| Library | Call |
|---|---|
| Edsger | `Dijkstra(edges).run(vertex_idx=1000)` |
| SciPy | `scipy.sparse.csgraph.dijkstra(csgraph=graph_csr, directed=True, indices=1000, return_predecessors=False)` |
| graph-tool | `shortest_distance(g, source=g.vertex(1000), weights=g.ep.t, negative_weights=False, directed=True)` |
| NetworKit | `nk.distance.Dijkstra(g, 1000, storePaths=False, storeNodesSortedByDistance=False).run()` |
| rustworkx | `rx.dijkstra_shortest_path_lengths(g, 1000, edge_cost_fn=float)` |
| igraph | `g.distances(source=1000, weights="weight", mode="out", algorithm="dijkstra")` |

Edsger is the wheel published on PyPI, installed with `pip install edsger==0.4.1`, and not a build of the repository. The other libraries are also the published binaries: wheels from PyPI, and the conda-forge package for graph-tool, which is not on PyPI.

The process is pinned to one performance core of the processor, so each library runs on one thread.

rustworkx calls a Python function for each edge to get its weight: here it is the `float` type, the weights being stored as Python floats. igraph returns the path lengths as a Python list.

## Results

```{image} assets/dijkstra_benchmark_comparison.png
:alt: Run time of Dijkstra's algorithm on the USA road network, for Edsger, SciPy, graph-tool, NetworKit, igraph and rustworkx
:width: 700px
```

In the figure, a bar is the best of the 5 runs on the USA network and its whisker goes up to the slowest one. The table gives the best run times, measured on 2026-12-05. The last column is the run time on the USA network divided by that of Edsger.

| Library | Version | NY (ms) | FLA (ms) | USA (s) | USA, ratio |
|---|---|---:|---:|---:|---:|
| Edsger | 0.4.1 | 10.1 | 38.6 | 1.14 | 1.0 |
| SciPy | 1.18.1 | 25.2 | 91.7 | 3.07 | 2.7 |
| graph-tool | 3.9 | 30.2 | 118.0 | 5.07 | 4.5 |
| NetworKit | 11.3 | 38.2 | 137.7 | 5.28 | 4.6 |
| rustworkx | 0.18.1 | 62.5 | 246.9 | 8.37 | 7.4 |
| igraph | 1.0.0 | 82.8 | 327.1 | 11.99 | 10.5 |

| | |
|---|---|
| CPU | Intel Core i9-12900H (laptop) |
| System | Linux 5.15, glibc 2.35 |
| Python | 3.14.2 |
| NumPy, pandas | 2.5.5, 3.1.1 |
| Edsger build | PyPI wheel (`manylinux`, baseline x86-64) |

The timings of a laptop vary with its temperature: the runs of the small networks were made on a cool processor, and three series of runs of Edsger, SciPy, graph-tool and NetworKit on the USA network were within 2% of each other.

These timings are from Linux. The Windows timings of the previous versions of this page were measured with a build from source, and are not shown until they are measured again with the wheel.

## Memory

The memory is measured on the USA network, as the increase of the resident memory of the process over the loaded edge list: the memory kept by the graph once built, the peak during its build, and the peak during a Dijkstra run, the result included. The peaks are exact: the peak resident memory of the process is reset before each phase. Measured on 2026-12-05, in the same runs as the timings.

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

## Running the benchmark

The scripts are in the [`scripts`](https://github.com/aetperf/Edsger/tree/release/scripts) directory of the repository, with the pinned versions of the packages in `requirements_linux.txt` and `requirements_windows.txt`.

```bash
cd scripts
pip install -r requirements_linux.txt
taskset -c 2 python benchmark_comparison_os.py -d /path/to/DIMACS_road_networks -n USA -r 5
python plot_benchmark_comparison.py --os linux
```

The first script reads the network from the Parquet file `USA/USA-road-t.USA.gr.parquet` of the data directory, runs the libraries that are installed and writes the timings to a JSON file. The second one draws the figure from the JSON files that it finds. When Edsger was measured from a development build, its recorded version (`edsger_version`, such as `0.1.7.post1.dev22+g00f6618d5`) is not a release: the `edsger_release` field of `system_info` gives the release with the same code, which is the version shown in the figure.

The download of the DIMACS networks and their conversion to Parquet files are described in a [blog post](https://architecture-performance.fr/en/blog/download-some-benchmark-road-networks-for-shortest-paths-algorithms).
