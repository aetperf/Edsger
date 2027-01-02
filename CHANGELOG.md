# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/),
and this project adheres to [Semantic Versioning](https://semver.org/).

## Unreleased

### Changes
- `Dijkstra` uses the decrease-key operation by default: `lazy=False` instead of `lazy=True`. `run` takes about 12% less time on average over the 14 cases of the benchmark suite, and up to 37% less on graphs with many edges per vertex and real-valued weights. It is up to 9% slower on road networks, for which `lazy=True` is still available. The speed of `run_many` is about the same on average, from 17% faster to 17% slower depending on the graph. The path lengths do not change, but another path may be returned when several have the same length

### Code Quality
- Dijkstra's algorithm, the priority queue and the checks of `validate_graph` are in a C99 library without any dependency, in `core`, called by the Cython modules. Same results to the last bit. It is meant to be used from other languages as well. It has its own tests, run with the address and undefined behavior sanitizers
- The breadth-first search, the Bellman-Ford algorithm, the connected components, the centrality measures, the minimum spanning tree, the bidirectional Dijkstra and A* are in this library too. Same results and same speed

## Version 1.0.0 (2027-01-01)

First stable version: the public API does not break before version 2.0. What is public is described in the new "Stability" page of the documentation. No algorithm changes.

### Breaking Changes
- `edsger.utils`, deprecated since version 0.3.3, is removed: use `edsger.networks`. `edsger.networks.create_sf_network` returns the edges only, without the demand, and its default `dwell_time` is 1.0e-6 instead of 0
- The Cython functions on CSR and CSC arrays (`edsger.dijkstra.compute_sssp`, ...) and `edsger.commons.validate_graph` are documented as internal: they can still be imported, but may change in any version

### Deprecations
- `return_series`, in all the methods that have it: use `output="pandas"` instead of `return_series=True`. It works until version 2.0, with a `DeprecationWarning`
- `return_inf` in `HyperpathGenerating.run`, which has no effect

### New Features
- `HyperpathGenerating`: `n_vertices` and `n_edges`, as in the other classes. `vertex_count` and `edge_count` are kept

## Version 0.4.1 (2026-12-02)

### Packaging
- The Pyodide (WebAssembly) wheels announced in 0.4.0 are published: the CI job built Linux wheels instead, as the cibuildwheel action ignored its `platform` input. The job now fails if a wheel is not a WebAssembly one

## Version 0.4.0 (2026-12-02)

### New Features
- `edsger.gtfs.from_gtfs` builds a frequency-based transit network from a GTFS feed (zip file, directory or dict of DataFrames) for a date and a time period: lines grouped by route, direction and stop pattern, mean travel and dwell times, frequencies from the trips and from `frequencies.txt`, walking edges between nearby stops, and optional zones connected to their stops. `TransitNetwork.assign` loads an origin-destination demand matrix with the Spiess & Florian algorithm
- `edsger.networks.create_sf_gtfs`: the network of Spiess and Florian as a GTFS feed
- Wheels for Pyodide (WebAssembly, PEP 783 `pyemscripten` platform tags), for CPython 3.13 and 3.14: Edsger runs in the browser and in JupyterLite (`%pip install edsger`). The full test suite runs in Pyodide in CI. `run_many` processes the sources one after the other there, as Pyodide has no threads

### Bug Fixes
- `HyperpathGenerating`: some of the volume could be lost when several edges had the same value of u_j + c_a, which happens with zero-time edges (boarding, alighting, connectors). The volumes are now loaded in a topological order of the hyperpath
- 32-bit platforms: `np.repeat` was given int64 counts in the graph helpers (`_csr_outer`, `_edge_positions`), which NumPy rejects when `intp` is int32: `AStar`, `BidirectionalDijkstra` and the path edges failed

### Documentation
- Agent skill for AI coding assistants (`plugins/edsger/skills/edsger/SKILL.md`, Agent Skills format), installable as a Claude Code plugin from the repository; its examples run with the tests
- `llms.txt` and `llms-full.txt` published with the documentation, and a new "AI coding assistants" page

## Version 0.3.3 (2026-11-29)

### Breaking Changes
- Python 3.10 is no longer supported (end of life in October 2026): Edsger requires Python 3.11 or later
- The `dev`, `test` and `doc` extras are replaced by dependency groups (PEP 735) of the same names: `pip install --group dev` (pip 25.1 or later). `requirements.txt` and `requirements-dev.txt` are removed. New `arrow` extra (PyArrow)
- The self-tests compiled into the extension modules (`edsger.dijkstra.compute_sssp_01`, `edsger.bfs.test_bfs_csr_01`, ...) are moved to the test suite, except those of the `pq_4ary_dec_0b` priority queue, which test C-level functions
- `edsger.bellman_ford.detect_negative_cycle` and `detect_negative_cycle_csc`: the distance argument is named `dist`
- Graphs with more than 2^31 - 2 vertices (or, without `permute`, with labels from 2^31 - 2) raise a clear error: the algorithms take the vertex count as a C `int`

### Deprecations
- `edsger.utils` is deprecated: `generate_random_network` moved to `edsger.networks`, and `create_sf_network` is the one of `edsger.networks`

### New Features
- Wheels for Linux aarch64, Windows ARM64 and macOS x86_64, for CPython 3.15, and for the free-threaded builds of CPython 3.14 and 3.15, on which the algorithms run without the GIL
- The A* and bidirectional Dijkstra workspaces refuse a concurrent use with a `RuntimeError`, instead of returning wrong results silently. The graph classes are not affected: they give each concurrent run its own workspace
- `EDSGER_PORTABLE=1` builds binaries for the baseline instruction set (no `-march=native`), as for the wheels; conda builds are detected
- A conda-forge recipe, in `packaging/conda-forge`

### Bug Fixes
- Windows ARM64: the prefetch header used `__builtin_prefetch` with MSVC, which does not have it
- `HyperpathGenerating` kernel (`compute_SF_in`): the pointer and index arrays are checked in linear time; non-monotonic pointers could read out of bounds. A graph without edges no longer raises a spurious `MemoryError`
- Power iterations (PageRank, HITS, Katz): NaN values stop the iterations (`n_iter = -1`) instead of running until `max_iter`; the module is compiled without `-ffinite-math-only`, under which the NaN tests were unreliable
- The 4-ary heap of Dijkstra, A* and bidirectional Dijkstra is cache-line aligned, as its layout assumes, also for the small allocations; the large blocks are 2 MB aligned on Linux so that they can use transparent huge pages
- `edsger.networks.generate_random_network`: the example of the docstring was wrong

### Packaging
- The wheels no longer ship the Cython sources and the generated C files, and the Linux binaries are stripped: about 1.4 MB per Linux wheel instead of 8 MB. The sdist only holds what is needed to build and test the package (170 KB instead of 3.5 MB)
- SPDX license metadata, classifiers, project URLs and keywords; `setup.cfg` is removed
- CI: lint and type checks in a separate job, tests on Linux aarch64, CPython 3.15 and free-threaded CPython 3.14 (with every test run by 4 threads at a time), coverage of the Cython code, tests of the sdist, metadata and wheel content checks before publishing, a weekly build against the development versions of Cython, NumPy and pandas, Dependabot for the actions and the pre-commit hooks

### Code Quality
- `edsger.path` is split into `edsger.shortest_path`, `edsger.pair`, `edsger.traversal`, `edsger.transit` and the private `edsger._graph`; the classes are still imported from `edsger.path` (and pickled under that name)
- The heap operations shared by Dijkstra, A* and bidirectional Dijkstra are in `pq_4ary_inline.pxd` (`MinHeap`), the union-find of Kruskal's algorithm and of the connected components in `union_find.pxd`, the graph array checks in `commons` (`check_pointers`, `check_indices`), the four COO to CSR/CSC kernels are one fused-type kernel, and the two negative cycle detectors one kernel. Same speed for Dijkstra (within the run-to-run noise), A* and bidirectional Dijkstra 1 to 5% faster (FLA road network)
- `DTYPE_INF` is a C constant (`DBL_MAX`) instead of a module global read through a pointer
- McCabe complexity checked by ruff; the docstring examples are run by the tests

## Version 0.3.2 (2026-11-28)

### Breaking Changes
- The `edges` property returns a new DataFrame rebuilt from the compressed graph, sorted by (tail, head), with uint32 vertex indices and float64 weights, instead of the stored edges with the input dtypes

### Bug Fixes
- Windows wheels: no AVX2 instructions in the distributed binaries (`/arch:AVX2` with MSVC, `-march=native -mavx2` with MinGW), which crashed on the CPUs without AVX2, as the 0.1.7 Linux wheels did with AVX-512
- Vertex labels larger than the uint32 maximum, with `permute=True`: the paths (`get_path`, `path_links`), the BFS and DFS predecessors (also above the int32 maximum) and `DFS.get_order` returned wrapped labels. They are now int64; the NumPy output, indexed by vertex label, raises an error suggesting `output='pandas'` or `'polars'`. Without `permute`, such labels raise an error suggesting `permute=True`
- The graph conversion checks the vertex indices before converting them to uint32: a negative index could wrap to a valid one. Graphs with more than 2^32 - 1 edges or vertices raise an error
- The low-level Dijkstra functions (`edsger.dijkstra`, `edsger.dijkstra_nodec`) detect negative edge weights when relaxing an edge: with decrease-key, they could corrupt the heap and return wrong path lengths silently
- `compute_path` raises an error on path links with a cycle, instead of looping forever
- Spiess & Florian: a failed allocation of the priority queue raises `MemoryError` instead of crashing
- Linux allocator: a failed `mmap` of a large block returns NULL (`MemoryError`) instead of falling back to `malloc`, whose block was then released with `munmap` and leaked
- `MinimumSpanningTree`: negative vertex labels without `permute` raise a clear error suggesting `permute=True`, instead of a confusing one from Kruskal's algorithm
- `Centrality.pagerank`: a personalization vertex with no edge, without permutation, raises an error instead of getting a nonzero rank
- Float vertex identifiers are rejected (`TypeError`) instead of being truncated: `run(1.7)` ran from vertex 1, and `termination_nodes=[2.9]` stopped at vertex 2. NumPy integers are still accepted
- `HyperpathGenerating`: NaN travel times or frequencies are rejected even without `check_edges` (they silently gave zero volumes); an empty graph raises a clear error; the origins and volumes can be tuples, NumPy arrays or pandas Series; a run with invalid arguments keeps the results of the previous one; `vertex_count` is an `int`

### Performance
- Dijkstra early termination: the termination nodes are flagged, the search stops as soon as the last one is scanned, instead of checking all of them every 16 iterations. 1M vertices, 8M edges, 10,000 termination nodes: 0.53 s → 0.24 s
- Spiess & Florian releases the GIL during both passes
- Bellman-Ford: only the vertices whose path length improved since their last scan are scanned in each round, with the same results (one shared kernel instead of four copies). Random graph: 0.035 s → 0.017 s; 20,000-vertex chain: 0.25 s → 0.08 s
- `permute=True`: the vertices are renumbered with `pandas.factorize` instead of `numpy.unique`. 5M edges, `Dijkstra` build: 1.1 s → 0.7 s
- `Centrality.hits`: the CSR arrays are built from the CSC arrays with a counting sort, instead of a pandas sort of the edges. 8M edges: 0.82 s → 0.22 s
- `MinimumSpanningTree`: no unused CSR arrays, and the forest is computed once, the next runs reuse it (8M edges: 1.0 s → 0.02 s)
- Unweighted graphs (`BFS`, `DFS`, ...): no copy of the edges with a dummy weight column when building the graph
- Windows: the small allocations (below 2 MB) use `malloc` instead of `VirtualAlloc` + `VirtualLock`
- The graph classes no longer keep a copy of the edges next to the CSR/CSC arrays (except `MinimumSpanningTree`, which only uses the edge list): the edge list is rebuilt from them when needed. 5M edges, `Dijkstra`: 184 MB → 64 MB per instance, and the same for its pickle
- `Dijkstra.run_many` with `permute=True` and NumPy output fills the final array directly instead of a second, compact one: 40 runs on 3M vertex labels, peak memory 1280 MB → 1026 MB

### Code Quality
- CI: the tests run on each push and pull request to `main` and `develop`, not only at a release, and cython-lint checks all the Cython files
- The C files generated by Cython are ignored by git
- `BFS` and `DFS` share their construction and result code (`_PredecessorGraph`); `bfs.pyx` has one search kernel instead of three copies, and its Cython tests now run with pytest

## Version 0.3.1 (2026-11-15)

### New Features
- `get_path_edges`: the edges of a tracked path, in travel order, with their weights (pandas, Polars, or a tuple of NumPy arrays), for `Dijkstra`, `BellmanFord`, `BFS`, `DFS` (`get_path_edges(vertex_idx)`) and `AStar`, `BidirectionalDijkstra` (`get_path_edges()`). The columns have the names of the input, so the result can be joined with the input dataframe
- All the classes can be pickled, to save a built graph to disk: `Dijkstra`, `AStar` and `BidirectionalDijkstra` could not be. Loading a pickle saved by another Edsger version gives a warning

### Performance
- The parallel edges are removed with NumPy instead of a pandas group-by, when building a graph. Edges already sorted by tail and head with no parallel edge, as often, are kept without a copy. USA road network (58M edges), `Dijkstra` build: 18 s → 0.7 s with sorted edges, 40 s → 10 s with shuffled edges; build peak memory 7.6 → 2.9 GiB (sorted) or 4.3 GiB (shuffled). The result is unchanged: the edges sorted by (tail, head), with the smallest weight of each pair (the first edge for an unweighted graph)

### Benchmarks
- The USA benchmark measures the memory: retained by the graph and peak of its build, and peak of a Dijkstra run, for each library (`scripts/memory_usage.py`). On Linux the peak is exact (the peak RSS is reset before each phase), elsewhere it is sampled with psutil
- `benchmark_comparison_os.py --edsger-release X.Y.Z` records the release shown in the figure for a development build

## Version 0.3.0 (2026-11-14)

### New Features
- Polars output: `run(..., output="polars")` returns a Polars DataFrame with a `vertex_idx` column and a `path_length` (`Dijkstra`, `BellmanFord`) or `predecessor` (`BFS`) column. The new `output` argument takes `"numpy"` (default), `"pandas"` or `"polars"`; `return_series=True` is kept and means `output="pandas"`
- `Dijkstra.run_many(vertices, termination_nodes=None, n_jobs=None, ...)`: runs from several vertices in parallel threads, and returns a 2D NumPy array, a pandas DataFrame or a Polars DataFrame in long format (`origin`, `destination`, `path_length`). With `termination_nodes`, this is an origin-destination matrix. 32 runs on a random graph with 1M vertices and 4M edges: 4.5s one by one, 1.3s with 8 threads
- `DFS` (`edsger.path`): depth-first search tree from or to a vertex, same interface as `BFS`. Iterative, neighbours visited in increasing order of their identifiers (same order as `scipy.sparse.csgraph.depth_first_order`). `get_order()` returns the vertices in discovery order
- `ConnectedComponents` (`edsger.components`): weakly (union-find) or strongly (Pearce's algorithm, iterative) connected components, `run(connection="weak" | "strong", output=...)` returns a `component` label per vertex, numbered in order of the smallest vertex of each component, and sets `n_components`
- `MinimumSpanningTree` (`edsger.spanning_tree`): minimum spanning forest of the graph seen as undirected (Kruskal, union-find). `run(output="pandas")` returns the forest edges (pandas, Polars, or a tuple of NumPy arrays); `total_weight` and `n_trees` attributes
- `Centrality` (`edsger.centrality`): `pagerank`, `hits` and `katz` methods, power iterations on the graph built once, weighted or not, with the NetworkX normalizations (but the PageRank tolerance is not multiplied by the number of vertices, so that the accuracy does not degrade on large graphs). `ConvergenceError` when the iterations do not converge
- `AStar`: A* shortest path between two vertices, `run(source, target, heuristic=None, path_tracking=False)`. Heuristic given as a NumPy array or a pandas Series, or computed on the fly from vertex coordinates (`set_coordinates`, Euclidean or haversine, factor derived from the edges so the heuristic is consistent)
- `BidirectionalDijkstra`: bidirectional Dijkstra between two vertices, `run(source, target, path_tracking=False)`. Both classes reuse their per-vertex arrays between runs: a run costs in proportion to the explored part of the graph, not to the vertex count

- All the classes can be imported from the package: `from edsger import Dijkstra, ConnectedComponents, ...`
- The package is typed (PEP 561): `py.typed` and the `.pyi` stubs of the Cython modules are now installed, so type checkers and IDEs see the type hints
- Readable representations: `Dijkstra(n_vertices=23_947_347, n_edges=57_708_624, permute=False, orientation='out', lazy=True)`
- `HyperpathGenerating.edges`: the edges with their assigned `volume`, which were only available as the private `_edges`

### Documentation
- Shorter quick start, and a user guide with one page per family of algorithms: shortest paths, traversal and components, spanning trees and centrality, transit assignment
- Examples: routing on a road network, origin-destination matrix, transit assignment (Spiess and Florian's network), ranking the vertices of a network
- "Coming from NetworkX or SciPy": their functions and the Edsger equivalents

### Changes
- `BellmanFord.run(..., return_series=True)`: the Series is now named `path_length` and its index `vertex_idx`, as for `Dijkstra`
- `Dijkstra`, `BellmanFord` and `BFS` now share their graph building and their handling of the vertex labels. The vertex renumbering of `permute=True` is done with NumPy instead of pandas merges: building a permuted graph is about 35% faster (2M edges)

### Tooling
- [ruff](https://github.com/astral-sh/ruff) replaces black (formatting) and adds linting (pyflakes, bugbear, pyupgrade, isort rules); [ty](https://github.com/astral-sh/ty) replaces pyright. Both run as pre-commit hooks and in the test workflow
- Each wheel built by cibuildwheel is now tested before the upload (`scripts/wheel_smoke_test.py`): every compiled module is imported and each family of algorithms is run

### Packaging
- The runtime dependencies are now only NumPy and pandas: `setuptools`, `setuptools_scm` and `Cython` are only needed to build the package, and were installed with it
- New `polars` extra (`pip install edsger[polars]`). The `test` extra no longer pins `scipy<1.11`

## Version 0.2.0 (2026-11-13)

### Performance Improvements
- **Dijkstra about 2x faster on road networks**: 2.45s to 1.24s on the USA DIMACS network (Linux, i9-12900H), both with and without decrease-key (`lazy=True`/`lazy=False`). Path lengths are bit-identical to the previous version.
- New inline 4-ary heap (`pq_4ary_inline.pxd`) used by `dijkstra.pyx` and `dijkstra_nodec.pyx`: keys stored in the heap nodes, branch-free selection of the smallest child, sentinel keys, hole-based sifts, heap operations inlined into the main loop
- Prefetching of the adjacency data of the next vertices to be scanned (heap root and its children)
- No per-vertex state array anymore: the path length array is the output array, written in place
- `# cython:` compiler directives moved before the module docstring in all the Cython modules: they were ignored by Cython where they were, so bounds checking was still active. BFS and Bellman-Ford are about 18% faster (E and NY DIMACS networks)
- The Linux wheels are now built with Clang instead of GCC: Dijkstra is about 8% faster on the USA DIMACS network (1.08s against 1.18s with GCC 14, i9-12900H, same flags)

### Bug Fixes
- The Linux wheels crashed at import time with an illegal instruction on the CPUs without AVX-512: the wheels were built with `-march=native`, so for the CPU of the build machine. The wheels built with cibuildwheel (Linux, macOS) now only use the baseline instruction set of the architecture. Builds from source still use `-march=native`
- Fixed a heap overflow (memory corruption) of the lazy Dijkstra on dense graphs, where the number of heap entries can exceed the vertex count: the heap now grows when needed
- Negative vertex indices without `permute=True` now raise a `ValueError` when the graph is built, instead of silently producing wrong results
- `compute_path` (and so `get_path`) now raises an `IndexError` for an out-of-bounds vertex index, instead of returning an empty path
- `get_path` on a graph built with `permute=True` (`Dijkstra`, `BellmanFord`, `BFS`): it now returns the right path after `run(..., return_series=True)`, supports negative vertex labels, uses a memory that does not depend on the largest label, and raises a `ValueError` for a vertex that is not in the graph
- `get_vertices` (`Dijkstra`, `BFS`) raised a `KeyError` when the graph was built with custom column names. `BellmanFord` now has this method too
- `check_edges=True` now accepts Polars dataframes, in the four classes: it used to raise a `TypeError` asking for a pandas dataframe
- `Dijkstra.run` with `termination_nodes` and `return_series=True`: the Series is now indexed by the termination nodes, instead of 0, 1, 2... when `permute` is False
- `HyperpathGenerating`: `run` accepts integer volumes and NumPy integers as vertices. Invalid arguments (unknown vertex, negative volume, origins and volumes of different lengths, unknown orientation) now raise a `TypeError` or a `ValueError` with a message, instead of a bare `AssertionError`
- Typo in the error message for an invalid `orientation` ("'in' on 'out'")
- Negative vertex labels (`permute=True`) with Arrow and Polars dataframes were converted to unsigned integers and silently became labels around 4.29 billion. They are now kept, as with NumPy-backed pandas dataframes
- Negative vertex labels (`permute=True`): `run` can now start from a vertex with a negative label, and `termination_nodes` can contain negative labels. `run` raises a `ValueError` asking for `return_series=True` instead of returning an array in which the negative labels wrapped around
- `Dijkstra.run`: a negative termination node without `permute` raises the documented `ValueError` instead of an `OverflowError`
- `BFS` raises a `ValueError` when the sentinel value is also a vertex label
- `HyperpathGenerating.run` now works with pandas 3: the edge volumes were written in place in a dataframe column, which is read-only with copy-on-write
- No more deprecation warnings with pandas 3: the `inplace=True` keyword of the dataframe methods is not used anymore

### Input Validation
- `Dijkstra` now always rejects negative and NaN edge weights with a `ValueError` when the graph is built, whatever the value of `check_edges`. The algorithm is not valid with negative weights; use `BellmanFord` instead
- The Cython functions that can be called from Python (`dijkstra`, `dijkstra_nodec`, `bellman_ford`, `bfs`, `spiess_florian`, `path_tracking`) now check their arguments explicitly, since bounds checking is disabled: `IndexError` for a vertex index out of bounds, `ValueError` for inconsistent array lengths
- The lazy Dijkstra routines stop with a `ValueError` when called directly on a graph with negative weights on which they would not terminate
- New `edsger.commons.validate_graph(indptr, indices, data=None, nonnegative=True)`: optional full check of a graph in CSR/CSC format (pointers, indices, weights), in linear time (35 ms on the USA network). The algorithms do not call it: it is meant to be run once on arrays that do not come from `edsger.path`, before any number of runs

### Internal
- Benchmark plot (`scripts/plot_benchmark_comparison.py`): the whiskers go from the best run to the slowest one (they used to extend below the best run), the date is the one of the benchmark runs, the library versions are shown, and the processor model is recorded in the results by `benchmark_comparison_os.py` instead of being hard-coded in the plot script
- `dijkstra.pyx` and `dijkstra_nodec.pyx` now share their code: both include `dijkstra_core.pxi` (algorithm, public functions, embedded tests), compiled with a constant `LAZY` set to 0 or 1. The heap has a single pair of sift functions, with or without decrease-key. No change in speed or results
- Removed the `pq_4ary_nodec_0b` module, which was not used anymore
- cython-lint also runs on `.pxi` files (pre-commit, CI)

## Version 0.1.7 (2026-01-05)

### Performance Improvements
- **Major Windows optimization**: Dijkstra performance on Windows improved by 2.2x (6.0s to 2.75s on USA DIMACS network)
- **Windows/Linux gap reduced**: From 2.4x to just 1.07x (7% difference)
- Added memory prefetching to heap operations (`_min_heapify`, `_decrease_key_from_node_index`)
- Extended `prefetch_compat.h` with branch prediction macros and additional prefetch hints (T1, T2, NTA)
- Added `/Qspectre-` flag to MSVC compiler for benchmark builds

### Python Version Support
- **Added**: Python 3.14 support
- **Removed**: Python 3.9 support
- Supported versions: 3.10, 3.11, 3.12, 3.13, 3.14

### Bug Fixes
- Fixed graph-tool API compatibility (explicit `topology` submodule import)

### Type Checking
- Added `.pyi` stub files for all Cython modules to support static type checkers (pyright, ty)

### Build & CI
- Updated cibuildwheel to >=3.0.0
- Updated GitHub Actions to setup-python@v5
- Pinned benchmark script dependencies

## Version 0.1.6 (2025-10-12)

### New Features
- Added Breadth-First Search (BFS) algorithm
- BFS class with configurable sentinel value for unreachable vertices
- Full test coverage against SciPy implementation

## Version 0.1.5 (2025-08-22)

### New Features
- Added Bellman-Ford algorithm with negative cycle detection
- Support for both CSR and CSC graph formats

### Technical Improvements
- Parallel edge handling with automatic minimum weight selection

## Version 0.1.4 (2025-08-05)

### Build & CI
- Windows Server 2019 runner retired, updated CI configuration
- Test coverage and documentation action setup
- Actions now run on release creation

## Version 0.1.3 (2025-06-27)

### New Features
- Early termination support for Dijkstra (stop when target nodes are reached)
- Returns path length only for termination nodes in early termination case

### Performance Improvements
- Added prefetching for single-source shortest path

### Documentation
- Added early termination section to documentation
- Improved small example in README

## Version 0.1.2 (2025-06-22)

### Performance Improvements
- Cross-platform prefetching compatibility header using SSE intrinsics on x86/x64, ARM intrinsics on ARM64
- Applied prefetching to Dijkstra algorithm

### Build & CI
- Fixed PyPI wheel publishing artifact naming
- Added Codecov coverage reporting and badge

## Version 0.1.1 (2025-06-22)

### Performance Improvements
- Added memory prefetching headers and functions
- Prefetch hints in edge iteration loops for `compute_sssp` and `compute_sssp_w_path`
- Added LTO flags (Link Time Optimization)
- Added `noexcept` declarations to priority queue function signatures

### Build & CI
- Added support for Python 3.9-3.13
- Skip i686 architecture builds
- Fixed cython-lint command for Windows compatibility

### Code Quality
- Added black code formatter
- Added cython-lint for Cython code quality enforcement
- Fixed all cython-lint violations

## Version 0.1.0 (2025-06-18)

- Major version bump
- Documentation moved to ReadTheDocs
- Updated GitHub Actions

## Version 0.0.x (2022-11-26 to 2025-02-03)

Initial development releases including:

- Core Dijkstra's algorithm implementation in Cython
- CSR (Compressed Sparse Row) graph representation
- Path tracking support
- Basic test suite
- PyPI package setup
