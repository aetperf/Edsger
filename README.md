
[![Tests Status](https://github.com/aetperf/edsger/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/aetperf/Edsger/actions/workflows/tests.yml)
[![codecov](https://codecov.io/gh/aetperf/edsger/branch/main/graph/badge.svg)](https://codecov.io/gh/aetperf/edsger)
[![Documentation Status](https://readthedocs.org/projects/edsger/badge/?version=latest)](https://edsger.readthedocs.io/en/latest/?badge=latest)
[![PyPI version](https://img.shields.io/pypi/v/edsger.svg?refresh=1)](https://pypi.org/project/edsger/)
[![Downloads](https://static.pepy.tech/badge/edsger)](https://pepy.tech/project/edsger)
[![Python versions](https://img.shields.io/pypi/pyversions/edsger.svg)](https://pypi.org/project/edsger/)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![Cython lint: cython-lint](https://img.shields.io/badge/cython--lint-enabled-brightgreen.svg)](https://github.com/MarcoGorelli/cython-lint)
[![ty](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ty/main/assets/badge/v0.json)](https://github.com/astral-sh/ty)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

# Edsger

*Graph algorithms in Cython*

Edsger is a Python library of graph algorithms for directed graphs, written in [Cython](https://cython.org/). A graph is given as a dataframe of edges, from [pandas](https://pandas.pydata.org/) or [Polars](https://pola.rs/), and the results come back as [NumPy](https://numpy.org/) arrays, pandas Series or Polars DataFrames.

Edsger also does transit assignment: it builds a frequency-based transit network from a [GTFS](https://gtfs.org) feed and loads a demand matrix on it with the optimal strategies of Spiess and Florian.

| Family | Classes |
|---|---|
| Shortest paths | `Dijkstra`, `BellmanFord`, `AStar`, `BidirectionalDijkstra` |
| Traversal and components | `BFS`, `DFS`, `ConnectedComponents` |
| Spanning trees and centrality | `MinimumSpanningTree`, `Centrality` (PageRank, HITS, Katz) |
| Transit assignment | `HyperpathGenerating` (Spiess and Florian's optimal strategies), `gtfs.from_gtfs`, `TransitNetwork` |

Documentation: [https://edsger.readthedocs.io/en/latest/](https://edsger.readthedocs.io/en/latest/)

## Installation

```bash
pip install edsger
```

Edsger requires Python 3.11 or later. Wheels are published for Linux, Windows and macOS, on x86_64 and ARM64, including the free-threaded builds of CPython 3.14 and 3.15.

## Example

```python
import pandas as pd

from edsger import Dijkstra

edges = pd.DataFrame(
    {
        "tail": [0, 0, 1, 2, 2, 3],
        "head": [1, 2, 2, 3, 4, 4],
        "weight": [1.0, 4.0, 2.0, 1.5, 3.0, 1.0],
    }
)

dijkstra = Dijkstra(edges)
dijkstra.run(vertex_idx=0)
```

    array([0. , 1. , 3. , 4.5, 5.5])

The result is the length of the shortest path from vertex 0 to each vertex of the graph. The graph is built once, and `run` can be called any number of times with different vertices. With `path_tracking=True`, the paths themselves can be retrieved.

```python
dijkstra.run(vertex_idx=0, path_tracking=True)
dijkstra.get_path(vertex_idx=4)
```

    array([4, 3, 2, 1, 0], dtype=uint32)

The other classes are described in the [quick start](https://edsger.readthedocs.io/en/latest/quickstart.html).

## Transit assignment

`edsger.gtfs.from_gtfs` builds a transit network from a GTFS feed, the format in which transit agencies publish their timetables, for a date and a time period. The trips are grouped into lines, each with its travel times and its frequency. With zones, `assign` loads an origin-destination demand matrix and returns the edges of the network with their volume.

The feed is a zip file, a directory or a dict of DataFrames. Here it is the small network of Spiess and Florian's paper, with four stops and four lines:

```python
import pandas as pd

from edsger.gtfs import from_gtfs
from edsger.networks import create_sf_gtfs

zones = pd.DataFrame(
    {"zone_id": ["north", "south"], "lon": [0.0, 0.0], "lat": [-0.002, 0.032]}
)
net = from_gtfs(
    create_sf_gtfs(), date="2026-01-05", start="07:00", end="09:00", zones=zones
)

demand = pd.DataFrame(
    {"origin": ["north"], "destination": ["south"], "volume": [120.0]}
)
loaded = net.assign(demand)
loaded.loc[
    loaded["kind"] == "ride", ["line_id", "from_stop_id", "to_stop_id", "volume"]
]
```

       line_id from_stop_id to_stop_id  volume
    6    1:0:0            A          B    60.0
    7    2:0:0            A          X    60.0
    8    2:0:0            X          Y    60.0
    9    3:0:0            X          Y     0.0
    10   3:0:0            Y          B    10.0
    11   4:0:0            Y          B    50.0

The 120 passengers are split between the lines according to their frequencies and travel times. On the GTFS feed of the Boston area (7,000 stops, 431 lines in the morning peak), the network is built in about 4 seconds, and 2,000 origin-destination pairs between 200 zones are assigned in about 2 seconds. See the [transit guide](https://edsger.readthedocs.io/en/latest/guide/transit.html).

## Performance

Dijkstra's algorithm takes 1.1 seconds on the USA road network of the [9th DIMACS implementation challenge](https://archive.dimacs.rutgers.edu/Workshops/Challenge9/), which has 23.9 million vertices and 57.7 million edges.

<img src="https://raw.githubusercontent.com/aetperf/edsger/release/docs/source/assets/dijkstra_benchmark_comparison.png" alt="Run time of Dijkstra's algorithm on the USA road network, for Edsger, SciPy, graph-tool, NetworKit, igraph and rustworkx" width="700">

Single-source shortest paths from one vertex of the USA road network, best of 5 runs on Linux, with the Edsger wheel from PyPI. The method, the versions and two smaller networks are given in the [benchmarks](https://edsger.readthedocs.io/en/latest/benchmarks.html) page.

## AI coding assistants

An [agent skill](plugins/edsger/skills/edsger/SKILL.md) helps AI coding assistants use Edsger correctly. In Claude Code:

```text
/plugin marketplace add aetperf/Edsger
/plugin install edsger@edsger
```

The documentation is also available as [llms.txt](https://edsger.readthedocs.io/en/latest/llms.txt) and [llms-full.txt](https://edsger.readthedocs.io/en/latest/llms-full.txt).

## Contributing

Bug reports and pull requests are welcome on [GitHub](https://github.com/aetperf/Edsger/issues). See the [contributing](https://edsger.readthedocs.io/en/latest/contributing.html) page for the development setup.

## License

Edsger is distributed under the MIT License, see the [LICENSE](https://github.com/aetperf/Edsger/blob/release/LICENSE) file.

## Contact

François Pacull, [francois.pacull@architecture-performance.fr](mailto:francois.pacull@architecture-performance.fr)
