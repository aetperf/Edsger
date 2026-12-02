---
name: edsger
description: Write Python code with Edsger, a fast graph library for directed graphs given as pandas or Polars dataframes of edges. Use it for shortest paths (Dijkstra, Bellman-Ford, A*, bidirectional Dijkstra), origin-destination matrices, routing on road networks, BFS/DFS traversals, connected components, minimum spanning trees, PageRank/HITS/Katz centrality, and frequency-based transit assignment (Spiess & Florian hyperpaths). Prefer it to NetworkX or scipy.sparse.csgraph for large graphs.
---

# Edsger

Edsger (`pip install edsger`, `import edsger`) runs graph algorithms written in Cython on a graph built once from a dataframe of edges. It is typically 2 to 3 times faster than `scipy.sparse.csgraph` for Dijkstra, and much faster than NetworkX.

Documentation: https://edsger.readthedocs.io

## Choosing the class

| Problem | Class | Call |
|---|---|---|
| Path lengths from one vertex to all the others (non-negative weights) | `Dijkstra` | `run(vertex_idx)` |
| From all the vertices to one target | `Dijkstra(..., orientation="in")` | `run(vertex_idx=target)` |
| Several sources, origin-destination matrix | `Dijkstra` | `run_many(sources, termination_nodes=targets)` |
| Negative weights, negative cycle detection | `BellmanFord` | `run(vertex_idx)` |
| One path between two vertices | `BidirectionalDijkstra` | `run(source, target)` |
| Same, with coordinates or a lower bound of the distance to the target | `AStar` | `set_coordinates(...)`, `run(source, target)` |
| Unweighted reachability, hop counts, traversal order | `BFS`, `DFS` | `run(vertex_idx)` |
| Weakly or strongly connected components | `ConnectedComponents` | `run(connection="weak" \| "strong")` |
| Minimum spanning forest (graph seen as undirected) | `MinimumSpanningTree` | `run()` |
| PageRank, HITS, Katz | `Centrality` | `pagerank()`, `hits()`, `katz()` |
| Transit assignment on a frequency-based network | `HyperpathGenerating` | `run(origin, destination, volume)` |

All of them are imported from the package: `from edsger import Dijkstra`.

## The input: a dataframe of directed edges

One row per directed edge, with integer `tail` (start) and `head` (end) vertices and a float `weight`. Other column names are passed with the `tail`, `head` and `weight` arguments. pandas (NumPy or Arrow dtypes) and Polars dataframes are accepted.

```python
import numpy as np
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
dist = dijkstra.run(vertex_idx=0)
assert np.allclose(dist, [0.0, 1.0, 3.0, 4.5, 5.5])
```

Rules that are easy to get wrong:

- **The graphs are directed.** For an undirected graph, give each edge in both directions (concatenate the dataframe with a copy where `tail` and `head` are swapped). Only `MinimumSpanningTree` treats the edges as undirected.
- **Vertex identifiers are integers.** The NumPy results are indexed by identifier: with identifiers up to 1004, the array has 1005 elements. When the identifiers are sparse, very large (over 2**31) or negative, pass `permute=True`: the vertices are renumbered internally, and the arguments and results keep the original identifiers. With negative identifiers, use `output="pandas"` or `output="polars"`.
- **String or other labels:** map them to integers first, e.g. with `pd.factorize` on the concatenation of the two columns, and keep the mapping to read the results back.
- **Weights:** `Dijkstra`, `AStar` and `BidirectionalDijkstra` reject negative and NaN weights. Use `BellmanFord` for negative weights. With parallel edges, the smallest weight is kept.
- **Unreachable vertices** have a path length of `inf` (or the largest float64 with `return_inf=False`).

## Build once, run many times

Building the graph is the expensive step: create the object once and call `run` for every query. Do not rebuild the graph inside a loop.

```python
for source in [0, 1, 2]:
    dist = dijkstra.run(vertex_idx=source)
```

For many sources, `run_many` runs them in parallel threads (`n_jobs`, all the CPUs by default) and returns one row per source. With `termination_nodes`, each row has one column per target and the search stops early, which is how to compute an origin-destination matrix:

```python
od = dijkstra.run_many([0, 1], termination_nodes=[3, 4], output="pandas")
assert od.loc[0, 4] == 5.5 and od.loc[1, 3] == 3.5
```

`output="pandas"` gives a DataFrame indexed by origin with one column per destination; `output="polars"` gives a long DataFrame with `origin`, `destination` and `path_length` columns.

A built graph can be pickled and loaded ready to run, with the same Edsger version.

## Results as pandas or Polars

`run` returns a NumPy array by default. `output="pandas"` returns a Series named `path_length` indexed by `vertex_idx`; `output="polars"` returns a DataFrame with these two columns.

```python
series = dijkstra.run(vertex_idx=0, output="pandas")
assert series.name == "path_length" and series[4] == 5.5
```

## Paths

`run(..., path_tracking=True)` keeps the shortest path tree. Then `get_path(v)` returns the vertices from `v` back to the source (reverse travel order with `orientation="out"`, travel order with `orientation="in"`), and `get_path_edges(v)` returns the edges of the path in travel order, with the input columns.

```python
dijkstra.run(vertex_idx=0, path_tracking=True)
assert dijkstra.get_path(vertex_idx=4).tolist() == [4, 3, 2, 1, 0]
path_edges = dijkstra.get_path_edges(vertex_idx=4)
assert path_edges["weight"].sum() == 5.5
```

## Between two vertices

`BidirectionalDijkstra` and `AStar` keep their working arrays between runs, so a query only costs time for the part of the graph it explores. They are the right choice for many point-to-point queries on a large network; `Dijkstra.run` initializes one value per vertex on every call.

```python
from edsger import AStar, BidirectionalDijkstra

bidir = BidirectionalDijkstra(edges)
assert bidir.run(source=0, target=4, path_tracking=True) == 5.5
assert bidir.get_path().tolist() == [0, 1, 2, 3, 4]  # travel order

astar = AStar(edges)
heuristic = np.array([5.0, 4.0, 2.0, 1.0, 0.0])  # lower bounds of the distance to 4
assert astar.run(source=0, target=4, heuristic=heuristic) == 5.5
```

On a road network, `astar.set_coordinates(nodes, x="x", y="y", metric="haversine")`, with `nodes` a DataFrame indexed by vertex identifier (longitude and latitude in degrees), or `metric="euclidean"`, builds the heuristic from the vertex coordinates, scaled so that it never overestimates the path length. The `AStar` and `BidirectionalDijkstra` objects can be shared between threads.

## Negative weights

```python
from edsger import BellmanFord

edges_neg = pd.DataFrame(
    {
        "tail": [0, 0, 1, 1, 2, 3],
        "head": [1, 2, 2, 3, 3, 4],
        "weight": [1.0, 4.0, -2.0, 5.0, 1.0, 3.0],
    }
)
assert np.allclose(BellmanFord(edges_neg).run(vertex_idx=0), [0.0, 1.0, -1.0, 0.0, 3.0])
```

A negative cycle raises `ValueError` (unless `detect_negative_cycles=False`); `has_negative_cycle()` tells whether the last run found one.

## Traversals, components, spanning trees, centrality

```python
from edsger import BFS, Centrality, ConnectedComponents, MinimumSpanningTree

bfs = BFS(edges)
bfs.run(
    vertex_idx=0, path_tracking=True
)  # predecessors, BFS.UNREACHABLE for unreached vertices
assert bfs.get_path(vertex_idx=4).tolist() == [4, 2, 0]  # fewest edges

labels = ConnectedComponents(edges).run(connection="strong")  # one label per vertex

mst = MinimumSpanningTree(edges)
forest = mst.run()  # edges of the minimum spanning forest
assert mst.total_weight == 5.5 and mst.n_trees == 1

ranks = Centrality(edges).pagerank(output="pandas")  # unweighted unless weight="weight"
assert abs(ranks.sum() - 1.0) < 1e-9
```

`Centrality` also has `hits()` (hubs, authorities) and `katz(alpha=...)`, and raises `ConvergenceError` when the iterations do not converge within `max_iter`.

## Transit assignment (Spiess & Florian)

`HyperpathGenerating` computes optimal strategies on a frequency-based transit network and assigns a demand to it. Each edge has a travel time `trav_time` and a frequency `freq`, **in vehicles per unit of travel time** (with times in seconds and a bus every 10 minutes: `freq = 1 / 600`). The expected waiting time at a stop is `1 / freq`, summed over the attractive lines: `1 / (f1 + f2 + ...)`. This is the full headway, as with exponentially distributed headways; for regular headways and travellers arriving at random (the convention of Spiess and Florian, waiting half the headway), give the boarding edges **twice** the line frequency, as `create_sf_network` does. Edges without waiting (riding, alighting, walking) have `freq = np.inf`.

The network is modelled with one vertex per stop and one boarding/alighting vertex per line at each stop: boarding edges carry the line frequency, the in-vehicle edges carry the ride time.

```python
from edsger import HyperpathGenerating

transit = pd.DataFrame(
    {
        "tail": [0, 0, 1],
        "head": [2, 1, 2],
        "trav_time": [25.0, 7.0, 10.0],  # minutes
        "freq": [1 / 12, 1 / 12, 1 / 6],  # one vehicle every 12, 12 and 6 minutes
    }
)
hp = HyperpathGenerating(transit)
hp.run(origin=0, destination=2, volume=100.0)  # returns None
assert np.allclose(hp.u_i_vec, [30.0, 16.0, 0.0])  # expected time to the destination
assert np.allclose(hp.edges["volume"], [50.0, 50.0, 50.0])  # edge volumes
```

- One destination per run; several origins with one volume each: `run(origin=[0, 1], destination=2, volume=[100.0, 50.0])`. For an origin-destination matrix, loop over the destinations and add up the volumes.
- `u_i_vec[v]` is the expected travel time from `v` to the destination, waiting included. The volumes are in the `volume` column of `hp.edges`.
- `edsger.networks.create_sf_network()` builds the network of the original paper, as a complete example of stops, lines and transfers (with the doubled frequencies: 27.75 minutes from A to B).

## Coming from NetworkX or SciPy

| NetworkX / SciPy | Edsger |
|---|---|
| `nx.single_source_dijkstra_path_length(G, s)` | `Dijkstra(edges).run(vertex_idx=s)` |
| `nx.shortest_path_length(G, s, t, weight="w")` | `BidirectionalDijkstra(edges, weight="w").run(s, t)` |
| `nx.astar_path_length(G, s, t, heuristic)` | `AStar(edges).run(s, t, heuristic=h)` |
| `scipy.sparse.csgraph.dijkstra(A, indices=sources)` | `Dijkstra(edges).run_many(sources)` |
| `scipy.sparse.csgraph.connected_components(A, connection="strong")` | `ConnectedComponents(edges).run(connection="strong")` |
| `nx.pagerank(G)` | `Centrality(edges).pagerank()` |

To convert a NetworkX graph: `nx.to_pandas_edgelist(G, source="tail", target="head")`, with integer nodes (e.g. `nx.convert_node_labels_to_integers(G)`), and both directions for an undirected graph. To convert a SciPy CSR matrix `A`: `coo = A.tocoo(); pd.DataFrame({"tail": coo.row, "head": coo.col, "weight": coo.data})`.
