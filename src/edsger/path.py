"""
Path-related classes: shortest paths, traversals and transit assignment.

The classes are defined in the modules `edsger.shortest_path`,
`edsger.pair`, `edsger.traversal` and `edsger.transit`, and are importable
from here, their public location.
"""

from edsger._graph import OUTPUT_TYPES, VertexResult
from edsger.pair import AStar, BidirectionalDijkstra
from edsger.shortest_path import BellmanFord, Dijkstra
from edsger.transit import HyperpathGenerating
from edsger.traversal import BFS, DFS

__all__ = [
    "AStar",
    "BFS",
    "BellmanFord",
    "BidirectionalDijkstra",
    "DFS",
    "Dijkstra",
    "HyperpathGenerating",
    "OUTPUT_TYPES",
    "VertexResult",
]

# The public location of the classes, used by pickle and by the documentation:
# the instances pickled by the versions where the classes were defined here
# are loaded by this version, and conversely
for _cls in (
    AStar,
    BFS,
    BellmanFord,
    BidirectionalDijkstra,
    DFS,
    Dijkstra,
    HyperpathGenerating,
):
    _cls.__module__ = __name__
del _cls
