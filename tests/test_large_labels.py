"""Vertex labels which do not fit in uint32 (or int32 for the predecessors), and
the guards of the uint32 graph arrays.

py.test tests/test_large_labels.py
"""

import numpy as np
import pandas as pd
import pytest

from edsger.path import BFS, DFS, AStar, Dijkstra
from edsger.path_tracking import compute_path
from edsger.star import convert_graph_to_csr_float64

LARGE = 5_000_000_000  # larger than the uint32 maximum


@pytest.fixture
def edges():
    return pd.DataFrame({"tail": [0, LARGE], "head": [LARGE, 7], "weight": [1.0, 2.0]})


def test_dijkstra_large_labels(edges):
    sp = Dijkstra(edges, permute=True)
    dist = sp.run(0, path_tracking=True, output="pandas")
    assert isinstance(dist, pd.Series)
    assert dist.to_dict() == {0: 0.0, 7: 3.0, LARGE: 1.0}

    path = sp.get_path(7)
    assert path is not None
    assert path.dtype == np.int64
    np.testing.assert_array_equal(path, [7, LARGE, 0])
    np.testing.assert_array_equal(sp.path_links, [0, LARGE, 0])


def test_dijkstra_large_labels_numpy_output(edges):
    sp = Dijkstra(edges, permute=True)
    with pytest.raises(ValueError, match="larger than"):
        sp.run(0)


def test_large_labels_without_permute(edges):
    with pytest.raises(ValueError, match="permute=True"):
        Dijkstra(edges)


@pytest.mark.parametrize("algorithm", [BFS, DFS])
def test_predecessors_large_labels(edges, algorithm):
    search = algorithm(edges[["tail", "head"]], permute=True)
    pred = search.run(0, path_tracking=True, output="pandas")
    assert pred.to_dict() == {0: search.UNREACHABLE, 7: LARGE, LARGE: 0}
    np.testing.assert_array_equal(search.get_path(7), [7, LARGE, 0])


@pytest.mark.parametrize("algorithm", [BFS, DFS])
def test_predecessors_labels_above_int32(algorithm):
    """The labels fit in uint32 but not in the int32 predecessors."""
    label = 3_000_000_000
    edges = pd.DataFrame({"tail": [0, label], "head": [label, 7]})
    search = algorithm(edges, permute=True)
    pred = search.run(0, output="pandas")
    assert pred.to_dict() == {0: search.UNREACHABLE, 7: label, label: 0}


def test_dfs_order_large_labels(edges):
    search = DFS(edges[["tail", "head"]], permute=True)
    search.run(0, output="pandas")
    order = search.get_order()
    np.testing.assert_array_equal(order, [0, LARGE, 7])


def test_astar_heuristic_array_large_labels(edges):
    sp = AStar(edges, permute=True)
    with pytest.raises(ValueError, match="pandas Series"):
        sp.run(0, 7, heuristic=np.zeros(3))


def test_compute_path_cycle():
    """Links with a cycle and no root: the path has no end."""
    with pytest.raises(ValueError, match="cycle"):
        compute_path(np.array([1, 2, 0], dtype=np.uint32), 0)


@pytest.mark.parametrize("tail", [-1, -(2**32) + 1])
def test_star_negative_index(tail):
    """A negative index must not wrap to a valid uint32 index."""
    edges = pd.DataFrame({"t": [tail], "h": [0], "w": [1.0]})
    with pytest.raises(ValueError, match="non-negative"):
        convert_graph_to_csr_float64(edges, "t", "h", "w", 3)
