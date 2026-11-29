"""Removal of the parallel edges with NumPy, against a pandas groupby."""

import numpy as np
import pandas as pd
import pytest

from edsger._graph import _dedup_sorted_edges
from edsger.path import Dijkstra


def groupby_reference(edges, weight):
    grouped = edges.groupby(["tail", "head"], as_index=False)
    if weight is None:
        return grouped.first()
    return grouped["weight"].min()


def random_edges(rng, n, n_vertices, dtype, offset=0):
    return pd.DataFrame(
        {
            "tail": rng.integers(0, n_vertices, n).astype(dtype) + dtype(offset),
            "head": rng.integers(0, n_vertices, n).astype(dtype) + dtype(offset),
            "weight": rng.integers(0, 5, n).astype(np.float64),  # many ties
        }
    )


@pytest.mark.parametrize("weighted", [True, False])
@pytest.mark.parametrize(
    "dtype, offset",
    [
        (np.int64, 0),
        (np.int32, 0),
        (np.uint32, 0),
        (np.uint64, 0),
        (np.int64, -50),  # negative labels
        (np.int64, 2**62),  # labels too large for a single int64 key
        (np.uint64, 2**63 + 5),  # labels beyond the int64 range
    ],
)
@pytest.mark.parametrize("n", [0, 1, 2, 500])
def test_same_as_groupby(weighted, dtype, offset, n):
    rng = np.random.default_rng(n)
    edges = random_edges(rng, n, 30, dtype, offset)
    if not weighted:
        edges = edges[["tail", "head"]]
    weight = "weight" if weighted else None
    result = _dedup_sorted_edges(edges, "tail", "head", weight)
    pd.testing.assert_frame_equal(result, groupby_reference(edges, weight))


def test_large_labels_spread():
    """Labels spread over the int64 range: lexsort fallback."""
    edges = pd.DataFrame(
        {
            "tail": np.array([2**62, -(2**62), 2**62, 0], dtype=np.int64),
            "head": np.array([-(2**62), 2**62, -(2**62), 1], dtype=np.int64),
            "weight": [3.0, 1.0, 2.0, 4.0],
        }
    )
    result = _dedup_sorted_edges(edges, "tail", "head", "weight")
    pd.testing.assert_frame_equal(result, groupby_reference(edges, "weight"))


def test_unweighted_keeps_first_edge_with_extra_column():
    edges = pd.DataFrame(
        {"tail": [1, 0, 1, 1], "head": [2, 1, 2, 2], "other": [10, 20, 30, 40]}
    )
    result = _dedup_sorted_edges(edges, "tail", "head", None)
    expected = pd.DataFrame({"tail": [0, 1], "head": [1, 2], "other": [20, 10]})
    pd.testing.assert_frame_equal(result, expected)


def test_sorted_unique_is_not_copied():
    edges = pd.DataFrame(
        {"tail": [0, 0, 1, 2], "head": [1, 3, 0, 0], "weight": [1.0, 2.0, 3.0, 4.0]}
    )
    assert _dedup_sorted_edges(edges, "tail", "head", "weight") is edges


def test_sorted_unique_index_is_reset():
    edges = pd.DataFrame(
        {"tail": [0, 1], "head": [1, 0], "weight": [1.0, 2.0]}, index=[5, 7]
    )
    result = _dedup_sorted_edges(edges, "tail", "head", "weight")
    assert isinstance(result.index, pd.RangeIndex)
    assert result.index.start == 0
    pd.testing.assert_frame_equal(result, groupby_reference(edges, "weight"))


def test_unsorted_index_is_reset():
    edges = pd.DataFrame(
        {"tail": [1, 0, 1], "head": [0, 1, 0], "weight": [2.0, 1.0, 0.5]},
        index=[9, 3, 4],
    )
    result = _dedup_sorted_edges(edges, "tail", "head", "weight")
    pd.testing.assert_frame_equal(result, groupby_reference(edges, "weight"))


@pytest.mark.parametrize("permute", [False, True])
def test_dijkstra_with_parallel_edges(permute):
    rng = np.random.default_rng(0)
    edges = random_edges(rng, 2000, 200, np.int64)
    sp = Dijkstra(edges, permute=permute)
    pd.testing.assert_frame_equal(sp.edges.reset_index(drop=True), sp.edges)
    expected = groupby_reference(edges, "weight")
    if not permute:
        pd.testing.assert_frame_equal(sp.edges, expected, check_dtype=False)
    assert sp._n_edges == len(expected)


@pytest.mark.parametrize("orientation", ["out", "in"])
@pytest.mark.parametrize("weighted", [True, False])
@pytest.mark.parametrize("permute", [False, True])
def test_edges_rebuilt_from_compressed_graph(orientation, weighted, permute):
    """The edges are not stored: they are rebuilt from the CSR/CSC arrays."""
    from edsger.path import BFS

    rng = np.random.default_rng(1)
    edges = random_edges(rng, 3000, 300, np.int64, offset=10)
    expected = groupby_reference(edges, "weight" if weighted else None)
    if weighted:
        graph = Dijkstra(edges, orientation=orientation, permute=permute)
    else:
        expected = expected[["tail", "head"]]
        graph = BFS(edges[["tail", "head"]], orientation=orientation, permute=permute)
    assert "_edges" not in graph.__dict__
    assert graph._edge_frame is None
    result = graph.edges
    assert result["tail"].dtype == np.uint32
    if permute:
        labels = graph.get_vertices()
        result = result.assign(
            tail=labels[result["tail"].to_numpy()],
            head=labels[result["head"].to_numpy()],
        )
    pd.testing.assert_frame_equal(result, expected, check_dtype=False)
    # a copy, not a view on the internal arrays
    result = graph.edges
    result.iloc[0, 0] = 99
    assert graph.edges.iloc[0, 0] != 99
