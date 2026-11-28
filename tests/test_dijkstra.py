"""Tests for dijkstra.pyx.

py.test tests/test_dijkstra.py
"""

import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_array
from scipy.sparse.csgraph import dijkstra as scipy_dijkstra

from edsger.dijkstra import (
    compute_sssp_01,
    compute_sssp_02,
    compute_stsp_01,
    compute_stsp_02,
)
from edsger.path import BFS, BellmanFord, Dijkstra


def test_compute_sssp_01():
    compute_sssp_01()


def test_compute_stsp_01():
    compute_stsp_01()


def test_compute_sssp_02():
    compute_sssp_02()


def test_compute_stsp_02():
    compute_stsp_02()


@pytest.mark.parametrize("lazy", [True, False])
@pytest.mark.parametrize("heap_length_ratio", [1.0, 0.01])
def test_dense_graph_heap_growth(lazy, heap_length_ratio):
    """On a dense graph, the lazy heap holds several entries per vertex and
    exceeds the vertex count: the heap must grow instead of overflowing."""
    rng = np.random.default_rng(124)
    n, degree = 300, 150
    edges = pd.DataFrame(
        {
            "tail": np.repeat(np.arange(n), degree),
            "head": rng.integers(0, n, n * degree),
            "weight": rng.random(n * degree) * 100.0,
        }
    )
    edges = edges.groupby(["tail", "head"], as_index=False).weight.min()
    graph = csr_array(
        (edges["weight"].values, (edges["tail"].values, edges["head"].values)),
        shape=(n, n),
    )
    path_lengths_ref = scipy_dijkstra(graph, directed=True, indices=0)

    sp = Dijkstra(edges, orientation="out", lazy=lazy)
    path_lengths = sp.run(vertex_idx=0, heap_length_ratio=heap_length_ratio)

    np.testing.assert_array_equal(path_lengths, path_lengths_ref)


NEGATIVE_LABEL_EDGES = {
    "tail": [0, -1, 1],
    "head": [1, 2, 2],
    "weight": [1.0, 1.0, 1.0],
}


@pytest.mark.parametrize("algo", [Dijkstra, BellmanFord, BFS])
def test_negative_vertex_index(algo):
    """Vertex indices are used without bounds checking: negative ones must be
    rejected when the graph is built without re-indexing the vertices."""
    edges = pd.DataFrame(NEGATIVE_LABEL_EDGES)

    with pytest.raises(ValueError, match="vertex indices"):
        algo(edges, permute=False)


@pytest.mark.parametrize("algo", [Dijkstra, BellmanFord])
def test_negative_vertex_label_with_permutation(algo):
    """With re-indexed vertices, negative labels are usable through the
    Series output, which is indexed by label."""
    edges = pd.DataFrame(NEGATIVE_LABEL_EDGES)

    path_lengths = algo(edges, permute=True).run(vertex_idx=0, return_series=True)

    assert path_lengths.to_dict() == {-1: np.inf, 0: 0.0, 1: 1.0, 2: 2.0}


@pytest.mark.parametrize("module_name", ["dijkstra", "dijkstra_nodec"])
def test_negative_weight_low_level(module_name):
    """The low-level functions do not check the weights: a negative weight is
    detected when its edge is relaxed, with or without decrease-key."""
    import importlib

    module = importlib.import_module(f"edsger.{module_name}")
    indptr = np.array([0, 2, 3, 3], dtype=np.uint32)
    indices = np.array([1, 2, 2], dtype=np.uint32)
    data = np.array([5.0, 1.0, -10.0])
    with pytest.raises(ValueError, match="negative"):
        module.compute_sssp(indptr, indices, data, 0, 3, 3)


@pytest.mark.parametrize("lazy", [True, False])
def test_early_termination_random(lazy):
    """The path lengths of the termination nodes are the ones of a full run,
    duplicate and unreachable termination nodes included."""
    rng = np.random.default_rng(42)
    for _ in range(20):
        n = int(rng.integers(5, 200))
        m = int(rng.integers(1, 4 * n))
        edges = pd.DataFrame(
            {
                "tail": rng.integers(0, n, m),
                "head": rng.integers(0, n, m),
                "weight": rng.integers(0, 5, m).astype(float),
            }
        )
        sp = Dijkstra(edges, lazy=lazy)
        full = sp.run(0)
        targets = rng.integers(0, len(full), int(rng.integers(1, 8)))
        targets = np.append(targets, targets[0])
        np.testing.assert_array_equal(
            sp.run(0, termination_nodes=targets), full[targets]
        )


@pytest.mark.parametrize("lazy", [True, False])
def test_infinite_weights(lazy):
    """An edge with an infinite weight cannot be used. The modules are built
    with -Ofast, which implies -ffinite-math-only: this checks that the
    compiler does not break the comparisons with infinity."""
    edges = pd.DataFrame(
        {
            "tail": [0, 0, 1, 2, 3],
            "head": [1, 2, 3, 3, 4],
            "weight": [1.0, np.inf, 2.0, 1.0, np.inf],
        }
    )
    sp = Dijkstra(edges, lazy=lazy)
    np.testing.assert_array_equal(sp.run(0), [0.0, 1.0, np.inf, 3.0, np.inf])
    np.testing.assert_array_equal(sp.run(0, termination_nodes=[3, 4]), [3.0, np.inf])
