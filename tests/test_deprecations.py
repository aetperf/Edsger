"""Tests of the arguments deprecated in version 1.0, which work until 2.0."""

import importlib.util
import warnings

import numpy as np
import pandas as pd
import pytest

from edsger import (
    BFS,
    DFS,
    BellmanFord,
    Centrality,
    ConnectedComponents,
    Dijkstra,
    HyperpathGenerating,
)
from edsger.networks import create_sf_network


@pytest.fixture
def edges():
    return pd.DataFrame(
        {"tail": [0, 0, 1], "head": [1, 2, 2], "weight": [1.0, 3.0, 1.0]}
    )


METHODS = {
    "Dijkstra": lambda edges, **kw: Dijkstra(edges).run(0, **kw),
    "BellmanFord": lambda edges, **kw: BellmanFord(edges).run(0, **kw),
    "BFS": lambda edges, **kw: BFS(edges).run(0, **kw),
    "DFS": lambda edges, **kw: DFS(edges).run(0, **kw),
    "ConnectedComponents": lambda edges, **kw: ConnectedComponents(edges).run(**kw),
    "pagerank": lambda edges, **kw: Centrality(edges).pagerank(**kw),
    "hits": lambda edges, **kw: Centrality(edges).hits(**kw),
    "katz": lambda edges, **kw: Centrality(edges).katz(**kw),
}


def _as_tuple(result):
    return result if isinstance(result, tuple) else (result,)


@pytest.mark.parametrize("empty", [False, True])
@pytest.mark.parametrize("name", METHODS)
@pytest.mark.parametrize("return_series", [False, True])
def test_return_series(edges, name, return_series, empty):
    if empty:
        if name not in ("pagerank", "hits", "katz"):
            pytest.skip("a start vertex is needed, or no specific code path")
        edges = edges.iloc[:0]
    method = METHODS[name]
    with pytest.warns(DeprecationWarning, match="'return_series'.*output=") as record:
        results = _as_tuple(method(edges, return_series=return_series))
    # a single warning, at the line of the caller
    assert len(record) == 1
    assert record[0].filename == __file__
    expected = _as_tuple(method(edges, output="pandas" if return_series else "numpy"))
    assert len(results) == len(expected)
    for result, ref in zip(results, expected, strict=True):
        if return_series:
            pd.testing.assert_series_equal(result, ref)
        else:
            assert isinstance(result, np.ndarray)
            np.testing.assert_array_equal(result, ref)


def test_return_series_by_position(edges):
    with pytest.warns(DeprecationWarning, match="'return_series'"):
        result = Dijkstra(edges).run(0, False, True, True)
    assert isinstance(result, pd.Series)


@pytest.mark.parametrize("name", METHODS)
@pytest.mark.parametrize("output", ["numpy", "polars"])
def test_return_series_conflict(edges, name, output):
    with (
        pytest.warns(DeprecationWarning, match="'return_series'"),
        pytest.raises(ValueError, match="conflicts"),
    ):
        METHODS[name](edges, output=output, return_series=True)


@pytest.mark.parametrize("name", METHODS)
def test_no_warning_by_default(edges, name):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        METHODS[name](edges)
        METHODS[name](edges, output="pandas")


def test_run_many_no_warning(edges):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for output in (None, "numpy", "pandas"):
            Dijkstra(edges).run_many([0, 1], output=output)


@pytest.mark.parametrize("return_inf", [False, True])
def test_hyperpath_return_inf(return_inf):
    hp = HyperpathGenerating(create_sf_network())
    hp.run(0, 12, 1.0)
    u_i_vec, volume = hp.u_i_vec, hp.edges["volume"].to_numpy(copy=True)
    with pytest.warns(DeprecationWarning, match="'return_inf'") as record:
        hp.run(0, 12, 1.0, return_inf=return_inf)
    assert len(record) == 1
    assert record[0].filename == __file__
    np.testing.assert_array_equal(hp.u_i_vec, u_i_vec)
    np.testing.assert_array_equal(hp.edges["volume"], volume)


def test_hyperpath_counts():
    hp = HyperpathGenerating(create_sf_network())
    assert hp.n_vertices == hp.vertex_count == 16
    assert hp.n_edges == hp.edge_count == len(hp.edges)
    with pytest.raises(AttributeError):
        hp.n_vertices = 1  # type: ignore


def test_utils_removed():
    assert importlib.util.find_spec("edsger.utils") is None
