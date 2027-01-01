"""Tests of the package interface: top-level imports, representations, typing."""

import importlib.machinery
import pathlib

import numpy as np
import pandas as pd
import pytest

import edsger
from edsger import path
from edsger.commons import DTYPE_PY


def test_top_level_imports():
    assert edsger.Dijkstra is path.Dijkstra
    assert edsger.AStar is path.AStar
    for name in edsger.__all__:
        assert hasattr(edsger, name), name


def test_path_length_type():
    assert DTYPE_PY is np.float64


def test_typed_package():
    package_dir = pathlib.Path(edsger.__file__).parent
    assert (package_dir / "py.typed").exists()
    # every compiled extension module has a stub
    suffix = importlib.machinery.EXTENSION_SUFFIXES[0]
    modules = [
        path.name.removesuffix(suffix)
        for path in package_dir.iterdir()
        if path.name.endswith(suffix)
    ]
    assert "dijkstra" in modules
    for module in modules:
        assert (package_dir / f"{module}.pyi").exists(), module


@pytest.fixture
def edges():
    return pd.DataFrame(
        {
            "tail": [0, 0, 1],
            "head": [1, 2, 2],
            "weight": [1.0, 2.0, 1.0],
            "trav_time": [1.0, 2.0, 1.0],
            "freq": [1.0, 1.0, 1.0],
        }
    )


def test_repr(edges):
    assert repr(edsger.Dijkstra(edges)) == (
        "Dijkstra(n_vertices=3, n_edges=3, permute=False, orientation='out', lazy=False)"
    )
    assert repr(edsger.BFS(edges, orientation="in", permute=True)) == (
        "BFS(n_vertices=3, n_edges=3, permute=True, orientation='in')"
    )
    assert repr(edsger.AStar(edges)) == "AStar(n_vertices=3, n_edges=3, permute=False)"
    assert repr(edsger.Centrality(edges, weight="weight")).endswith("weighted=True)")
    assert repr(edsger.HyperpathGenerating(edges)) == (
        "HyperpathGenerating(vertex_count=3, edge_count=3, orientation='in')"
    )


def test_repr_large_numbers_are_readable():
    edges = pd.DataFrame({"tail": [0], "head": [1_234_566], "weight": [1.0]})
    assert "n_vertices=1_234_567" in repr(edsger.Dijkstra(edges))
