"""Robustness of the Cython entry points: concurrent use of the workspaces,
validation of the graph arrays, degenerate inputs and limits."""

import threading
import warnings
from typing import Any

import numpy as np
import pandas as pd
import pytest

from edsger import astar, bidirectional_dijkstra, networks
from edsger.commons import DTYPE_INF_PY, DTYPE_PY
from edsger.path import AStar, BidirectionalDijkstra, Dijkstra
from edsger.power_iteration import katz_csc
from edsger.spiess_florian import compute_SF_in
from edsger.star import VERTEX_COUNT_MAX, convert_graph_to_csr_float64


def grid_csr(n):
    """CSR arrays of an n x n grid graph, edges in both directions."""
    edges = []
    for i in range(n):
        for j in range(n):
            v = i * n + j
            if j + 1 < n:
                edges += [(v, v + 1), (v + 1, v)]
            if i + 1 < n:
                edges += [(v, v + n), (v + n, v)]
    df = pd.DataFrame(edges, columns=["tail", "head"])
    df["weight"] = 1.0
    df = df.sort_values(["tail", "head"]).reset_index(drop=True)
    indptr, indices, data = convert_graph_to_csr_float64(
        df, "tail", "head", "weight", n * n
    )
    return df, indptr, indices, data


# workspaces ---------------------------------------------------------------- #


def test_workspace_released_after_run_and_error():
    _, indptr, indices, data = grid_csr(5)
    ws = astar.Workspace(25)
    assert not ws.busy
    length = astar.compute_astar(indptr, indices, data, 0, 24, 25, workspace=ws)
    assert length == 8.0
    assert not ws.busy
    # an error raised after the workspace is acquired releases it
    negative = data.copy()
    negative[0] = -1.0
    with pytest.raises(ValueError, match="negative"):
        astar.compute_astar(indptr, indices, negative, 0, 24, 25, workspace=ws)
    assert not ws.busy


@pytest.mark.requires_threads
@pytest.mark.parametrize("module", ["astar", "bidirectional"])
def test_shared_workspace_never_gives_wrong_results(module):
    """Threads sharing a workspace: each run returns the right path length,
    or raises a RuntimeError, never a wrong result."""
    n = 60
    df, indptr, indices, data = grid_csr(n)
    vertex_count = n * n
    target = vertex_count - 1
    expected = 2.0 * (n - 1)
    if module == "astar":
        ws = astar.Workspace(vertex_count)

        def run():
            return astar.compute_astar(
                indptr, indices, data, 0, target, vertex_count, workspace=ws
            )

    else:
        ws = bidirectional_dijkstra.Workspace(vertex_count)
        csc_df = df.rename(columns={"tail": "head", "head": "tail"})
        csc_df = csc_df.sort_values(["tail", "head"])
        c_indptr, c_indices, c_data = convert_graph_to_csr_float64(
            csc_df, "tail", "head", "weight", vertex_count
        )

        def run():
            return bidirectional_dijkstra.compute_bidirectional(
                indptr,
                indices,
                data,
                c_indptr,
                c_indices,
                c_data,
                0,
                target,
                vertex_count,
                workspace=ws,
            )[0]

    results, errors = [], []

    def worker():
        for _ in range(20):
            try:
                results.append(run())
            except RuntimeError as exc:
                errors.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert results, "no run completed"
    assert all(r == expected for r in results)
    assert all("workspace" in str(e) for e in errors)
    assert not ws.busy


@pytest.mark.requires_threads
def test_graph_objects_shared_by_threads():
    """The graph classes give each concurrent run its own workspace."""
    n = 40
    df, *_ = grid_csr(n)
    for cls in (AStar, BidirectionalDijkstra):
        graph = cls(df)
        out = []

        def worker(graph=graph, out=out):
            for _ in range(10):
                out.append(graph.run(0, n * n - 1))

        threads = [threading.Thread(target=worker) for _ in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert out == [2.0 * (n - 1)] * 40


# validation ---------------------------------------------------------------- #


def sf_args(vertex_count: int = 2) -> dict[str, Any]:
    """Arguments of compute_SF_in for the single edge graph 0 -> 1."""
    return dict(
        csc_indptr=np.array([0, 0, 1], dtype=np.uint32),
        csc_edge_idx=np.array([0], dtype=np.uint32),
        c_a_vec=np.array([1.0]),
        f_a_vec=np.array([1.0]),
        tail_indices=np.array([0], dtype=np.uint32),
        head_indices=np.array([1], dtype=np.uint32),
        demand_indices=np.array([0], dtype=np.uint32),
        demand_values=np.array([1.0]),
        v_a_vec=np.zeros(1),
        u_i_vec=np.full(vertex_count, DTYPE_INF_PY),
        vertex_count=vertex_count,
        dest_vert_index=1,
    )


def test_spiess_florian_valid():
    args = sf_args()
    compute_SF_in(**args)
    assert args["v_a_vec"][0] == 1.0


@pytest.mark.parametrize(
    "name, value, match",
    [
        ("csc_indptr", np.array([0, 1, 0], dtype=np.uint32), "pointers"),
        ("csc_indptr", np.array([1, 1, 1], dtype=np.uint32), "pointers"),
        ("csc_edge_idx", np.array([5], dtype=np.uint32), "edge indices"),
        ("tail_indices", np.array([7], dtype=np.uint32), "tail indices"),
        ("head_indices", np.array([7], dtype=np.uint32), "head indices"),
    ],
)
def test_spiess_florian_invalid_arrays(name, value, match):
    args = sf_args()
    args[name] = value
    with pytest.raises(ValueError, match=match):
        compute_SF_in(**args)


def test_spiess_florian_invalid_origin():
    args = sf_args()
    args["demand_indices"] = np.array([9], dtype=np.uint32)
    with pytest.raises(IndexError, match="origin"):
        compute_SF_in(**args)


def test_spiess_florian_no_edge():
    """A graph without edges: the priority queue is allocated with no
    element, which must not be reported as an allocation failure."""
    u_i_vec = np.full(2, DTYPE_INF_PY)
    compute_SF_in(
        np.zeros(3, dtype=np.uint32),
        np.empty(0, dtype=np.uint32),
        np.empty(0),
        np.empty(0),
        np.empty(0, dtype=np.uint32),
        np.empty(0, dtype=np.uint32),
        np.array([0], dtype=np.uint32),
        np.array([1.0]),
        np.empty(0),
        u_i_vec,
        2,
        1,
    )
    assert u_i_vec[1] == 0.0
    assert u_i_vec[0] == DTYPE_INF_PY


def test_katz_nan_stops_early():
    """NaN values stop the iterations: with max_iter close to the int limit,
    this test would otherwise not end."""
    indptr = np.array([0, 1, 2], dtype=np.uint32)
    indices = np.array([1, 0], dtype=np.uint32)
    beta = np.array([np.nan, 1.0])
    x, n_iter = katz_csc(indptr, indices, np.ones(2), False, beta, 0.1, 1e-9, 2**31 - 1)
    assert n_iter == -1
    assert np.isnan(x).any()


# limits -------------------------------------------------------------------- #


def test_vertex_count_limit():
    edges = pd.DataFrame({"tail": [0], "head": [1], "weight": [1.0]})
    with pytest.raises(ValueError, match="vertex count"):
        convert_graph_to_csr_float64(
            edges, "tail", "head", "weight", VERTEX_COUNT_MAX + 1
        )


def test_large_labels_require_permute():
    edges = pd.DataFrame({"tail": [0], "head": [2**31], "weight": [1.0]})
    with pytest.raises(ValueError, match="permute=True"):
        Dijkstra(edges)
    dist = Dijkstra(edges, permute=True).run(0, output="pandas")
    assert dist.to_dict() == {0: 0.0, 2**31: 1.0}


# deprecated module --------------------------------------------------------- #


def test_utils_deprecated():
    from edsger import utils

    with pytest.warns(DeprecationWarning, match="edsger.networks"):
        edges = utils.generate_random_network(n_edges=5, n_verts=3, seed=42)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        pd.testing.assert_frame_equal(
            edges, networks.generate_random_network(n_edges=5, n_verts=3, seed=42)
        )
    with pytest.warns(DeprecationWarning):
        sf_edges, demand = utils.create_sf_network()
    pd.testing.assert_frame_equal(sf_edges, networks.create_sf_network(dwell_time=0.0))
    assert demand["demand"].tolist() == [1.0]
    assert DTYPE_PY is np.float64
