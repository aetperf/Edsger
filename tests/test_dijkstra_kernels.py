"""Tests of the Dijkstra kernels (with and without decrease-key), on small graphs.

They were compiled into the extension module before 0.4.
"""

import numpy as np
import pytest

from edsger import dijkstra, dijkstra_nodec
from edsger.commons import DTYPE_INF_PY, DTYPE_PY


@pytest.fixture(params=[dijkstra, dijkstra_nodec], ids=["dec", "lazy"])
def dk(request):
    return request.param


def _generate_single_edge_network_csr():
    """
    Generate a single edge network in CSR format.

    This network has 1 edge and 2 vertices.
    """

    csr_indptr = np.array([0, 1, 1], dtype=np.uint32)
    csr_indices = np.array([1], dtype=np.uint32)
    csr_data = np.array([1.0], dtype=DTYPE_PY)

    return csr_indptr, csr_indices, csr_data


def _generate_single_edge_network_csc():
    """
    Generate a single edge network in CSC format.

    This network has 1 edge and 2 vertices.
    """

    csc_indptr = np.array([0, 0, 1], dtype=np.uint32)
    csc_indices = np.array([0], dtype=np.uint32)
    csc_data = np.array([1.0], dtype=DTYPE_PY)

    return csc_indptr, csc_indices, csc_data


def _generate_braess_network_csr():
    """
    Generate a Braess-like network in CSR format.

    This network hs 5 edges and 4 vertices.
    """

    csr_indptr = np.array([0, 2, 4, 5, 5], dtype=np.uint32)
    csr_indices = np.array([1, 2, 2, 3, 3], dtype=np.uint32)
    csr_data = np.array([1.0, 2.0, 0.0, 2.0, 1.0], dtype=DTYPE_PY)

    return csr_indptr, csr_indices, csr_data


def _generate_braess_network_csc():
    """
    Generate a Braess-like network in CSC format.

    This network hs 5 edges and 4 vertices.
    """

    csc_indptr = np.array([0, 0, 1, 3, 5], dtype=np.uint32)
    csc_indices = np.array([0, 0, 1, 1, 2], dtype=np.uint32)
    csc_data = np.array([1.0, 2.0, 0.0, 2.0, 1.0], dtype=DTYPE_PY)

    return csc_indptr, csc_indices, csc_data


def test_compute_sssp_01(dk):
    """
    Compute SSSP with the compute_sssp routine on a single edge
    network.
    """

    csr_indptr, csr_indices, csr_data = _generate_single_edge_network_csr()

    # from vertex 0
    path_lengths = dk.compute_sssp(csr_indptr, csr_indices, csr_data, 0, 2, 2)
    path_lengths_ref = np.array([0.0, 1.0], dtype=DTYPE_PY)
    assert np.allclose(path_lengths_ref, path_lengths)

    # from vertex 1
    path_lengths = dk.compute_sssp(csr_indptr, csr_indices, csr_data, 1, 2, 2)
    path_lengths_ref = np.array([DTYPE_INF_PY, 0.0], dtype=DTYPE_PY)
    assert np.allclose(path_lengths_ref, path_lengths)


def test_compute_stsp_01(dk):
    """
    Compute TSSP with the compute_stsp routine on a single edge
    network.
    """

    csc_indptr, csc_indices, csc_data = _generate_single_edge_network_csc()

    # from vertex 0
    path_lengths = dk.compute_stsp(csc_indptr, csc_indices, csc_data, 0, 2, 2)
    path_lengths_ref = np.array([0.0, DTYPE_INF_PY], dtype=DTYPE_PY)
    assert np.allclose(path_lengths_ref, path_lengths)

    # from vertex 1
    path_lengths = dk.compute_stsp(csc_indptr, csc_indices, csc_data, 1, 2, 2)
    path_lengths_ref = np.array([1.0, 0.0], dtype=DTYPE_PY)
    assert np.allclose(path_lengths_ref, path_lengths)


def test_compute_sssp_02(dk):
    """
    Compute SSSP with the compute_sssp routine on Braess-like
    network.
    """

    csr_indptr, csr_indices, csr_data = _generate_braess_network_csr()

    # from vertex 0
    path_lengths = dk.compute_sssp(csr_indptr, csr_indices, csr_data, 0, 4, 4)
    path_lengths_ref = np.array([0.0, 1.0, 1.0, 2.0], dtype=DTYPE_PY)
    assert np.allclose(path_lengths_ref, path_lengths)

    # from vertex 1
    path_lengths = dk.compute_sssp(csr_indptr, csr_indices, csr_data, 1, 4, 4)
    path_lengths_ref = np.array([DTYPE_INF_PY, 0.0, 0.0, 1.0], dtype=DTYPE_PY)
    assert np.allclose(path_lengths_ref, path_lengths)

    # from vertex 2
    path_lengths = dk.compute_sssp(csr_indptr, csr_indices, csr_data, 2, 4, 4)
    path_lengths_ref = np.array([DTYPE_INF_PY, DTYPE_INF_PY, 0.0, 1.0], dtype=DTYPE_PY)
    assert np.allclose(path_lengths_ref, path_lengths)

    # from vertex 3
    path_lengths = dk.compute_sssp(csr_indptr, csr_indices, csr_data, 3, 4, 4)
    path_lengths_ref = np.array(
        [DTYPE_INF_PY, DTYPE_INF_PY, DTYPE_INF_PY, 0.0], dtype=DTYPE_PY
    )
    assert np.allclose(path_lengths_ref, path_lengths)


def test_compute_stsp_02(dk):
    """
    Compute STSP with the compute_stsp routine on Braess-like
    network.
    """

    csc_indptr, csc_indices, csc_data = _generate_braess_network_csc()

    # from vertex 0
    path_lengths = dk.compute_stsp(csc_indptr, csc_indices, csc_data, 0, 4, 4)
    path_lengths_ref = np.array(
        [0.0, DTYPE_INF_PY, DTYPE_INF_PY, DTYPE_INF_PY], dtype=DTYPE_PY
    )
    assert np.allclose(path_lengths_ref, path_lengths)

    # from vertex 1
    path_lengths = dk.compute_stsp(csc_indptr, csc_indices, csc_data, 1, 4, 4)
    path_lengths_ref = np.array([1.0, 0.0, DTYPE_INF_PY, DTYPE_INF_PY], dtype=DTYPE_PY)
    assert np.allclose(path_lengths_ref, path_lengths)

    # from vertex 2
    path_lengths = dk.compute_stsp(csc_indptr, csc_indices, csc_data, 2, 4, 4)
    path_lengths_ref = np.array([1.0, 0.0, 0.0, DTYPE_INF_PY], dtype=DTYPE_PY)
    assert np.allclose(path_lengths_ref, path_lengths)

    # from vertex 3
    path_lengths = dk.compute_stsp(csc_indptr, csc_indices, csc_data, 3, 4, 4)
    path_lengths_ref = np.array([2.0, 1.0, 1.0, 0.0], dtype=DTYPE_PY)
    assert np.allclose(path_lengths_ref, path_lengths)


def test_compute_sssp_early_termination_01(dk):
    """
    Test SSSP early termination on Braess-like network.
    """

    csr_indptr, csr_indices, csr_data = _generate_braess_network_csr()

    # from vertex 0, stop when vertices 1 and 3 are reached
    target_nodes = np.array([1, 3], dtype=np.uint32)
    path_lengths = dk.compute_sssp_early_termination(
        csr_indptr, csr_indices, csr_data, target_nodes, 0, 4, 4
    )

    # should return path lengths only for termination nodes [1, 3]
    path_lengths_ref = np.array([1.0, 2.0], dtype=DTYPE_PY)  # lengths to nodes 1 and 3
    assert np.allclose(path_lengths_ref, path_lengths)

    # test with path tracking
    predecessor = np.arange(0, 4, dtype=np.uint32)
    path_lengths_w_path = dk.compute_sssp_w_path_early_termination(
        csr_indptr, csr_indices, csr_data, predecessor, target_nodes, 0, 4, 4
    )
    assert np.allclose(path_lengths_ref, path_lengths_w_path)


def test_compute_stsp_early_termination_01(dk):
    """
    Test STSP early termination on Braess-like network.
    """

    csc_indptr, csc_indices, csc_data = _generate_braess_network_csc()

    # to vertex 3, stop when vertices 0 and 2 are reached
    target_nodes = np.array([0, 2], dtype=np.uint32)
    path_lengths = dk.compute_stsp_early_termination(
        csc_indptr, csc_indices, csc_data, target_nodes, 3, 4, 4
    )

    # should return path lengths only for termination nodes [0, 2]
    path_lengths_ref = np.array([2.0, 1.0], dtype=DTYPE_PY)  # lengths to nodes 0 and 2
    assert np.allclose(path_lengths_ref, path_lengths)

    # test with path tracking
    successor = np.arange(0, 4, dtype=np.uint32)
    path_lengths_w_path = dk.compute_stsp_w_path_early_termination(
        csc_indptr, csc_indices, csc_data, successor, target_nodes, 3, 4, 4
    )
    assert np.allclose(path_lengths_ref, path_lengths_w_path)
