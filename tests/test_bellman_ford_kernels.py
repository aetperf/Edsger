"""Tests of the Bellman-Ford kernels, on small graphs.

They were compiled into the extension module before 0.4.
"""

import numpy as np

from edsger.bellman_ford import (
    compute_bf_sssp,
    detect_negative_cycle,
)
from edsger.commons import DTYPE_PY


def _generate_negative_edge_network_csr():
    """
    Generate a network with negative edges (no negative cycle) in CSR format.

    Graph structure:
    0 -> 1 (weight: 1)
    0 -> 2 (weight: 4)
    1 -> 2 (weight: -2)
    1 -> 3 (weight: 5)
    2 -> 3 (weight: 1)
    3 -> 4 (weight: 3)

    This network has 6 edges and 5 vertices.
    """

    csr_indptr = np.array([0, 2, 4, 5, 6, 6], dtype=np.uint32)
    csr_indices = np.array([1, 2, 2, 3, 3, 4], dtype=np.uint32)
    csr_data = np.array([1.0, 4.0, -2.0, 5.0, 1.0, 3.0], dtype=DTYPE_PY)

    return csr_indptr, csr_indices, csr_data


def _generate_negative_cycle_network_csr():
    """
    Generate a network with a negative cycle in CSR format.

    Graph structure:
    0 -> 1 (weight: 1)
    1 -> 2 (weight: -2)
    2 -> 0 (weight: -1)
    2 -> 3 (weight: 1)

    Cycle 0->1->2->0 has total weight -2 (negative cycle)
    This network has 4 edges and 4 vertices.
    """

    csr_indptr = np.array([0, 1, 2, 4, 4], dtype=np.uint32)
    csr_indices = np.array([1, 2, 0, 3], dtype=np.uint32)
    csr_data = np.array([1.0, -2.0, -1.0, 1.0], dtype=DTYPE_PY)

    return csr_indptr, csr_indices, csr_data


def test_bf_negative_edges():
    """
    Test Bellman-Ford with negative edges (no negative cycle).
    """

    csr_indptr, csr_indices, csr_data = _generate_negative_edge_network_csr()

    # from vertex 0
    path_lengths = compute_bf_sssp(csr_indptr, csr_indices, csr_data, 0, 5)
    path_lengths_ref = np.array([0.0, 1.0, -1.0, 0.0, 3.0], dtype=DTYPE_PY)
    assert np.allclose(path_lengths_ref, path_lengths)

    # Test negative cycle detection (should return False)
    has_cycle = detect_negative_cycle(
        csr_indptr, csr_indices, csr_data, path_lengths, 5
    )
    assert not has_cycle


def test_bf_negative_cycle():
    """
    Test Bellman-Ford negative cycle detection.
    """

    csr_indptr, csr_indices, csr_data = _generate_negative_cycle_network_csr()

    # from vertex 0
    path_lengths = compute_bf_sssp(csr_indptr, csr_indices, csr_data, 0, 4)

    # Test negative cycle detection (should return True)
    has_cycle = detect_negative_cycle(
        csr_indptr, csr_indices, csr_data, path_lengths, 4
    )
    assert has_cycle
