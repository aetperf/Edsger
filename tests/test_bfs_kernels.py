"""Tests of the BFS kernels, on small graphs.

They were compiled into the extension module before 0.4.
"""

import numpy as np

from edsger.bfs import bfs_csc, bfs_csr, bfs_reorder_csr


def _generate_simple_graph_csr():
    """
    Generate a simple directed graph in CSR format.

    Graph structure:
    0 -> 1 -> 3
    0 -> 2 -> 3

    4 vertices, 4 edges
    """
    csr_indptr = np.array([0, 2, 3, 4, 4], dtype=np.uint32)
    csr_indices = np.array([1, 2, 3, 3], dtype=np.uint32)
    return csr_indptr, csr_indices


def _generate_simple_graph_csc():
    """
    Generate a simple directed graph in CSC format.

    Graph structure (same as CSR version):
    0 -> 1 -> 3
    0 -> 2 -> 3

    4 vertices, 4 edges
    """
    csc_indptr = np.array([0, 0, 1, 2, 4], dtype=np.uint32)
    csc_indices = np.array([0, 0, 1, 2], dtype=np.uint32)
    return csc_indptr, csc_indices


def test_bfs_csr_01():
    """Test BFS CSR on simple graph from vertex 0."""
    UNREACHABLE = -9999
    csr_indptr, csr_indices = _generate_simple_graph_csr()

    predecessors = bfs_csr(csr_indptr, csr_indices, 0, 4)

    # Expected: 0 is start, 1 and 2 have predecessor 0, 3 has predecessor 1 or 2
    assert predecessors[0] == UNREACHABLE  # start vertex
    assert predecessors[1] == 0
    assert predecessors[2] == 0
    assert predecessors[3] in [1, 2]  # could be reached from either 1 or 2


def test_bfs_csc_01():
    """Test BFS CSC on simple graph to vertex 3."""
    UNREACHABLE = -9999
    csc_indptr, csc_indices = _generate_simple_graph_csc()

    predecessors = bfs_csc(csc_indptr, csc_indices, 3, 4)

    # Expected: working backward from 3
    assert predecessors[3] == UNREACHABLE  # start vertex
    assert predecessors[1] in [3, UNREACHABLE] or predecessors[2] in [3, UNREACHABLE]
    assert predecessors[0] in [1, 2, UNREACHABLE]


def test_bfs_unreachable():
    """Test BFS with unreachable vertices."""
    UNREACHABLE = -9999
    # Graph: 0 -> 1, 2 -> 3 (two disconnected components)
    csr_indptr = np.array([0, 1, 1, 2, 2], dtype=np.uint32)
    csr_indices = np.array([1, 3], dtype=np.uint32)

    predecessors = bfs_csr(csr_indptr, csr_indices, 0, 4)

    # From 0, can reach 1 but not 2 or 3
    assert predecessors[0] == UNREACHABLE  # start
    assert predecessors[1] == 0
    assert predecessors[2] == UNREACHABLE  # unreachable
    assert predecessors[3] == UNREACHABLE  # unreachable


def test_bfs_reorder_01():
    """Test BFS reordering on simple graph."""
    csr_indptr, csr_indices = _generate_simple_graph_csr()

    perm, inv_perm = bfs_reorder_csr(csr_indptr, csr_indices, 0, 4)

    # Start vertex 0 should get new_id 0
    assert perm[0] == 0
    assert inv_perm[0] == 0

    # All vertices should be reachable and have valid mappings
    assert len(perm) == 4
    assert len(inv_perm) == 4

    # Verify bijection: inv_perm[perm[i]] == i for all i
    for i in range(4):
        assert inv_perm[perm[i]] == i

    # Vertices 1 and 2 discovered at level 1, vertex 3 at level 2
    # So perm[1] and perm[2] should be 1 or 2, perm[3] should be 3
    assert perm[1] in [1, 2]
    assert perm[2] in [1, 2]
    assert perm[3] == 3


def test_bfs_reorder_unreachable():
    """Test BFS reordering with unreachable vertices."""
    # Graph: 0 -> 1, 2 -> 3 (two disconnected components)
    csr_indptr = np.array([0, 1, 1, 2, 2], dtype=np.uint32)
    csr_indices = np.array([1, 3], dtype=np.uint32)

    perm, inv_perm = bfs_reorder_csr(csr_indptr, csr_indices, 0, 4)

    # Start vertex 0 should get new_id 0
    assert perm[0] == 0
    # Vertex 1 is reachable, should get new_id 1
    assert perm[1] == 1

    # Vertices 2 and 3 are unreachable, should get IDs 2 and 3
    assert perm[2] in [2, 3]
    assert perm[3] in [2, 3]

    # Verify bijection
    for i in range(4):
        assert inv_perm[perm[i]] == i
