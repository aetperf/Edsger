"""Tests of the DFS kernels, on small graphs.

They were compiled into the extension module before 0.4.
"""

import numpy as np

from edsger.dfs import dfs_csc, dfs_csr


def test_dfs_csr_01():
    """Test DFS CSR on a small graph: 0 -> 1 -> 3, 0 -> 2 -> 3."""
    UNREACHABLE = -9999
    csr_indptr = np.array([0, 2, 3, 4, 4], dtype=np.uint32)
    csr_indices = np.array([1, 2, 3, 3], dtype=np.uint32)

    predecessors, order = dfs_csr(csr_indptr, csr_indices, 0, 4)

    # 3 is discovered from 1, before 2
    assert list(predecessors) == [UNREACHABLE, 0, 0, 1]
    assert list(order) == [0, 1, 3, 2]


def test_dfs_csc_01():
    """Test DFS CSC on the same graph, to vertex 3."""
    UNREACHABLE = -9999
    csc_indptr = np.array([0, 0, 1, 2, 4], dtype=np.uint32)
    csc_indices = np.array([0, 0, 1, 2], dtype=np.uint32)

    successors, order = dfs_csc(csc_indptr, csc_indices, 3, 4)

    assert list(successors) == [1, 3, 3, UNREACHABLE]
    assert list(order) == [3, 1, 0, 2]
