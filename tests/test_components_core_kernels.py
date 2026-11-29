"""Tests of the component kernels, on small graphs.

They were compiled into the extension module before 0.4.
"""

import numpy as np

from edsger.components_core import strong_components_csr, weak_components_csr


def test_components_01():
    """Test both kinds of components on a small graph.

    0 -> 1 -> 2 -> 0, 2 -> 3, 4 -> 3, 5 isolated
    """
    csr_indptr = np.array([0, 1, 2, 4, 4, 5, 5], dtype=np.uint32)
    csr_indices = np.array([1, 2, 0, 3, 3], dtype=np.uint32)

    labels, n_components = weak_components_csr(csr_indptr, csr_indices, 6)
    assert n_components == 2
    assert list(labels) == [0, 0, 0, 0, 0, 1]

    labels, n_components = strong_components_csr(csr_indptr, csr_indices, 6)
    assert n_components == 4
    assert list(labels) == [0, 0, 0, 1, 2, 3]
