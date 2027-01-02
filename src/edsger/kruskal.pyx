# cython: language_level=3
# cython: boundscheck=False
# cython: wraparound=False
# cython: embedsignature=False
# cython: cdivision=True
# cython: initializedcheck=False

"""
Minimum spanning forest: Kruskal's algorithm.

cpdef functions:

- kruskal
    Select the edges of a minimum spanning forest, given the edges sorted by
    weight. Returns the positions of the selected edges.
"""

cimport numpy as cnp

import numpy as np

from edsger.commons cimport check_indices
from edsger.core cimport EDSGER_ERROR_MEMORY, EDSGER_OK, edsger_kruskal
from libc.stdint cimport int64_t, uint32_t


cpdef cnp.ndarray kruskal(
        cnp.uint32_t[::1] tails,
        cnp.uint32_t[::1] heads,
        cnp.int64_t[::1] order,
        int vertex_count):
    """
    Kruskal's algorithm, with a union-find structure (path halving and union
    by size).

    The edges are seen as undirected: the edge (u, v) joins u and v. Self-loops
    are never selected. Among the edges of equal weight, the first in `order`
    is selected first.

    Parameters
    ----------
    tails : cnp.uint32_t[::1]
        Tail vertex of each edge.
    heads : cnp.uint32_t[::1]
        Head vertex of each edge.
    order : cnp.int64_t[::1]
        Positions of the edges by increasing weight, e.g. from a stable argsort
        of the weights. It must be a permutation of 0..edge_count - 1, or a
        subset of it.
    vertex_count : int
        Number of vertices: the vertex indices are smaller than this.

    Returns
    -------
    selected : cnp.ndarray
        Positions (int64) of the edges of the minimum spanning forest, in the
        order in which they were selected, that is by increasing weight.
    """
    cdef:
        Py_ssize_t edge_count = tails.shape[0]
        Py_ssize_t order_count = order.shape[0]
        Py_ssize_t i
        uint32_t selected_count = 0
        int status
        bint bad_order = False
        cnp.int64_t[::1] selected_view

    # bounds checking is disabled in this module
    if vertex_count < 0:
        raise ValueError(f"vertex_count should be non-negative, got {vertex_count}")
    if heads.shape[0] != edge_count:
        raise ValueError(
            f"tails and heads should have the same length, got {edge_count} "
            f"and {heads.shape[0]}"
        )
    if order_count > edge_count:
        raise ValueError(
            f"order has {order_count} elements, more than the {edge_count} edges"
        )
    check_indices(tails, vertex_count, "tail indices", "vertex count")
    check_indices(heads, vertex_count, "head indices", "vertex count")
    with nogil:
        for i in range(order_count):
            bad_order |= (order[i] < 0) | (order[i] >= edge_count)
    if bad_order:
        raise ValueError(
            f"the edge positions in order should be in [0, {edge_count})"
        )

    if vertex_count == 0:
        return np.empty(0, dtype=np.int64)
    selected = np.empty(vertex_count - 1, dtype=np.int64)
    selected_view = selected
    with nogil:
        status = edsger_kruskal(
            <uint32_t>vertex_count, <size_t>order_count,
            <const uint32_t*>&tails[0], <const uint32_t*>&heads[0],
            <const int64_t*>&order[0], <int64_t*>&selected_view[0],
            &selected_count)
    if status == EDSGER_ERROR_MEMORY:
        raise MemoryError("unable to allocate the union-find forest")
    if status != EDSGER_OK:
        # the arguments have been checked above
        raise RuntimeError(f"unexpected status of the C core: {status}")

    return selected[:selected_count].copy()


# author : Francois Pacull
# copyright : Architecture & Performance
# email: francois.pacull@architecture-performance.fr
# license : MIT
