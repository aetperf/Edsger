# cython: language_level=3
# cython: boundscheck=False
# cython: wraparound=False
# cython: embedsignature=False
# cython: cdivision=True
# cython: initializedcheck=False

"""
Common definitions.
"""

cimport numpy as cnp
import numpy as np

from libc.stdint cimport UINT32_MAX, uint32_t

from edsger.core cimport (
    EDSGER_ERROR_INDEX, EDSGER_ERROR_NAN_WEIGHT, EDSGER_ERROR_NEGATIVE_WEIGHT,
    EDSGER_ERROR_POINTER_BOUNDS, EDSGER_ERROR_POINTER_ORDER, EDSGER_OK,
    edsger_check_graph, edsger_graph)

DTYPE_PY = np.float64
# DTYPE_INF, defined in commons.pxd, is np.finfo(np.float64).max
DTYPE_INF_PY = DTYPE_INF
assert DTYPE_INF_PY == np.finfo(dtype=DTYPE_PY).max

# Spiess & Florian
# ----------------

# infinite frequency is defined here numerically
# this must be a very large number depending on the precision on the computation
# INF_FREQ << DTYPE_INF
INF_FREQ = 1.0e+20
INF_FREQ_PY = INF_FREQ

# smallest frequency
# WARNING: this must be small but not too small
# 1 / MIN_FREQ << DTYPE_INF
MIN_FREQ = 1.0 / INF_FREQ
MIN_FREQ_PY = MIN_FREQ

# a very small time interval
A_VERY_SMALL_TIME_INTERVAL = 1.0e+08 * MIN_FREQ
A_VERY_SMALL_TIME_INTERVAL_PY = A_VERY_SMALL_TIME_INTERVAL


# argument checking
# -----------------

cdef int check_graph_arguments(
        cnp.uint32_t[::1] indptr,
        cnp.uint32_t[::1] indices,
        Py_ssize_t data_length,
        int vert_idx,
        int vertex_count) except -1:
    """
    Check the arguments of a graph algorithm working on a graph in CSR or CSC
    format. Bounds checking is disabled in the Cython modules, so the
    functions that can be called from Python must check that their arguments
    are consistent before using them as array indices.

    input
    =====
    * cnp.uint32_t[::1] indptr : pointers in the CSR/CSC format
    * cnp.uint32_t[::1] indices : indices in the CSR/CSC format
    * Py_ssize_t data_length : length of the edge data array, or a negative
      value if there is none
    * int vert_idx : origin vertex index
    * int vertex_count : vertex count

    output
    ======
    * int : 0, or -1 with a ValueError (inconsistent graph arrays) or an
      IndexError (vertex index out of bounds) set

    Note that the content of the arrays is not checked: this is the purpose
    of validate_graph, which is not called here because of its linear cost.
    """
    if vertex_count < 1 or indptr.shape[0] != vertex_count + 1:
        raise ValueError(
            f"the pointer array should have vertex_count + 1 = {vertex_count + 1} "
            f"elements, got {indptr.shape[0]}"
        )
    if indptr[vertex_count] > indices.shape[0]:
        raise ValueError(
            f"the pointer array refers to {indptr[vertex_count]} edges, the index "
            f"array has {indices.shape[0]} elements"
        )
    if data_length >= 0 and data_length != indices.shape[0]:
        raise ValueError(
            f"the edge data array has {data_length} elements, the index array has "
            f"{indices.shape[0]} elements"
        )
    if vert_idx < 0 or vert_idx >= vertex_count:
        raise IndexError(
            f"vertex index {vert_idx} is out of bounds for {vertex_count} vertices"
        )
    return 0


cdef int check_pointers(
        cnp.uint32_t[::1] indptr,
        Py_ssize_t edge_count) except -1:
    """
    Check the pointer array of a graph in CSR or CSC format, in linear time:
    at least 2 elements, starting at 0, non-decreasing, ending at the edge
    count.

    output
    ======
    * int : 0, or -1 with a ValueError set
    """
    cdef:
        Py_ssize_t i, vertex_count = indptr.shape[0] - 1
        bint unordered = False

    if vertex_count < 1:
        raise ValueError("the pointer array should have at least 2 elements")
    if indptr[0] != 0 or indptr[vertex_count] != edge_count:
        raise ValueError(
            "the pointers should start at 0 and end at the edge count "
            f"{edge_count}, got {indptr[0]} and {indptr[vertex_count]}"
        )
    with nogil:
        for i in range(vertex_count):
            unordered |= indptr[i] > indptr[i + 1]
    if unordered:
        raise ValueError("the pointers should be non-decreasing")
    return 0


cdef int check_indices(
        cnp.uint32_t[::1] indices,
        Py_ssize_t bound,
        str name,
        str bound_name) except -1:
    """
    Check that the elements of an index array are smaller than a bound, in
    linear time.

    output
    ======
    * int : 0, or -1 with a ValueError set
    """
    cdef:
        Py_ssize_t i
        bint out_of_bounds = False

    with nogil:
        for i in range(indices.shape[0]):
            out_of_bounds |= indices[i] >= bound
    if out_of_bounds:
        raise ValueError(f"the {name} should be smaller than the {bound_name} {bound}")
    return 0


def validate_graph(
        cnp.uint32_t[::1] indptr,
        cnp.uint32_t[::1] indices,
        data=None,
        bint nonnegative=True):
    """
    Check that a graph in CSR or CSC format is valid.

    The graph algorithms of edsger read these arrays without bounds checking
    and only check, in constant time, that their arguments are consistent.
    This function checks the content of the arrays, in linear time. It is
    meant to be called once per graph, when the arrays do not come from
    edsger.path, before running the algorithms as many times as needed.

    Parameters
    ----------
    indptr : cnp.uint32_t[::1]
        Pointers in the CSR/CSC format: vertex_count + 1 elements.
    indices : cnp.uint32_t[::1]
        Indices in the CSR/CSC format: one element per edge.
    data : array-like, optional
        Edge weights in the CSR/CSC format: one element per edge.
    nonnegative : bool, optional (default=True)
        Whether the edge weights should be non-negative, which is required by
        Dijkstra's algorithm but not by the Bellman-Ford algorithm.

    Raises
    ------
    ValueError
        If the pointers do not start from zero, are not non-decreasing or do
        not end with the edge count, if an index is not smaller than the
        vertex count, or if the weights have the wrong length, contain a NaN
        or, when nonnegative is True, a negative value.
    """
    cdef:
        Py_ssize_t vertex_count = indptr.shape[0] - 1
        Py_ssize_t edge_count = indices.shape[0]
        const DTYPE_t[::1] weights
        edsger_graph graph
        int status

    if vertex_count < 1:
        raise ValueError("the pointer array should have at least 2 elements")
    if vertex_count > UINT32_MAX or edge_count > UINT32_MAX:
        raise ValueError("the graph is too large for 32-bit indices")
    graph.vertex_count = <uint32_t>vertex_count
    graph.edge_count = <uint32_t>edge_count
    graph.indptr = <const uint32_t*>&indptr[0]
    graph.indices = <const uint32_t*>&indices[0]
    graph.weights = NULL
    if data is not None:
        data = np.asarray(data)
        if data.shape != (edge_count,):
            raise ValueError(
                f"the edge weights should have one element per edge: {edge_count}"
            )
        weights = np.ascontiguousarray(data, dtype=DTYPE_PY)
        graph.weights = &weights[0]

    with nogil:
        status = edsger_check_graph(&graph, nonnegative)

    if status == EDSGER_ERROR_POINTER_BOUNDS:
        raise ValueError(
            "the pointers should start at 0 and end at the edge count "
            f"{edge_count}, got {indptr[0]} and {indptr[vertex_count]}"
        )
    if status == EDSGER_ERROR_POINTER_ORDER:
        raise ValueError("the pointers should be non-decreasing")
    if status == EDSGER_ERROR_INDEX:
        raise ValueError(
            f"the indices should be smaller than the vertex count {vertex_count}"
        )
    if status == EDSGER_ERROR_NAN_WEIGHT:
        raise ValueError("the edge weights should not contain NaN values")
    if status == EDSGER_ERROR_NEGATIVE_WEIGHT:
        raise ValueError("the edge weights should be nonnegative")
    if status != EDSGER_OK:
        raise RuntimeError(f"unexpected status of the C core: {status}")


# author : Francois Pacull
# copyright : Architecture & Performance
# email: francois.pacull@architecture-performance.fr
# license : MIT
