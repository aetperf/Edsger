# cython: language_level=3
# cython: boundscheck=False
# cython: wraparound=False
# cython: embedsignature=False
# cython: cdivision=True
# cython: initializedcheck=False

"""
An implementation of the Bellman-Ford algorithm, which is in the C core
(core/src/bellman_ford.c).

cpdef functions:

- compute_bf_sssp
    Compute single-source shortest path (from one vertex to all vertices). Does
    not return predecessors. Supports negative weights.
- compute_bf_sssp_w_path
    Compute single-source shortest path (from one vertex to all vertices).
    Compute predecessors. Supports negative weights.
- compute_bf_stsp
    Compute single-target shortest path (from all vertices to one vertex). Does
    not return successors. Supports negative weights.
- compute_bf_stsp_w_path
    Compute single-target shortest path (from all vertices to one vertex).
    Compute successors. Supports negative weights.
- detect_negative_cycle
    Detect a negative cycle reachable from the source (CSR, SSSP distances).
- detect_negative_cycle_csc
    Detect a negative cycle reaching the target (CSC, STSP distances).
"""

cimport numpy as cnp
import numpy as np

from edsger.commons cimport DTYPE_t, check_graph_arguments
from edsger.commons import DTYPE_PY
from edsger.core cimport (
    EDSGER_ERROR_MEMORY, EDSGER_OK, edsger_bellman_ford, edsger_graph,
    edsger_has_negative_cycle)
from libc.stdint cimport uint32_t


cdef edsger_graph _graph(
        cnp.uint32_t[::1] indptr,
        cnp.uint32_t[::1] indices,
        DTYPE_t[::1] data,
        int vertex_count) noexcept:
    """The graph as an argument of the C core, from checked arrays."""
    cdef edsger_graph graph
    graph.vertex_count = <uint32_t>vertex_count
    graph.edge_count = <uint32_t>indices.shape[0]
    graph.indptr = <const uint32_t*>&indptr[0]
    graph.indices = <const uint32_t*>&indices[0]
    graph.weights = &data[0]
    return graph


cdef cnp.ndarray _run(
        cnp.uint32_t[::1] indptr,
        cnp.uint32_t[::1] indices,
        DTYPE_t[::1] data,
        cnp.uint32_t[::1] path,
        int origin_vert_idx,
        int vertex_count):
    """
    Check the arguments, allocate the output and call the C core: SSSP on the
    CSR arrays, STSP on the CSC arrays. `path`, the predecessors (CSR) or the
    successors (CSC), may be None.
    """
    cdef:
        DTYPE_t[::1] dist
        edsger_graph graph
        uint32_t* path_ptr = NULL
        int status

    # bounds checking is disabled in this module
    check_graph_arguments(
        indptr, indices, data.shape[0], origin_vert_idx, vertex_count)
    if path is not None:
        if path.shape[0] < vertex_count:
            raise ValueError(
                f"the path array has {path.shape[0]} elements for "
                f"{vertex_count} vertices"
            )
        path_ptr = <uint32_t*>&path[0]

    # the output array is allocated once the arguments have been checked
    path_lengths = np.empty(vertex_count, dtype=DTYPE_PY)
    dist = path_lengths
    graph = _graph(indptr, indices, data, vertex_count)

    with nogil:
        status = edsger_bellman_ford(
            &graph, <uint32_t>origin_vert_idx, NULL, NULL, &dist[0], path_ptr)
    if status == EDSGER_ERROR_MEMORY:
        raise MemoryError("unable to allocate the array of the active vertices")
    if status != EDSGER_OK:
        # the arguments have been checked above
        raise RuntimeError(f"unexpected status of the C core: {status}")

    return path_lengths


cpdef cnp.ndarray compute_bf_sssp(
        cnp.uint32_t[::1] csr_indptr,
        cnp.uint32_t[::1] csr_indices,
        DTYPE_t[::1] csr_data,
        int source_vert_idx,
        int vertex_count):
    """
    Compute single-source shortest path using Bellman-Ford algorithm.

    From one vertex to all vertices. Does not return predecessors.
    Supports negative edge weights.

    Parameters
    ----------
    csr_indices : cnp.uint32_t[::1]
        indices in the CSR format
    csr_indptr : cnp.uint32_t[::1]
        pointers in the CSR format
    csr_data : DTYPE_t[::1]
        data (edge weights) in the CSR format
    source_vert_idx : int
        source vertex index
    vertex_count : int
        vertex count

    Returns
    -------
    path_lengths : cnp.ndarray
        shortest path length for each vertex
    """
    return _run(csr_indptr, csr_indices, csr_data, None, source_vert_idx,
                vertex_count)


cpdef cnp.ndarray compute_bf_sssp_w_path(
        cnp.uint32_t[::1] csr_indptr,
        cnp.uint32_t[::1] csr_indices,
        DTYPE_t[::1] csr_data,
        cnp.uint32_t[::1] predecessor,
        int source_vert_idx,
        int vertex_count):
    """
    Compute single-source shortest path using Bellman-Ford algorithm.

    From one vertex to all vertices. Compute predecessors.
    Supports negative edge weights.

    Parameters
    ----------
    csr_indices : cnp.uint32_t[::1]
        indices in the CSR format
    csr_indptr : cnp.uint32_t[::1]
        pointers in the CSR format
    csr_data : DTYPE_t[::1]
        data (edge weights) in the CSR format
    predecessor : cnp.uint32_t[::1]
        array of indices, one for each vertex of the graph. Each vertex'
        entry contains the index of its predecessor in a path from the
        source, through the graph.
    source_vert_idx : int
        source vertex index
    vertex_count : int
        vertex count

    Returns
    -------
    path_lengths : cnp.ndarray
        shortest path length for each vertex
    """
    return _run(csr_indptr, csr_indices, csr_data, predecessor, source_vert_idx,
                vertex_count)


cpdef cnp.ndarray compute_bf_stsp(
        cnp.uint32_t[::1] csc_indptr,
        cnp.uint32_t[::1] csc_indices,
        DTYPE_t[::1] csc_data,
        int target_vert_idx,
        int vertex_count):
    """
    Compute single-target shortest path using Bellman-Ford algorithm.

    From all vertices to one vertex. Does not return successors.
    Supports negative edge weights.

    Parameters
    ----------
    csc_indices : cnp.uint32_t[::1]
        indices in the CSC format
    csc_indptr : cnp.uint32_t[::1]
        pointers in the CSC format
    csc_data : DTYPE_t[::1]
        data (edge weights) in the CSC format
    target_vert_idx : int
        target vertex index
    vertex_count : int
        vertex count

    Returns
    -------
    path_lengths : cnp.ndarray
        shortest path length for each vertex
    """
    return _run(csc_indptr, csc_indices, csc_data, None, target_vert_idx,
                vertex_count)


cpdef cnp.ndarray compute_bf_stsp_w_path(
        cnp.uint32_t[::1] csc_indptr,
        cnp.uint32_t[::1] csc_indices,
        DTYPE_t[::1] csc_data,
        cnp.uint32_t[::1] successor,
        int target_vert_idx,
        int vertex_count):
    """
    Compute single-target shortest path using Bellman-Ford algorithm.

    From all vertices to one vertex. Compute successors.
    Supports negative edge weights.

    Parameters
    ----------
    csc_indices : cnp.uint32_t[::1]
        indices in the CSC format
    csc_indptr : cnp.uint32_t[::1]
        pointers in the CSC format
    csc_data : DTYPE_t[::1]
        data (edge weights) in the CSC format
    successor : cnp.uint32_t[::1]
        array of indices, one for each vertex of the graph. Each vertex'
        entry contains the index of its successor in a path to the
        target, through the graph.
    target_vert_idx : int
        target vertex index
    vertex_count : int
        vertex count

    Returns
    -------
    path_lengths : cnp.ndarray
        shortest path length for each vertex
    """
    return _run(csc_indptr, csc_indices, csc_data, successor, target_vert_idx,
                vertex_count)


cdef bint _detect(
        cnp.uint32_t[::1] indptr,
        cnp.uint32_t[::1] indices,
        DTYPE_t[::1] data,
        DTYPE_t[::1] dist,
        int vertex_count) except -1:
    """
    Whether an edge can still be relaxed after the Bellman-Ford rounds, which
    means that there is a negative cycle. The same code serves both
    orientations, with the distances from the source and the CSR arrays, or to
    the target and the CSC arrays.
    """
    cdef:
        edsger_graph graph
        int found = 0
        int status

    # bounds checking is disabled in this module
    check_graph_arguments(indptr, indices, data.shape[0], 0, vertex_count)
    if dist.shape[0] < vertex_count:
        raise ValueError(
            f"the distance array has {dist.shape[0]} elements for "
            f"{vertex_count} vertices"
        )
    graph = _graph(indptr, indices, data, vertex_count)
    with nogil:
        status = edsger_has_negative_cycle(&graph, &dist[0], &found)
    if status != EDSGER_OK:
        # the arguments have been checked above
        raise RuntimeError(f"unexpected status of the C core: {status}")
    return found


cpdef bint detect_negative_cycle(
        cnp.uint32_t[::1] csr_indptr,
        cnp.uint32_t[::1] csr_indices,
        DTYPE_t[::1] csr_data,
        DTYPE_t[::1] dist,
        int vertex_count) except -1:
    """
    Detect a negative cycle reachable from the source, with one more round of
    edge relaxation after the Bellman-Ford algorithm (SSSP).

    Parameters
    ----------
    csr_indptr : cnp.uint32_t[::1]
        pointers in the CSR format
    csr_indices : cnp.uint32_t[::1]
        indices in the CSR format
    csr_data : DTYPE_t[::1]
        data (edge weights) in the CSR format
    dist : DTYPE_t[::1]
        path lengths from the source, computed by the Bellman-Ford algorithm
    vertex_count : int
        vertex count

    Returns
    -------
    has_negative_cycle : bool
        True if negative cycle detected, False otherwise
    """
    return _detect(csr_indptr, csr_indices, csr_data, dist, vertex_count)


cpdef bint detect_negative_cycle_csc(
        cnp.uint32_t[::1] csc_indptr,
        cnp.uint32_t[::1] csc_indices,
        DTYPE_t[::1] csc_data,
        DTYPE_t[::1] dist,
        int vertex_count) except -1:
    """
    Detect a negative cycle reaching the target, with one more round of edge
    relaxation after the Bellman-Ford algorithm (STSP): dist[u] is the path
    length from u to the target, and the edge (u, v) can be relaxed if
    dist[u] > dist[v] + weight(u, v).

    Parameters
    ----------
    csc_indptr : cnp.uint32_t[::1]
        pointers in the CSC format (incoming edges by head vertex)
    csc_indices : cnp.uint32_t[::1]
        indices in the CSC format (tail vertices)
    csc_data : DTYPE_t[::1]
        data (edge weights) in the CSC format
    dist : DTYPE_t[::1]
        path lengths to the target, computed by the Bellman-Ford algorithm
    vertex_count : int
        vertex count

    Returns
    -------
    has_negative_cycle : bool
        True if negative cycle detected, False otherwise
    """
    return _detect(csc_indptr, csc_indices, csc_data, dist, vertex_count)


# author : Francois Pacull
# copyright : Architecture & Performance
# email: francois.pacull@architecture-performance.fr
# license : MIT
