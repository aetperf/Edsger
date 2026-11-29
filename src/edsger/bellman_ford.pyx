# cython: language_level=3
# cython: boundscheck=False
# cython: wraparound=False
# cython: embedsignature=False
# cython: cdivision=True
# cython: initializedcheck=False

"""
An implementation of the Bellman-Ford algorithm.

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

from edsger.commons cimport DTYPE_INF, DTYPE_t, check_graph_arguments
from edsger.commons import DTYPE_INF_PY, DTYPE_PY


cdef void _bellman_ford(
        const cnp.uint32_t* indptr,
        const cnp.uint32_t* indices,
        const DTYPE_t* data,
        DTYPE_t* dist,
        cnp.uint32_t* path,
        cnp.uint8_t* active,
        size_t vertex_count) noexcept nogil:
    """
    Bellman-Ford algorithm on a graph given in a compressed sparse format: SSSP
    on the CSR arrays, STSP on the CSC arrays. All the public functions call
    this one.

    Each round scans the vertices in index order and relaxes their edges, at
    most vertex_count - 1 rounds, until a round changes nothing. Only the
    active vertices are scanned: the ones whose path length improved since
    they were last scanned, the other ones would relax their edges with the
    same value again, which changes nothing. The path lengths after each round
    are those of the plain algorithm, which scans all the vertices.

    input
    =====
    * const cnp.uint32_t* indptr : pointers in the CSR/CSC format
    * const cnp.uint32_t* indices : indices in the CSR/CSC format
    * const DTYPE_t* data : edge weights in the CSR/CSC format
    * DTYPE_t* dist : path lengths, DTYPE_INF except 0 for the origin (input),
      shortest path lengths (output)
    * cnp.uint32_t* path : predecessor/successor of each vertex (output), or
      NULL if the paths are not tracked
    * cnp.uint8_t* active : 1 for the origin vertex, 0 for the other ones
    * size_t vertex_count : vertex count
    """
    cdef:
        size_t _round, vert_idx, adj_vert_idx, idx, idx_end
        DTYPE_t vert_val, new_dist
        bint changed

    # vertex_count >= 1, checked by the caller
    for _round in range(vertex_count - 1):
        changed = False
        for vert_idx in range(vertex_count):
            if not active[vert_idx]:
                continue
            active[vert_idx] = 0
            vert_val = dist[vert_idx]
            idx_end = <size_t>indptr[vert_idx + 1]
            for idx in range(<size_t>indptr[vert_idx], idx_end):
                adj_vert_idx = <size_t>indices[idx]
                new_dist = vert_val + data[idx]
                if dist[adj_vert_idx] > new_dist:
                    dist[adj_vert_idx] = new_dist
                    active[adj_vert_idx] = 1
                    if path != NULL:
                        path[adj_vert_idx] = <cnp.uint32_t>vert_idx
                    changed = True
        if not changed:
            break


cdef cnp.ndarray _run(
        cnp.uint32_t[::1] indptr,
        cnp.uint32_t[::1] indices,
        DTYPE_t[::1] data,
        cnp.uint32_t[::1] path,
        int origin_vert_idx,
        int vertex_count):
    """
    Check the arguments, allocate the output and call _bellman_ford. `path`,
    the predecessors (CSR) or the successors (CSC), may be None.
    """
    cdef:
        DTYPE_t[::1] dist
        cnp.uint8_t[::1] active
        cnp.uint32_t* path_ptr = NULL

    # bounds checking is disabled in this module
    check_graph_arguments(
        indptr, indices, data.shape[0], origin_vert_idx, vertex_count)
    if path is not None:
        if path.shape[0] < vertex_count:
            raise ValueError(
                f"the path array has {path.shape[0]} elements for "
                f"{vertex_count} vertices"
            )
        path_ptr = &path[0]

    # the output array is allocated once the arguments have been checked
    path_lengths = np.full(vertex_count, DTYPE_INF_PY, dtype=DTYPE_PY)
    dist = path_lengths
    dist[origin_vert_idx] = 0.0
    active = np.zeros(vertex_count, dtype=np.uint8)
    active[origin_vert_idx] = 1

    with nogil:
        _bellman_ford(&indptr[0], &indices[0], &data[0], &dist[0], path_ptr,
                      &active[0], <size_t>vertex_count)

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


cdef bint _has_relaxable_edge(
        const cnp.uint32_t* indptr,
        const cnp.uint32_t* indices,
        const DTYPE_t* data,
        const DTYPE_t* dist,
        size_t vertex_count) noexcept nogil:
    """
    Whether an edge can still be relaxed after the Bellman-Ford rounds, which
    means that there is a negative cycle. The same code serves both
    orientations: for each reached vertex v and each edge of v in the
    compressed format, with the other end w and the weight c, the edge can be
    relaxed if dist[w] > dist[v] + c.

    - CSR and SSSP distances: v is the tail, w the head, dist the distance
      from the source.
    - CSC and STSP distances: v is the head, w the tail, dist the distance to
      the target.
    """
    cdef:
        size_t vert_idx, idx
        DTYPE_t vert_val

    for vert_idx in range(vertex_count):
        vert_val = dist[vert_idx]
        if vert_val == DTYPE_INF:
            # not reached
            continue
        for idx in range(<size_t>indptr[vert_idx], <size_t>indptr[vert_idx + 1]):
            if dist[<size_t>indices[idx]] > vert_val + data[idx]:
                return True
    return False


cdef bint _detect(
        cnp.uint32_t[::1] indptr,
        cnp.uint32_t[::1] indices,
        DTYPE_t[::1] data,
        DTYPE_t[::1] dist,
        int vertex_count) except -1:
    """Check the arguments and call _has_relaxable_edge."""
    cdef bint found

    # bounds checking is disabled in this module
    check_graph_arguments(indptr, indices, data.shape[0], 0, vertex_count)
    if dist.shape[0] < vertex_count:
        raise ValueError(
            f"the distance array has {dist.shape[0]} elements for "
            f"{vertex_count} vertices"
        )
    with nogil:
        found = _has_relaxable_edge(
            &indptr[0], &indices[0], &data[0], &dist[0], <size_t>vertex_count)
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
