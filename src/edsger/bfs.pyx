# cython: language_level=3
# cython: boundscheck=False
# cython: wraparound=False
# cython: embedsignature=False
# cython: cdivision=True
# cython: initializedcheck=False

"""
Breadth-First Search (BFS) implementation.

cpdef functions:

- bfs_csr
    Compute BFS tree using CSR format (forward traversal). Returns predecessors.
- bfs_csc
    Compute BFS tree using CSC format (backward traversal). Returns predecessors.
- bfs_reorder_csr
    Compute BFS vertex reordering for cache optimization. Returns permutation arrays.
"""

cimport numpy as cnp

from edsger.commons cimport check_graph_arguments
from edsger.core cimport EDSGER_OK, edsger_bfs, edsger_graph
from libc.stdint cimport uint8_t, uint32_t
import numpy as np


cdef size_t _bfs(
        cnp.uint32_t[::1] indptr,
        cnp.uint32_t[::1] indices,
        int start,
        int vertex_count,
        cnp.uint32_t[::1] queue,
        cnp.uint8_t[::1] visited,
        cnp.int32_t[::1] links) except 0:
    """
    Call the breadth-first search of the C core (core/src/bfs.c): forward on
    the CSR arrays, backward on the CSC arrays.

    `queue` and `visited` have vertex_count elements: the first elements of
    `queue` are then the reached vertices, in discovery order. `links`, the
    predecessors (CSR) or the successors (CSC), may be None. Returns the number
    of reached vertices, start vertex included.
    """
    cdef:
        edsger_graph graph
        uint32_t* links_ptr = NULL
        uint32_t visited_count = 0
        int status

    # bounds checking is disabled in this module
    check_graph_arguments(indptr, indices, -1, start, vertex_count)
    if links is not None:
        # the vertex indices are smaller than 2^31
        links_ptr = <uint32_t*>&links[0]

    graph.vertex_count = <uint32_t>vertex_count
    graph.edge_count = <uint32_t>indices.shape[0]
    graph.indptr = <const uint32_t*>&indptr[0]
    graph.indices = <const uint32_t*>&indices[0]
    graph.weights = NULL

    with nogil:
        status = edsger_bfs(
            &graph, <uint32_t>start, <uint32_t*>&queue[0],
            <uint8_t*>&visited[0], links_ptr, &visited_count)
    if status != EDSGER_OK:
        # the arguments have been checked above
        raise RuntimeError(f"unexpected status of the C core: {status}")
    return visited_count


cdef cnp.ndarray _bfs_links(
        cnp.uint32_t[::1] indptr,
        cnp.uint32_t[::1] indices,
        int start_vert_idx,
        int vertex_count,
        int sentinel):
    """Check the arguments, allocate the arrays and return the links of a
    BFS."""

    # before the allocations: the vertex count may be invalid
    check_graph_arguments(indptr, indices, -1, start_vert_idx, vertex_count)

    links = np.full(vertex_count, sentinel, dtype=np.int32)
    _bfs(indptr, indices, start_vert_idx, vertex_count,
         np.empty(vertex_count, dtype=np.uint32),
         np.empty(vertex_count, dtype=np.uint8), links)
    return links


cpdef cnp.ndarray bfs_csr(
        cnp.uint32_t[::1] csr_indptr,
        cnp.uint32_t[::1] csr_indices,
        int start_vert_idx,
        int vertex_count,
        int sentinel=-9999):
    """
    Compute BFS tree using CSR format (forward traversal from start vertex).

    Parameters
    ----------
    csr_indptr : cnp.uint32_t[::1]
        Pointers in the CSR format
    csr_indices : cnp.uint32_t[::1]
        Indices in the CSR format
    start_vert_idx : int
        Starting vertex index
    vertex_count : int
        Total number of vertices
    sentinel : int, optional
        Sentinel value for unreachable nodes and start vertex (default: -9999)

    Returns
    -------
    predecessors : cnp.ndarray
        Predecessor array where predecessors[i] contains the predecessor
        of vertex i in the BFS tree. Unreachable vertices and the start
        vertex have the sentinel value.
    """
    return _bfs_links(csr_indptr, csr_indices, start_vert_idx, vertex_count, sentinel)


cpdef cnp.ndarray bfs_csc(
        cnp.uint32_t[::1] csc_indptr,
        cnp.uint32_t[::1] csc_indices,
        int start_vert_idx,
        int vertex_count,
        int sentinel=-9999):
    """
    Compute BFS tree using CSC format (backward traversal from start vertex).

    Parameters
    ----------
    csc_indptr : cnp.uint32_t[::1]
        Pointers in the CSC format
    csc_indices : cnp.uint32_t[::1]
        Indices in the CSC format
    start_vert_idx : int
        Starting vertex index
    vertex_count : int
        Total number of vertices
    sentinel : int, optional
        Sentinel value for unreachable nodes and start vertex (default: -9999)

    Returns
    -------
    predecessors : cnp.ndarray
        Predecessor array where predecessors[i] contains the successor
        of vertex i in the BFS tree (since we're traversing backward).
        Unreachable vertices and the start vertex have the sentinel value.
    """
    return _bfs_links(csc_indptr, csc_indices, start_vert_idx, vertex_count, sentinel)


cpdef tuple bfs_reorder_csr(
        cnp.uint32_t[::1] csr_indptr,
        cnp.uint32_t[::1] csr_indices,
        int start_vert_idx,
        int vertex_count):
    """
    Compute a vertex reordering in BFS discovery order, for cache locality.

    Parameters
    ----------
    csr_indptr : cnp.uint32_t[::1]
        Pointers in the CSR format
    csr_indices : cnp.uint32_t[::1]
        Indices in the CSR format
    start_vert_idx : int
        Starting vertex index for BFS traversal
    vertex_count : int
        Total number of vertices

    Returns
    -------
    permutation : cnp.ndarray (uint32)
        Array where permutation[old_id] = new_id.
        Maps original vertex IDs to BFS-ordered IDs.
    inverse_permutation : cnp.ndarray (uint32)
        Array where inverse_permutation[new_id] = old_id.
        Maps BFS-ordered IDs back to original vertex IDs.

    Notes
    -----
    - The start vertex gets new_id = 0
    - Vertices discovered earlier in BFS get lower new_ids
    - Unreachable vertices are assigned IDs at the end, in increasing order
    """

    cdef:
        size_t i, new_id
        cnp.uint32_t[::1] inverse_permutation
        cnp.uint8_t[::1] visited
        cnp.uint32_t[::1] permutation

    # before the allocations: the vertex count may be invalid
    check_graph_arguments(csr_indptr, csr_indices, -1, start_vert_idx, vertex_count)

    # the BFS queue is the inverse permutation of the reached vertices
    inverse_permutation = np.empty(vertex_count, dtype=np.uint32)
    visited = np.empty(vertex_count, dtype=np.uint8)
    permutation = np.empty(vertex_count, dtype=np.uint32)

    new_id = _bfs(csr_indptr, csr_indices, start_vert_idx, vertex_count,
                  inverse_permutation, visited, None)

    with nogil:
        # unreachable vertices at the end
        for i in range(<size_t>vertex_count):
            if visited[i] == 0:
                inverse_permutation[new_id] = <cnp.uint32_t>i
                new_id += 1

        for i in range(<size_t>vertex_count):
            permutation[inverse_permutation[i]] = <cnp.uint32_t>i

    return (np.asarray(permutation), np.asarray(inverse_permutation))


# author : Francois Pacull
# copyright : Architecture & Performance
# email: francois.pacull@architecture-performance.fr
# license : MIT
