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
import numpy as np


cdef size_t _bfs(
        const cnp.uint32_t* indptr,
        const cnp.uint32_t* indices,
        size_t start,
        cnp.uint32_t* queue,
        cnp.int8_t* visited,
        cnp.int32_t* links) noexcept nogil:
    """
    Breadth-first search from the start vertex, on a graph given in a
    compressed sparse format: forward on the CSR arrays, backward on the CSC
    arrays. All the public functions call this one.

    input
    =====
    * const cnp.uint32_t* indptr : pointers in the CSR/CSC format
    * const cnp.uint32_t* indices : indices in the CSR/CSC format
    * size_t start : start vertex index
    * cnp.uint32_t* queue : work array of vertex_count elements; its first
      elements are then the reached vertices, in discovery order (output)
    * cnp.int8_t* visited : array of vertex_count zeros; the reached vertices
      are then set to 1 (output)
    * cnp.int32_t* links : predecessor (CSR) or successor (CSC) of each reached
      vertex but the start vertex (output), or NULL

    output
    ======
    * size_t : number of reached vertices, start vertex included
    """
    cdef:
        size_t vert_idx, adj_vert_idx, idx
        size_t queue_head = 0, queue_tail = 1

    visited[start] = 1
    queue[0] = <cnp.uint32_t>start

    while queue_head < queue_tail:
        vert_idx = queue[queue_head]
        queue_head += 1

        for idx in range(<size_t>indptr[vert_idx], <size_t>indptr[vert_idx + 1]):
            adj_vert_idx = <size_t>indices[idx]
            if visited[adj_vert_idx] == 0:
                visited[adj_vert_idx] = 1
                if links != NULL:
                    links[adj_vert_idx] = <cnp.int32_t>vert_idx
                queue[queue_tail] = <cnp.uint32_t>adj_vert_idx
                queue_tail += 1

    return queue_tail


cdef cnp.ndarray _bfs_links(
        cnp.uint32_t[::1] indptr,
        cnp.uint32_t[::1] indices,
        int start_vert_idx,
        int vertex_count,
        int sentinel):
    """Check the arguments, allocate the arrays and return the links of a
    BFS."""
    cdef:
        cnp.uint32_t[::1] queue
        cnp.int8_t[::1] visited
        cnp.int32_t[::1] links

    # bounds checking is disabled in this module
    check_graph_arguments(indptr, indices, -1, start_vert_idx, vertex_count)

    queue = np.empty(vertex_count, dtype=np.uint32)
    visited = np.zeros(vertex_count, dtype=np.int8)
    links_array = np.full(vertex_count, sentinel, dtype=np.int32)
    links = links_array

    with nogil:
        _bfs(&indptr[0], &indices[0], <size_t>start_vert_idx,
             &queue[0], &visited[0], &links[0])

    return links_array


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
        cnp.int8_t[::1] visited
        cnp.uint32_t[::1] permutation

    # bounds checking is disabled in this module
    check_graph_arguments(csr_indptr, csr_indices, -1, start_vert_idx, vertex_count)

    # the BFS queue is the inverse permutation of the reached vertices
    inverse_permutation = np.empty(vertex_count, dtype=np.uint32)
    visited = np.zeros(vertex_count, dtype=np.int8)
    permutation = np.empty(vertex_count, dtype=np.uint32)

    with nogil:
        new_id = _bfs(&csr_indptr[0], &csr_indices[0], <size_t>start_vert_idx,
                      &inverse_permutation[0], &visited[0], NULL)

        # unreachable vertices at the end
        for i in range(<size_t>vertex_count):
            if visited[i] == 0:
                inverse_permutation[new_id] = <cnp.uint32_t>i
                new_id += 1

        for i in range(<size_t>vertex_count):
            permutation[inverse_permutation[i]] = <cnp.uint32_t>i

    return (np.asarray(permutation), np.asarray(inverse_permutation))


# ============================================================================ #
# tests                                                                        #
# ============================================================================ #


cdef generate_simple_graph_csr():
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


cdef generate_simple_graph_csc():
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


cpdef test_bfs_csr_01():
    """Test BFS CSR on simple graph from vertex 0."""
    cdef int UNREACHABLE = -9999
    csr_indptr, csr_indices = generate_simple_graph_csr()

    predecessors = bfs_csr(csr_indptr, csr_indices, 0, 4)

    # Expected: 0 is start, 1 and 2 have predecessor 0, 3 has predecessor 1 or 2
    assert predecessors[0] == UNREACHABLE  # start vertex
    assert predecessors[1] == 0
    assert predecessors[2] == 0
    assert predecessors[3] in [1, 2]  # could be reached from either 1 or 2


cpdef test_bfs_csc_01():
    """Test BFS CSC on simple graph to vertex 3."""
    cdef int UNREACHABLE = -9999
    csc_indptr, csc_indices = generate_simple_graph_csc()

    predecessors = bfs_csc(csc_indptr, csc_indices, 3, 4)

    # Expected: working backward from 3
    assert predecessors[3] == UNREACHABLE  # start vertex
    assert predecessors[1] in [3, UNREACHABLE] or predecessors[2] in [3, UNREACHABLE]
    assert predecessors[0] in [1, 2, UNREACHABLE]


cpdef test_bfs_unreachable():
    """Test BFS with unreachable vertices."""
    cdef int UNREACHABLE = -9999
    # Graph: 0 -> 1, 2 -> 3 (two disconnected components)
    csr_indptr = np.array([0, 1, 1, 2, 2], dtype=np.uint32)
    csr_indices = np.array([1, 3], dtype=np.uint32)

    predecessors = bfs_csr(csr_indptr, csr_indices, 0, 4)

    # From 0, can reach 1 but not 2 or 3
    assert predecessors[0] == UNREACHABLE  # start
    assert predecessors[1] == 0
    assert predecessors[2] == UNREACHABLE  # unreachable
    assert predecessors[3] == UNREACHABLE  # unreachable


cpdef test_bfs_reorder_01():
    """Test BFS reordering on simple graph."""
    csr_indptr, csr_indices = generate_simple_graph_csr()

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


cpdef test_bfs_reorder_unreachable():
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


# author : Francois Pacull
# copyright : Architecture & Performance
# email: francois.pacull@architecture-performance.fr
# license : MIT
