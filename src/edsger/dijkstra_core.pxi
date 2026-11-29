"""
Dijkstra's algorithm: code shared by dijkstra.pyx and dijkstra_nodec.pyx.

This file is not a module. It is included by the two modules, after they have
defined the compile-time constant LAZY:

- LAZY = 0 : priority queue with decrease-key (dijkstra.pyx)
- LAZY = 1 : no decrease-key, a new entry is inserted into the heap each time
  the path length of a vertex is improved, and stale entries are skipped when
  they are extracted (dijkstra_nodec.pyx)

LAZY is a C constant: the branches that depend on it are removed by the C
compiler, each module only contains the code of its own variant.

cdef functions:

- _dijkstra
    Dijkstra's algorithm, from one origin vertex.
- _run
    Check the arguments, allocate the output and call _dijkstra.

cpdef functions: see the docstring of the including module.
"""

cimport numpy as cnp
import numpy as np

from edsger.commons import DTYPE_PY
from edsger.commons cimport DTYPE_INF, DTYPE_t, check_graph_arguments
from libc.stdlib cimport calloc, free
from edsger.pq_4ary_inline cimport (
    HeapNode, MinHeap, heap_init, heap_release, heap_pop, heap_push, sift_up,
    prefetch_t0, thp_alloc_array, thp_free)


cdef int _dijkstra(
        const cnp.uint32_t* indptr,
        const cnp.uint32_t* indices,
        const DTYPE_t* data,
        DTYPE_t* dist,
        cnp.uint32_t* path,
        const cnp.uint32_t* termination_nodes,
        size_t termination_count,
        size_t origin,
        size_t vertex_count,
        size_t heap_length) noexcept nogil:
    """
    Dijkstra's algorithm, from one origin vertex, on a graph given in a
    compressed sparse format. All the public functions call this one: SSSP on
    the CSR arrays, STSP on the CSC arrays.

    The tentative path lengths are stored in `dist`, which is also the
    output: DTYPE_INF means that the vertex has not been reached. Since the
    edge weights are non-negative, the path length of a scanned vertex cannot
    be improved, so that no vertex state is needed: an edge is relaxed if and
    only if it improves the path length of its head vertex.

    With decrease-key (LAZY = 0), the head vertex is then inserted into the
    heap if its path length was DTYPE_INF, or has its key decreased
    otherwise.

    Without decrease-key (LAZY = 1), a new entry is inserted into the heap
    in both cases. The keys inserted for a given vertex are strictly
    decreasing, so that an extracted entry is stale, and skipped, if and only
    if its key is larger than the path length of its vertex. With
    non-negative edge weights, each vertex is scanned once and each edge is
    relaxed at most once.

    A negative edge weight is detected when the edge is relaxed: the path
    length of its head vertex is then smaller than the one of the vertex being
    scanned. The algorithm stops with an error code, in both variants: it would
    otherwise corrupt the heap (LAZY = 0) or possibly loop forever (LAZY = 1).

    With termination nodes, the algorithm stops once all of them have been
    scanned: their path lengths are then final.

    input
    =====
    * const cnp.uint32_t* indptr : pointers in the CSR/CSC format
    * const cnp.uint32_t* indices : indices in the CSR/CSC format
    * const DTYPE_t* data : edge weights in the CSR/CSC format
    * DTYPE_t* dist : path length of each vertex (output)
    * cnp.uint32_t* path : predecessor/successor of each vertex (output), or
      NULL if the paths are not tracked
    * const cnp.uint32_t* termination_nodes : vertices for early termination,
      or NULL
    * size_t termination_count : number of termination nodes, 0 for no early
      termination
    * size_t origin : origin vertex index
    * size_t vertex_count : vertex count
    * size_t heap_length : initial capacity of the heap, which grows if
      needed

    output
    ======
    * int : 0 on success, -1 if a memory allocation failed, -2 if a negative
      edge weight was found
    """

    cdef:
        size_t i, idx, edge_end, tail_vert_idx, head_vert_idx
        size_t next_vert_idx, next_idx
        # early termination: number of distinct termination nodes not scanned
        # yet, and a flag for each vertex telling whether it is one of them
        size_t targets_left = 0
        cnp.uint8_t* is_target = NULL
        DTYPE_t tail_vert_val, head_vert_val, head_vert_val_old
        cnp.uint32_t* pos = NULL
        MinHeap heap
        HeapNode top
        int status = 0

    # heap index of each vertex, for the decrease-key operation: it does not
    # need to be initialized
    if not LAZY:
        pos = <cnp.uint32_t*> thp_alloc_array(vertex_count, sizeof(cnp.uint32_t))
        if pos == NULL:
            return -1
    if heap_init(&heap, heap_length) != 0:
        if not LAZY:
            thp_free(pos, vertex_count * sizeof(cnp.uint32_t))
        return -1

    if termination_count > 0:
        is_target = <cnp.uint8_t*> calloc(vertex_count, sizeof(cnp.uint8_t))
        if is_target == NULL:
            if not LAZY:
                thp_free(pos, vertex_count * sizeof(cnp.uint32_t))
            heap_release(&heap)
            return -1
        for i in range(termination_count):
            if not is_target[termination_nodes[i]]:
                is_target[termination_nodes[i]] = 1
                targets_left += 1

    # all vertices have an INFINITY path length
    for i in range(vertex_count):
        dist[i] = DTYPE_INF

    # the origin vertex is inserted into the heap with a zero key (the heap
    # has room for at least one node: the insertion cannot fail)
    dist[origin] = 0.0
    heap_push(&heap, pos, 0.0, <cnp.uint32_t>origin)

    # main loop
    while heap.size > 0:

        # extract the entry with min key
        top = heap_pop(&heap, pos)
        tail_vert_idx = top.vert
        tail_vert_val = top.key
        if heap.size > 0:
            # The new root is most likely the next vertex to be scanned, and
            # its children the ones after that. Their adjacency data is
            # requested now, so that it is in the cache when it is needed, as
            # well as the path length read by the stale entry test.
            next_vert_idx = heap.nodes[0].vert
            if LAZY:
                prefetch_t0(<void*>&dist[next_vert_idx])
            next_idx = indptr[next_vert_idx]
            if next_idx < indptr[next_vert_idx + 1]:
                prefetch_t0(<void*>&data[next_idx])
                prefetch_t0(<void*>&dist[indices[next_idx]])
            if heap.size > 4:
                for i in range(1, 5):
                    next_idx = indptr[heap.nodes[i].vert]
                    prefetch_t0(<void*>&indices[next_idx])
                    prefetch_t0(<void*>&data[next_idx])

        # skip stale entries: the path length of the vertex has been improved
        # since this entry was inserted
        if LAZY and tail_vert_val > dist[tail_vert_idx]:
            continue

        # Early termination: the path length of a vertex is final when it is
        # scanned (each vertex is scanned once, stale entries are skipped
        # above), the search stops once all the termination nodes are.
        if is_target != NULL and is_target[tail_vert_idx]:
            targets_left -= 1
            if targets_left == 0:
                break

        # loop on outgoing edges
        edge_end = indptr[tail_vert_idx + 1]
        for idx in range(indptr[tail_vert_idx], edge_end):

            head_vert_idx = indices[idx]
            head_vert_val = tail_vert_val + data[idx]
            if head_vert_val < tail_vert_val:
                # negative edge weight: the path length of a scanned vertex
                # could be improved, decrease-key would then corrupt the heap.
                # Leave the main loop.
                status = -2
                break
            head_vert_val_old = dist[head_vert_idx]

            if head_vert_val < head_vert_val_old:
                dist[head_vert_idx] = head_vert_val
                if LAZY or head_vert_val_old == DTYPE_INF:
                    # insert a new entry: first visit of the vertex, or any
                    # improvement of its path length without decrease-key
                    prefetch_t0(<void*>&indptr[head_vert_idx])
                    if heap_push(
                            &heap, pos, head_vert_val,
                            <cnp.uint32_t>head_vert_idx) != 0:
                        status = -1
                        break
                else:
                    # already in the heap: decrease key
                    sift_up(
                        heap.nodes, pos, pos[head_vert_idx], head_vert_val,
                        <cnp.uint32_t>head_vert_idx)
                if path != NULL:
                    path[head_vert_idx] = <cnp.uint32_t>tail_vert_idx

        if status != 0:
            # leave the main loop
            break

    # cleanup
    free(is_target)
    if not LAZY:
        thp_free(pos, vertex_count * sizeof(cnp.uint32_t))
    heap_release(&heap)

    return status


cdef cnp.ndarray _run(
        cnp.uint32_t[::1] indptr,
        cnp.uint32_t[::1] indices,
        DTYPE_t[::1] data,
        cnp.uint32_t[::1] path,
        cnp.uint32_t[::1] termination_nodes,
        int origin_vert_idx,
        int vertex_count,
        int heap_length):
    """
    Allocate the path length array, run Dijkstra's algorithm and return the
    path lengths: for each vertex, or for each termination node if any.

    `path` and `termination_nodes` may be None.

    The arguments are checked for consistency, in constant time. The content
    of the graph arrays is assumed to be valid: non-decreasing pointers,
    indices smaller than the vertex count, non-negative weights. The graphs
    built by edsger.path.Dijkstra are. For arrays coming from somewhere else,
    edsger.commons.validate_graph checks them, in linear time: it is meant to
    be called once per graph, not before each run.
    """

    cdef:
        cnp.ndarray path_lengths
        DTYPE_t[::1] dist
        cnp.uint32_t* path_ptr = NULL
        cnp.uint32_t* termination_ptr = NULL
        size_t termination_count = 0
        int status

    # bounds checking is disabled in this module
    check_graph_arguments(
        indptr, indices, data.shape[0], origin_vert_idx, vertex_count)
    if heap_length < 0:
        raise ValueError(f"the heap length should not be negative, got {heap_length}")
    if path is not None:
        if path.shape[0] < vertex_count:
            raise ValueError(
                f"the path array has {path.shape[0]} elements for {vertex_count} "
                "vertices"
            )
        path_ptr = &path[0]
    if termination_nodes is not None and termination_nodes.shape[0] > 0:
        if np.max(termination_nodes) >= vertex_count:
            raise IndexError(
                f"termination node index is out of bounds for {vertex_count} "
                "vertices"
            )
        termination_ptr = &termination_nodes[0]
        termination_count = termination_nodes.shape[0]

    # the output array is allocated once the arguments have been checked
    path_lengths = np.empty(vertex_count, dtype=DTYPE_PY)
    dist = path_lengths

    with nogil:
        status = _dijkstra(
            &indptr[0],
            &indices[0],
            &data[0],
            &dist[0],
            path_ptr,
            termination_ptr,
            termination_count,
            <size_t>origin_vert_idx,
            <size_t>vertex_count,
            <size_t>heap_length)

    if status == -2:
        raise ValueError(
            "negative edge weights are not supported by Dijkstra's algorithm"
        )
    if status != 0:
        raise MemoryError("unable to allocate the priority queue")

    if termination_nodes is not None:
        # only the termination nodes' results
        return path_lengths[np.asarray(termination_nodes)]

    return path_lengths


cpdef cnp.ndarray compute_sssp(
        cnp.uint32_t[::1] csr_indptr,
        cnp.uint32_t[::1] csr_indices,
        DTYPE_t[::1] csr_data,
        int source_vert_idx,
        int vertex_count,
        int heap_length):
    """
    Compute the single-source shortest path lengths (from one vertex to all
    vertices).

    Parameters
    ----------
    csr_indptr : cnp.uint32_t[::1]
        pointers in the CSR format
    csr_indices : cnp.uint32_t[::1]
        indices in the CSR format
    csr_data : DTYPE_t[::1]
        data (edge weights) in the CSR format, non-negative
    source_vert_idx : int
        source vertex index
    vertex_count : int
        vertex count
    heap_length : int
        initial capacity of the heap, which grows if needed

    Returns
    -------
    path_lengths : cnp.ndarray
        shortest path length of each vertex
    """

    return _run(
        csr_indptr, csr_indices, csr_data, None, None,
        source_vert_idx, vertex_count, heap_length)


cpdef cnp.ndarray compute_sssp_early_termination(
        cnp.uint32_t[::1] csr_indptr,
        cnp.uint32_t[::1] csr_indices,
        DTYPE_t[::1] csr_data,
        cnp.uint32_t[::1] termination_nodes,
        int source_vert_idx,
        int vertex_count,
        int heap_length):
    """
    Compute the single-source shortest path lengths (from one vertex to all
    vertices): the algorithm stops once the path lengths of the termination
    nodes are final.

    Parameters
    ----------
    csr_indptr : cnp.uint32_t[::1]
        pointers in the CSR format
    csr_indices : cnp.uint32_t[::1]
        indices in the CSR format
    csr_data : DTYPE_t[::1]
        data (edge weights) in the CSR format, non-negative
    termination_nodes : cnp.uint32_t[::1]
        vertices at which the algorithm stops, once their path lengths are final
    source_vert_idx : int
        source vertex index
    vertex_count : int
        vertex count
    heap_length : int
        initial capacity of the heap, which grows if needed

    Returns
    -------
    path_lengths : cnp.ndarray
        path length of each termination node, in the given order
    """

    return _run(
        csr_indptr, csr_indices, csr_data, None, termination_nodes,
        source_vert_idx, vertex_count, heap_length)


cpdef cnp.ndarray compute_sssp_w_path(
        cnp.uint32_t[::1] csr_indptr,
        cnp.uint32_t[::1] csr_indices,
        DTYPE_t[::1] csr_data,
        cnp.uint32_t[::1] predecessor,
        int source_vert_idx,
        int vertex_count,
        int heap_length):
    """
    Compute the single-source shortest path lengths (from one vertex to all
    vertices): the predecessors are stored for the path reconstruction.

    Parameters
    ----------
    csr_indptr : cnp.uint32_t[::1]
        pointers in the CSR format
    csr_indices : cnp.uint32_t[::1]
        indices in the CSR format
    csr_data : DTYPE_t[::1]
        data (edge weights) in the CSR format, non-negative
    predecessor : cnp.uint32_t[::1]
        predecessor of each vertex (output), for the path reconstruction
    source_vert_idx : int
        source vertex index
    vertex_count : int
        vertex count
    heap_length : int
        initial capacity of the heap, which grows if needed

    Returns
    -------
    path_lengths : cnp.ndarray
        shortest path length of each vertex
    """

    return _run(
        csr_indptr, csr_indices, csr_data, predecessor, None,
        source_vert_idx, vertex_count, heap_length)


cpdef cnp.ndarray compute_sssp_w_path_early_termination(
        cnp.uint32_t[::1] csr_indptr,
        cnp.uint32_t[::1] csr_indices,
        DTYPE_t[::1] csr_data,
        cnp.uint32_t[::1] predecessor,
        cnp.uint32_t[::1] termination_nodes,
        int source_vert_idx,
        int vertex_count,
        int heap_length):
    """
    Compute the single-source shortest path lengths (from one vertex to all
    vertices): the predecessors are stored for the path reconstruction, and the
    algorithm stops once the path lengths of the termination nodes are final.

    Parameters
    ----------
    csr_indptr : cnp.uint32_t[::1]
        pointers in the CSR format
    csr_indices : cnp.uint32_t[::1]
        indices in the CSR format
    csr_data : DTYPE_t[::1]
        data (edge weights) in the CSR format, non-negative
    predecessor : cnp.uint32_t[::1]
        predecessor of each vertex (output), for the path reconstruction
    termination_nodes : cnp.uint32_t[::1]
        vertices at which the algorithm stops, once their path lengths are final
    source_vert_idx : int
        source vertex index
    vertex_count : int
        vertex count
    heap_length : int
        initial capacity of the heap, which grows if needed

    Returns
    -------
    path_lengths : cnp.ndarray
        path length of each termination node, in the given order
    """

    return _run(
        csr_indptr, csr_indices, csr_data, predecessor, termination_nodes,
        source_vert_idx, vertex_count, heap_length)


cpdef cnp.ndarray compute_stsp(
        cnp.uint32_t[::1] csc_indptr,
        cnp.uint32_t[::1] csc_indices,
        DTYPE_t[::1] csc_data,
        int target_vert_idx,
        int vertex_count,
        int heap_length):
    """
    Compute the single-target shortest path lengths (from all vertices to one
    vertex).

    Parameters
    ----------
    csc_indptr : cnp.uint32_t[::1]
        pointers in the CSC format
    csc_indices : cnp.uint32_t[::1]
        indices in the CSC format
    csc_data : DTYPE_t[::1]
        data (edge weights) in the CSC format, non-negative
    target_vert_idx : int
        target vertex index
    vertex_count : int
        vertex count
    heap_length : int
        initial capacity of the heap, which grows if needed

    Returns
    -------
    path_lengths : cnp.ndarray
        shortest path length of each vertex
    """

    return _run(
        csc_indptr, csc_indices, csc_data, None, None,
        target_vert_idx, vertex_count, heap_length)


cpdef cnp.ndarray compute_stsp_w_path(
        cnp.uint32_t[::1] csc_indptr,
        cnp.uint32_t[::1] csc_indices,
        DTYPE_t[::1] csc_data,
        cnp.uint32_t[::1] successor,
        int target_vert_idx,
        int vertex_count,
        int heap_length):
    """
    Compute the single-target shortest path lengths (from all vertices to one
    vertex): the successors are stored for the path reconstruction.

    Parameters
    ----------
    csc_indptr : cnp.uint32_t[::1]
        pointers in the CSC format
    csc_indices : cnp.uint32_t[::1]
        indices in the CSC format
    csc_data : DTYPE_t[::1]
        data (edge weights) in the CSC format, non-negative
    successor : cnp.uint32_t[::1]
        successor of each vertex (output), for the path reconstruction
    target_vert_idx : int
        target vertex index
    vertex_count : int
        vertex count
    heap_length : int
        initial capacity of the heap, which grows if needed

    Returns
    -------
    path_lengths : cnp.ndarray
        shortest path length of each vertex
    """

    return _run(
        csc_indptr, csc_indices, csc_data, successor, None,
        target_vert_idx, vertex_count, heap_length)


cpdef cnp.ndarray compute_stsp_early_termination(
        cnp.uint32_t[::1] csc_indptr,
        cnp.uint32_t[::1] csc_indices,
        DTYPE_t[::1] csc_data,
        cnp.uint32_t[::1] termination_nodes,
        int target_vert_idx,
        int vertex_count,
        int heap_length):
    """
    Compute the single-target shortest path lengths (from all vertices to one
    vertex): the algorithm stops once the path lengths of the termination nodes
    are final.

    Parameters
    ----------
    csc_indptr : cnp.uint32_t[::1]
        pointers in the CSC format
    csc_indices : cnp.uint32_t[::1]
        indices in the CSC format
    csc_data : DTYPE_t[::1]
        data (edge weights) in the CSC format, non-negative
    termination_nodes : cnp.uint32_t[::1]
        vertices at which the algorithm stops, once their path lengths are final
    target_vert_idx : int
        target vertex index
    vertex_count : int
        vertex count
    heap_length : int
        initial capacity of the heap, which grows if needed

    Returns
    -------
    path_lengths : cnp.ndarray
        path length of each termination node, in the given order
    """

    return _run(
        csc_indptr, csc_indices, csc_data, None, termination_nodes,
        target_vert_idx, vertex_count, heap_length)


cpdef cnp.ndarray compute_stsp_w_path_early_termination(
        cnp.uint32_t[::1] csc_indptr,
        cnp.uint32_t[::1] csc_indices,
        DTYPE_t[::1] csc_data,
        cnp.uint32_t[::1] successor,
        cnp.uint32_t[::1] termination_nodes,
        int target_vert_idx,
        int vertex_count,
        int heap_length):
    """
    Compute the single-target shortest path lengths (from all vertices to one
    vertex): the successors are stored for the path reconstruction, and the
    algorithm stops once the path lengths of the termination nodes are final.

    Parameters
    ----------
    csc_indptr : cnp.uint32_t[::1]
        pointers in the CSC format
    csc_indices : cnp.uint32_t[::1]
        indices in the CSC format
    csc_data : DTYPE_t[::1]
        data (edge weights) in the CSC format, non-negative
    successor : cnp.uint32_t[::1]
        successor of each vertex (output), for the path reconstruction
    termination_nodes : cnp.uint32_t[::1]
        vertices at which the algorithm stops, once their path lengths are final
    target_vert_idx : int
        target vertex index
    vertex_count : int
        vertex count
    heap_length : int
        initial capacity of the heap, which grows if needed

    Returns
    -------
    path_lengths : cnp.ndarray
        path length of each termination node, in the given order
    """

    return _run(
        csc_indptr, csc_indices, csc_data, successor, termination_nodes,
        target_vert_idx, vertex_count, heap_length)


# author : Francois Pacull
# copyright : Architecture & Performance
# email: francois.pacull@architecture-performance.fr
# license : MIT
