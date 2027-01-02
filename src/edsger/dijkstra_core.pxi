"""
Dijkstra's algorithm: code shared by dijkstra.pyx and dijkstra_nodec.pyx.

This file is not a module. It is included by the two modules, after they have
cimported one of the two functions of the C core as `_dijkstra`:

- edsger_dijkstra_deckey : priority queue with decrease-key (dijkstra.pyx)
- edsger_dijkstra : no decrease-key, a new entry is inserted into the heap each
  time the path length of a vertex is improved, and stale entries are skipped
  when they are extracted (dijkstra_nodec.pyx)

The algorithm is in core/src/dijkstra_kernel.h.

cdef functions:

- _run
    Check the arguments, allocate the output and call _dijkstra.

cpdef functions: see the docstring of the including module.
"""

cimport numpy as cnp
import numpy as np

from edsger.commons import DTYPE_PY
from edsger.commons cimport DTYPE_t, check_graph_arguments
from edsger.core cimport (
    EDSGER_ERROR_MEMORY, EDSGER_ERROR_NEGATIVE_WEIGHT, EDSGER_OK, edsger_graph)
from libc.stdint cimport uint32_t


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
        edsger_graph graph
        uint32_t* path_ptr = NULL
        uint32_t* termination_ptr = NULL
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
        path_ptr = <uint32_t*>&path[0]
    if termination_nodes is not None and termination_nodes.shape[0] > 0:
        if np.max(termination_nodes) >= vertex_count:
            raise IndexError(
                f"termination node index is out of bounds for {vertex_count} "
                "vertices"
            )
        termination_ptr = <uint32_t*>&termination_nodes[0]
        termination_count = termination_nodes.shape[0]

    # the output array is allocated once the arguments have been checked
    path_lengths = np.empty(vertex_count, dtype=DTYPE_PY)
    dist = path_lengths

    graph.vertex_count = <uint32_t>vertex_count
    graph.edge_count = <uint32_t>indices.shape[0]
    graph.indptr = <const uint32_t*>&indptr[0]
    graph.indices = <const uint32_t*>&indices[0]
    graph.weights = &data[0]

    with nogil:
        status = _dijkstra(
            &graph,
            <uint32_t>origin_vert_idx,
            termination_ptr,
            termination_count,
            <size_t>heap_length,
            &dist[0],
            path_ptr)

    if status == EDSGER_ERROR_NEGATIVE_WEIGHT:
        raise ValueError(
            "negative edge weights are not supported by Dijkstra's algorithm"
        )
    if status == EDSGER_ERROR_MEMORY:
        raise MemoryError("unable to allocate the priority queue")
    if status != EDSGER_OK:
        # the arguments have been checked above
        raise RuntimeError(f"unexpected status of the C core: {status}")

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
