# cython: language_level=3
# cython: boundscheck=False
# cython: wraparound=False
# cython: embedsignature=False
# cython: cdivision=True
# cython: initializedcheck=False

"""
Connected components of a directed graph, computed by the C core
(core/src/components.c).

Both functions take the graph in CSR format and return a component label per
vertex, with the components numbered from 0 in the order of their smallest
vertex index: vertex 0 is in component 0, the smallest vertex that is not in
component 0 is in component 1, and so on.

cpdef functions:

- weak_components_csr
    Weakly connected components (the edge directions are ignored), with a
    union-find structure.
- strong_components_csr
    Strongly connected components, with Pearce's algorithm, iterative.
"""

cimport numpy as cnp

from edsger.commons cimport check_graph_arguments
from edsger.core cimport (
    EDSGER_ERROR_MEMORY, EDSGER_OK, edsger_graph, edsger_strong_components,
    edsger_weak_components)
from libc.stdint cimport uint32_t
import numpy as np

ctypedef int (*components_fn)(
    const edsger_graph*, uint32_t*, uint32_t*) noexcept nogil


cdef tuple _run(
        components_fn compute,
        cnp.uint32_t[::1] indptr,
        cnp.uint32_t[::1] indices,
        int vertex_count):
    """Check the arguments, allocate the labels and call the C core."""
    cdef:
        cnp.uint32_t[::1] labels
        edsger_graph graph
        uint32_t n_components = 0
        int status

    # bounds checking is disabled in this module
    check_graph_arguments(indptr, indices, -1, 0, vertex_count)

    labels_array = np.empty(vertex_count, dtype=np.uint32)
    labels = labels_array
    graph.vertex_count = <uint32_t>vertex_count
    graph.edge_count = <uint32_t>indices.shape[0]
    graph.indptr = <const uint32_t*>&indptr[0]
    graph.indices = <const uint32_t*>&indices[0]
    graph.weights = NULL

    with nogil:
        status = compute(&graph, <uint32_t*>&labels[0], &n_components)
    if status == EDSGER_ERROR_MEMORY:
        raise MemoryError("unable to allocate the work arrays")
    if status != EDSGER_OK:
        # the arguments have been checked above
        raise RuntimeError(f"unexpected status of the C core: {status}")
    return labels_array, <int>n_components


cpdef tuple weak_components_csr(
        cnp.uint32_t[::1] csr_indptr,
        cnp.uint32_t[::1] csr_indices,
        int vertex_count):
    """
    Compute the weakly connected components of a directed graph.

    Two vertices are in the same weakly connected component if they are
    connected by a path when the edge directions are ignored. The edges are
    merged in a union-find forest, where the root of each tree is its smallest
    vertex.

    Parameters
    ----------
    csr_indptr : cnp.uint32_t[::1]
        Pointers in the CSR format
    csr_indices : cnp.uint32_t[::1]
        Indices in the CSR format
    vertex_count : int
        Total number of vertices

    Returns
    -------
    labels : cnp.ndarray
        Component label of each vertex (uint32), numbered from 0 in the order
        of the smallest vertex of each component.
    n_components : int
        Number of components.
    """
    return _run(edsger_weak_components, csr_indptr, csr_indices, vertex_count)


cpdef tuple strong_components_csr(
        cnp.uint32_t[::1] csr_indptr,
        cnp.uint32_t[::1] csr_indices,
        int vertex_count):
    """
    Compute the strongly connected components of a directed graph.

    Two vertices are in the same strongly connected component if there is a
    path from each one to the other. This is Pearce's algorithm (D. J. Pearce,
    "A space-efficient algorithm for finding strongly connected components",
    Information Processing Letters, 2016), a variant of Tarjan's algorithm,
    with an explicit stack instead of recursion.

    Parameters
    ----------
    csr_indptr : cnp.uint32_t[::1]
        Pointers in the CSR format
    csr_indices : cnp.uint32_t[::1]
        Indices in the CSR format
    vertex_count : int
        Total number of vertices

    Returns
    -------
    labels : cnp.ndarray
        Component label of each vertex (uint32), numbered from 0 in the order
        of the smallest vertex of each component.
    n_components : int
        Number of components.
    """
    return _run(edsger_strong_components, csr_indptr, csr_indices, vertex_count)


# author : Francois Pacull
# copyright : Architecture & Performance
# email: francois.pacull@architecture-performance.fr
# license : MIT
