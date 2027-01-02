# cython: language_level=3
# cython: boundscheck=False
# cython: wraparound=False
# cython: embedsignature=False
# cython: cdivision=True
# cython: initializedcheck=False

"""
Power iterations for the centrality measures: PageRank, HITS and Katz. They are
in the C core (core/src/centrality.c).

The graph is given in CSC format (pull-based iterations: each vertex sums the
values of its predecessors) and, for HITS, also in CSR format.

The iteration count is returned with the result: it is -1 if the iterations
did not converge within `max_iter` iterations, or stopped early because they
diverge or produce NaN values.

cpdef functions:

- pagerank_csc
    PageRank by power iteration, with the graph in CSC format.
- hits_csr_csc
    HITS hubs and authorities by power iteration, with the graph in CSR and
    CSC formats.
- katz_csc
    Katz centrality by power iteration, with the graph in CSC format.
"""

cimport numpy as cnp

import numpy as np

from edsger.commons cimport check_indices, check_pointers
from edsger.core cimport (
    EDSGER_ERROR_CONVERGENCE, EDSGER_ERROR_MEMORY, EDSGER_OK, edsger_graph,
    edsger_hits, edsger_katz, edsger_pagerank)
from libc.stdint cimport uint32_t


cdef int _check_compressed(
        cnp.uint32_t[::1] indptr,
        cnp.uint32_t[::1] indices,
        cnp.float64_t[::1] data,
        bint weighted,
        Py_ssize_t vertex_count) except -1:
    """
    Check a graph in CSR or CSC format, in linear time: bounds checking is
    disabled in this module, and the indices are used as array indices. This
    is cheaper than one iteration.
    """
    cdef Py_ssize_t edge_count = indices.shape[0]

    if vertex_count < 1 or indptr.shape[0] != vertex_count + 1:
        raise ValueError(
            f"the pointer array should have vertex_count + 1 = {vertex_count + 1} "
            f"elements, got {indptr.shape[0]}"
        )
    check_pointers(indptr, edge_count)
    if weighted and data.shape[0] != edge_count:
        raise ValueError(
            f"the edge data array has {data.shape[0]} elements, the index array has "
            f"{edge_count} elements"
        )
    check_indices(indices, vertex_count, "indices", "vertex count")
    return 0


cdef int _check_vector(
        cnp.float64_t[::1] vector, str name, Py_ssize_t vertex_count) except -1:
    if vector.shape[0] != vertex_count:
        raise ValueError(
            f"{name} should have one element per vertex: {vertex_count}, got "
            f"{vector.shape[0]}"
        )
    return 0


cdef int _check_iteration_arguments(double tol, int max_iter) except -1:
    if not tol > 0.0:
        raise ValueError(f"tol should be positive, got {tol}")
    if max_iter < 1:
        raise ValueError(f"max_iter should be at least 1, got {max_iter}")
    return 0


cdef edsger_graph _graph(
        cnp.uint32_t[::1] indptr,
        cnp.uint32_t[::1] indices,
        cnp.float64_t[::1] data,
        bint weighted) noexcept:
    """The graph as an argument of the C core, from checked arrays."""
    cdef edsger_graph graph
    graph.vertex_count = <uint32_t>(indptr.shape[0] - 1)
    graph.edge_count = <uint32_t>indices.shape[0]
    graph.indptr = <const uint32_t*>&indptr[0]
    graph.indices = <const uint32_t*>&indices[0]
    graph.weights = &data[0] if weighted else NULL
    return graph


cdef int _iteration_count(int status, uint32_t iterations) except -2:
    """Iteration count, or -1 if not converged, from the status of the core."""
    if status == EDSGER_OK:
        return <int>iterations
    if status == EDSGER_ERROR_CONVERGENCE:
        return -1
    if status == EDSGER_ERROR_MEMORY:
        raise MemoryError("unable to allocate the work arrays")
    # the arguments have been checked before
    raise RuntimeError(f"unexpected status of the C core: {status}")


cpdef tuple pagerank_csc(
        cnp.uint32_t[::1] csc_indptr,
        cnp.uint32_t[::1] csc_indices,
        cnp.float64_t[::1] csc_data,
        bint weighted,
        cnp.float64_t[::1] inv_out_weight,
        cnp.float64_t[::1] teleport,
        cnp.float64_t[::1] dangling_weights,
        cnp.float64_t[::1] x0,
        double damping,
        double tol,
        int max_iter):
    """
    PageRank by power iteration, pull-based on the CSC format:

        x[v] <- damping * (sum_{u -> v} x[u] w(u, v) / W(u)
                           + dangling_sum * dangling_weights[v])
                + (1 - damping) * teleport[v]

    where W(u) is the out-weight of u and dangling_sum the sum of x over the
    dangling vertices: the vertices with inv_out_weight = 0.

    Parameters
    ----------
    csc_indptr, csc_indices : cnp.uint32_t[::1]
        Graph in CSC format: the predecessors of each vertex.
    csc_data : cnp.float64_t[::1]
        Edge weights in CSC format, ignored (and possibly empty) if not
        weighted.
    weighted : bint
        Whether to use the edge weights, or 1 for all the edges.
    inv_out_weight : cnp.float64_t[::1]
        Inverse of the out-weight (out-degree if not weighted) of each vertex,
        0 for the dangling vertices.
    teleport : cnp.float64_t[::1]
        Teleportation (personalization) distribution.
    dangling_weights : cnp.float64_t[::1]
        Distribution over which the value of the dangling vertices is spread.
    x0 : cnp.float64_t[::1]
        Starting vector.
    damping : double
        Damping factor, in [0, 1].
    tol : double
        The iterations stop when the L1 norm of the change of x is below tol.
    max_iter : int
        Maximum number of iterations.

    Returns
    -------
    tuple[cnp.ndarray, int]
        The PageRank vector and the iteration count, -1 if not converged.
    """
    cdef:
        Py_ssize_t vertex_count = csc_indptr.shape[0] - 1
        edsger_graph graph
        uint32_t iterations = 0
        int status
        cnp.float64_t[::1] x

    # bounds checking is disabled in this module
    _check_compressed(csc_indptr, csc_indices, csc_data, weighted, vertex_count)
    _check_vector(inv_out_weight, "inv_out_weight", vertex_count)
    _check_vector(teleport, "teleport", vertex_count)
    _check_vector(dangling_weights, "dangling_weights", vertex_count)
    _check_vector(x0, "x0", vertex_count)
    _check_iteration_arguments(tol, max_iter)
    if not (0.0 <= damping <= 1.0):
        raise ValueError(f"damping should be in [0, 1], got {damping}")

    values = np.empty(vertex_count, dtype=np.float64)
    x = values
    graph = _graph(csc_indptr, csc_indices, csc_data, weighted)
    with nogil:
        status = edsger_pagerank(
            &graph, &inv_out_weight[0], &teleport[0], &dangling_weights[0],
            &x0[0], damping, tol, <uint32_t>max_iter, NULL, NULL, &x[0],
            &iterations)

    return values, _iteration_count(status, iterations)


cpdef tuple hits_csr_csc(
        cnp.uint32_t[::1] csr_indptr,
        cnp.uint32_t[::1] csr_indices,
        cnp.float64_t[::1] csr_data,
        cnp.uint32_t[::1] csc_indptr,
        cnp.uint32_t[::1] csc_indices,
        cnp.float64_t[::1] csc_data,
        bint weighted,
        cnp.float64_t[::1] h0,
        double tol,
        int max_iter):
    """
    HITS hubs and authorities by power iteration:

        a[v] <- sum_{u -> v} h[u] w(u, v)    (pull on the CSC format)
        h[u] <- sum_{u -> v} a[v] w(u, v)    (pull on the CSR format)

    then h and a are divided by their largest element. The iterations stop
    when the L1 norm of the change of h is below tol.

    Parameters
    ----------
    csr_indptr, csr_indices : cnp.uint32_t[::1]
        Graph in CSR format: the successors of each vertex.
    csr_data : cnp.float64_t[::1]
        Edge weights in CSR format, ignored (and possibly empty) if not
        weighted.
    csc_indptr, csc_indices : cnp.uint32_t[::1]
        The same graph in CSC format: the predecessors of each vertex.
    csc_data : cnp.float64_t[::1]
        Edge weights in CSC format, ignored (and possibly empty) if not
        weighted.
    weighted : bint
        Whether to use the edge weights, or 1 for all the edges.
    h0 : cnp.float64_t[::1]
        Starting hub vector.
    tol : double
        Tolerance on the L1 norm of the change of h.
    max_iter : int
        Maximum number of iterations.

    Returns
    -------
    tuple[cnp.ndarray, cnp.ndarray, int]
        The hub and authority vectors, each scaled so that its largest element
        is 1, and the iteration count, -1 if not converged.
    """
    cdef:
        Py_ssize_t vertex_count = csr_indptr.shape[0] - 1
        edsger_graph csr
        edsger_graph csc
        uint32_t iterations = 0
        int status
        cnp.float64_t[::1] h
        cnp.float64_t[::1] a

    # bounds checking is disabled in this module
    _check_compressed(csr_indptr, csr_indices, csr_data, weighted, vertex_count)
    _check_compressed(csc_indptr, csc_indices, csc_data, weighted, vertex_count)
    if csr_indices.shape[0] != csc_indices.shape[0]:
        raise ValueError("the CSR and CSC formats should have the same edge count")
    _check_vector(h0, "h0", vertex_count)
    _check_iteration_arguments(tol, max_iter)

    hubs = np.empty(vertex_count, dtype=np.float64)
    authorities = np.empty(vertex_count, dtype=np.float64)
    h = hubs
    a = authorities
    csr = _graph(csr_indptr, csr_indices, csr_data, weighted)
    csc = _graph(csc_indptr, csc_indices, csc_data, weighted)
    with nogil:
        status = edsger_hits(
            &csr, &csc, &h0[0], tol, <uint32_t>max_iter, NULL, NULL, &h[0],
            &a[0], &iterations)

    return hubs, authorities, _iteration_count(status, iterations)


cpdef tuple katz_csc(
        cnp.uint32_t[::1] csc_indptr,
        cnp.uint32_t[::1] csc_indices,
        cnp.float64_t[::1] csc_data,
        bint weighted,
        cnp.float64_t[::1] beta,
        double alpha,
        double tol,
        int max_iter):
    """
    Katz centrality by power iteration, pull-based on the CSC format, starting
    from 0:

        x[v] <- alpha * sum_{u -> v} x[u] w(u, v) + beta[v]

    The iterations stop when the L1 norm of the change of x is below tol. They
    converge if alpha is smaller than the inverse of the spectral radius of
    the adjacency matrix, and diverge otherwise.

    Parameters
    ----------
    csc_indptr, csc_indices : cnp.uint32_t[::1]
        Graph in CSC format: the predecessors of each vertex.
    csc_data : cnp.float64_t[::1]
        Edge weights in CSC format, ignored (and possibly empty) if not
        weighted.
    weighted : bint
        Whether to use the edge weights, or 1 for all the edges.
    beta : cnp.float64_t[::1]
        Constant term of each vertex.
    alpha : double
        Attenuation factor.
    tol : double
        Tolerance on the L1 norm of the change of x.
    max_iter : int
        Maximum number of iterations.

    Returns
    -------
    tuple[cnp.ndarray, int]
        The Katz centrality, not normalized, and the iteration count, -1 if not
        converged (or diverging).
    """
    cdef:
        Py_ssize_t vertex_count = csc_indptr.shape[0] - 1
        edsger_graph graph
        uint32_t iterations = 0
        int status
        cnp.float64_t[::1] x

    # bounds checking is disabled in this module
    _check_compressed(csc_indptr, csc_indices, csc_data, weighted, vertex_count)
    _check_vector(beta, "beta", vertex_count)
    _check_iteration_arguments(tol, max_iter)

    values = np.empty(vertex_count, dtype=np.float64)
    x = values
    graph = _graph(csc_indptr, csc_indices, csc_data, weighted)
    with nogil:
        status = edsger_katz(
            &graph, alpha, &beta[0], tol, <uint32_t>max_iter, NULL, NULL,
            &x[0], &iterations)

    return values, _iteration_count(status, iterations)


# author : Francois Pacull
# copyright : Architecture & Performance
# email: francois.pacull@architecture-performance.fr
# license : MIT
