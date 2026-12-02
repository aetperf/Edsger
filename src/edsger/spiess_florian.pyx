# cython: language_level=3
# cython: boundscheck=False
# cython: wraparound=False
# cython: embedsignature=False
# cython: cdivision=True
# cython: initializedcheck=False

"""
An implementation of Spiess and Florian's hyperpath generating algorithm.

reference: Spiess, H. and Florian, M. (1989). Optimal strategies: A new
assignment model for transit networks. Transportation Research Part B 23(2),
83-102.

cpdef function:

- compute_SF_in
    Compute Spiess & Florian optimal strategy (all-to-one).

cdef functions:

- _SF_in_first_pass_full
- _SF_in_second_pass

"""

import numpy as np
cimport numpy as cnp

from edsger.commons import DTYPE_PY, DTYPE_INF_PY, MIN_FREQ_PY
from edsger.commons cimport (
    DTYPE_INF, UNLABELED, SCANNED, DTYPE_t, ElementState, check_indices,
    check_pointers)
cimport edsger.pq_4ary_dec_0b as pq  # priority queue


cpdef void compute_SF_in(
    cnp.uint32_t[::1] csc_indptr,
    cnp.uint32_t[::1] csc_edge_idx,
    DTYPE_t[::1] c_a_vec,
    DTYPE_t[::1] f_a_vec,
    cnp.uint32_t[::1] tail_indices,
    cnp.uint32_t[::1] head_indices,
    cnp.uint32_t[::1] demand_indices,
    DTYPE_t[::1] demand_values,
    DTYPE_t[::1] v_a_vec,
    DTYPE_t[::1] u_i_vec,
    int vertex_count,
    int dest_vert_index,
):
    """Compute Spiess & Florian optimal strategy (all-to-one).
    """

    cdef:
        int edge_count = tail_indices.shape[0]

    # bounds checking is disabled in this module: the shapes are checked
    # first, then the content of the index arrays, in linear time
    if vertex_count < 1 or csc_indptr.shape[0] != vertex_count + 1:
        raise ValueError(
            f"csc_indptr should have vertex_count + 1 = {vertex_count + 1} "
            f"elements, got {csc_indptr.shape[0]}"
        )
    if u_i_vec.shape[0] != vertex_count:
        raise ValueError("u_i_vec should have vertex_count elements")
    if (
        csc_edge_idx.shape[0] != edge_count
        or c_a_vec.shape[0] != edge_count
        or f_a_vec.shape[0] != edge_count
        or head_indices.shape[0] != edge_count
        or v_a_vec.shape[0] != edge_count
    ):
        raise ValueError("the edge arrays should all have one element per edge")
    if demand_values.shape[0] != demand_indices.shape[0]:
        raise ValueError("demand_indices and demand_values should have the same length")
    if dest_vert_index < 0 or dest_vert_index >= vertex_count:
        raise IndexError(
            f"destination vertex index {dest_vert_index} is out of bounds for "
            f"{vertex_count} vertices"
        )
    check_pointers(csc_indptr, edge_count)
    check_indices(csc_edge_idx, edge_count, "edge indices", "edge count")
    check_indices(tail_indices, vertex_count, "tail indices", "vertex count")
    check_indices(head_indices, vertex_count, "head indices", "vertex count")
    try:
        check_indices(demand_indices, vertex_count, "origins", "vertex count")
    except ValueError as exc:
        raise IndexError(
            f"origin vertex index is out of bounds for {vertex_count} vertices"
        ) from exc

    # initialization
    u_i_vec[<size_t>dest_vert_index] = 0.0

    cdef:
        int status
        DTYPE_t u_r
        size_t h_a_count
        cnp.uint32_t[::1] edge_indices_view
        # topological order of the hyperpath edges
        cnp.uint32_t[::1] sorted_edges, in_degree, out_ptr, out_edges, queue
        cnp.uint8_t[::1] done
        # vertex frequency (inverse of the maximum delay)
        DTYPE_t[::1] f_i_view
        DTYPE_t[::1] u_j_c_a_view
        DTYPE_t[::1] v_i_view
        # edge belonging to the hyperpath
        cnp.uint8_t[::1] h_a_view

    # vertex properties
    f_i_vec = np.zeros(vertex_count, dtype=DTYPE_PY)
    f_i_view = f_i_vec
    u_j_c_a_vec = np.full(edge_count, DTYPE_INF_PY, dtype=DTYPE_PY)
    u_j_c_a_view = u_j_c_a_vec

    # edge properties
    h_a_vec = np.zeros(edge_count, dtype=np.uint8)
    h_a_view = h_a_vec

    # first pass #
    # ---------- #

    with nogil:
        status = _SF_in_first_pass_full(
            csc_indptr,
            csc_edge_idx,
            c_a_vec,
            f_a_vec,
            tail_indices,
            u_i_vec,
            f_i_view,
            u_j_c_a_view,
            h_a_view,
            dest_vert_index
        )
    if status != 0:
        raise MemoryError("the priority queue could not be allocated")

    # second pass #
    # ----------- #

    # vertex volume (the last value of an origin given several times)
    v_i_vec = np.zeros(vertex_count, dtype=DTYPE_PY)
    demand_idx = np.asarray(demand_indices)
    v_i_vec[demand_idx] = np.asarray(demand_values)
    v_i_view = v_i_vec
    # smallest travel time from an origin
    u_r = DTYPE_INF_PY
    if len(demand_idx) > 0:
        u_r = np.min(np.asarray(u_i_vec)[demand_idx])

    # if the destination can be reached from any of the origins
    if u_r < DTYPE_INF_PY:

        # make sure f_i values are not zero
        np.maximum(f_i_vec, MIN_FREQ_PY, out=f_i_vec)

        # sort the links with descreasing order of u_j + c_a
        # Use direct indexing instead of masked arrays for deterministic behavior
        # across all NumPy versions and Python environments (including coverage mode)
        hyperpath_indices = np.where(h_a_vec)[0].astype(np.uint32)
        h_a_count = len(hyperpath_indices)
        values_to_sort = -u_j_c_a_vec[hyperpath_indices]
        sorted_positions = np.argsort(values_to_sort, kind='stable')
        sorted_edges = np.ascontiguousarray(hyperpath_indices[sorted_positions])

        # the volume of a vertex is complete only once all its incoming edges
        # are loaded: the edges are loaded in a topological order of the
        # hyperpath. The decreasing order of u_j + c_a is not enough when
        # edges with a zero travel time tie, e.g. an edge into a vertex and
        # an edge out of it with the same u_j + c_a.
        edge_indices_view = np.empty(h_a_count, dtype=np.uint32)
        in_degree = np.zeros(vertex_count, dtype=np.uint32)
        out_ptr = np.zeros(vertex_count + 1, dtype=np.uint32)
        out_edges = np.empty(h_a_count, dtype=np.uint32)
        queue = np.empty(vertex_count, dtype=np.uint32)
        done = np.zeros(h_a_count, dtype=np.uint8)
        with nogil:
            _topological_order(
                sorted_edges,
                tail_indices,
                head_indices,
                in_degree,
                out_ptr,
                out_edges,
                queue,
                done,
                edge_indices_view,
            )

        with nogil:
            _SF_in_second_pass(
                edge_indices_view,
                tail_indices,
                head_indices,
                v_i_view,
                v_a_vec,
                f_i_view,
                f_a_vec,
                h_a_count
            )


cdef int _SF_in_first_pass_full(
    cnp.uint32_t[::1] csc_indptr,
    cnp.uint32_t[::1] csc_edge_idx,
    DTYPE_t[::1] c_a_vec,
    DTYPE_t[::1] f_a_vec,
    cnp.uint32_t[::1] tail_indices,
    DTYPE_t[::1] u_i_vec,
    DTYPE_t[::1] f_i_vec,
    DTYPE_t[::1] u_j_c_a_vec,
    cnp.uint8_t[::1] h_a_vec,
    int dest_vert_index,
) noexcept nogil:
    """SF in first pass.

    Note : all vertices are visited.

    Returns 0 on success, -1 if the priority queue could not be allocated.
    """

    cdef:
        int edge_count = tail_indices.shape[0]
        pq.PriorityQueue pqueue
        ElementState edge_state
        size_t i, edge_idx, tail_vert_idx
        DTYPE_t u_j_c_a, u_i, f_i, beta, u_i_new, f_a
        DTYPE_t inf = DTYPE_INF

    # initialization of the heap elements
    # all nodes have INFINITY key and UNLABELED state
    if pq.init_pqueue(&pqueue, <size_t>edge_count, <size_t>edge_count) != 0:
        return -1

    # only the incoming edges of the target vertex are inserted into the
    # priority queue
    for i in range(<size_t>csc_indptr[<size_t>dest_vert_index],
                   <size_t>csc_indptr[<size_t>(dest_vert_index + 1)]):
        edge_idx = csc_edge_idx[i]
        pq.insert(&pqueue, edge_idx, c_a_vec[edge_idx])
        u_j_c_a_vec[edge_idx] = c_a_vec[edge_idx]

    # first pass
    while pqueue.size > 0:

        edge_idx = pq.extract_min(&pqueue)
        # Use stored u_j_c_a value instead of reading from heap after extraction
        # This avoids potential issues with CYTHON_TRACE affecting heap access
        u_j_c_a = u_j_c_a_vec[edge_idx]
        tail_vert_idx = <size_t>tail_indices[edge_idx]
        u_i = u_i_vec[tail_vert_idx]

        if u_i >= u_j_c_a:

            f_i = f_i_vec[tail_vert_idx]

            # compute the beta coefficient
            if (u_i < inf) | (f_i > 0.0):

                beta = f_i * u_i

            else:

                beta = 1.0

            # update u_i
            f_a = f_a_vec[edge_idx]
            u_i_new = (beta + f_a * u_j_c_a) / (f_i + f_a)
            u_i_vec[tail_vert_idx] = u_i_new

            # update f_i
            f_i_vec[tail_vert_idx] = f_i + f_a

            # add the edge to hyperpath
            h_a_vec[edge_idx] = 1

        else:

            u_i_new = u_i

        # loop on incoming edges
        for i in range(<size_t>csc_indptr[tail_vert_idx],
                       <size_t>csc_indptr[tail_vert_idx + 1]):

            edge_idx = csc_edge_idx[i]
            edge_state = pqueue.Elements[edge_idx].state

            if edge_state != SCANNED:

                # u_j of current edge = u_i of outgoing edge
                u_j_c_a = u_i_new + c_a_vec[edge_idx]

                if edge_state == UNLABELED:

                    pq.insert(&pqueue, edge_idx, u_j_c_a)
                    u_j_c_a_vec[edge_idx] = u_j_c_a

                # Use stored value for comparison to avoid CYTHON_TRACE issues
                elif (u_j_c_a_vec[edge_idx] > u_j_c_a):

                    pq.decrease_key(&pqueue, edge_idx, u_j_c_a)
                    u_j_c_a_vec[edge_idx] = u_j_c_a

    pq.free_pqueue(&pqueue)
    return 0


cdef void _topological_order(
    cnp.uint32_t[::1] sorted_edges,
    cnp.uint32_t[::1] tail_indices,
    cnp.uint32_t[::1] head_indices,
    cnp.uint32_t[::1] in_degree,
    cnp.uint32_t[::1] out_ptr,
    cnp.uint32_t[::1] out_edges,
    cnp.uint32_t[::1] queue,
    cnp.uint8_t[::1] done,
    cnp.uint32_t[::1] order,
) noexcept nogil:
    """Order the hyperpath edges so that every edge out of a vertex comes
    after all the edges into it (Kahn's algorithm on the vertices). The edges
    of a vertex keep the order of `sorted_edges`, and the vertices without
    incoming edges are taken in this order too. The edges on a cycle of the
    hyperpath, which only zero-cost cycles can create, are put last, in the
    order of `sorted_edges`.

    in_degree and out_ptr are zero-initialized arrays of vertex_count and
    vertex_count + 1 elements, done of len(sorted_edges) elements.
    """
    cdef:
        size_t count = sorted_edges.shape[0]
        size_t vertex_count = in_degree.shape[0]
        size_t i, k, edge_idx, pos, vert_idx, head_idx
        size_t q_head = 0, q_tail = 0, n_out = 0

    # in-degrees, and the out-edges of each vertex in the sorted order, as
    # positions in sorted_edges (CSR arrays out_ptr and out_edges)
    for i in range(count):
        edge_idx = <size_t>sorted_edges[i]
        in_degree[<size_t>head_indices[edge_idx]] += 1
        out_ptr[<size_t>tail_indices[edge_idx] + 1] += 1
    for vert_idx in range(vertex_count):
        out_ptr[vert_idx + 1] += out_ptr[vert_idx]
    for i in range(count):
        edge_idx = <size_t>sorted_edges[i]
        vert_idx = <size_t>tail_indices[edge_idx]
        # out_ptr[vert_idx] is used as the insertion cursor, restored below
        out_edges[<size_t>out_ptr[vert_idx]] = <cnp.uint32_t>i
        out_ptr[vert_idx] += 1
    for vert_idx in range(vertex_count, 0, -1):
        out_ptr[vert_idx] = out_ptr[vert_idx - 1]
    out_ptr[0] = 0

    # the sources: tails without incoming hyperpath edges, in sorted order
    for i in range(count):
        vert_idx = <size_t>tail_indices[<size_t>sorted_edges[i]]
        if in_degree[vert_idx] == 0:
            # mark the vertex as queued with the largest degree value
            in_degree[vert_idx] = 0xFFFFFFFF
            queue[q_tail] = <cnp.uint32_t>vert_idx
            q_tail += 1

    while q_head < q_tail:
        vert_idx = <size_t>queue[q_head]
        q_head += 1
        for k in range(<size_t>out_ptr[vert_idx], <size_t>out_ptr[vert_idx + 1]):
            pos = <size_t>out_edges[k]
            edge_idx = <size_t>sorted_edges[pos]
            order[n_out] = <cnp.uint32_t>edge_idx
            n_out += 1
            done[pos] = 1
            head_idx = <size_t>head_indices[edge_idx]
            in_degree[head_idx] -= 1
            if in_degree[head_idx] == 0:
                in_degree[head_idx] = 0xFFFFFFFF
                queue[q_tail] = <cnp.uint32_t>head_idx
                q_tail += 1

    # edges on cycles of the hyperpath
    for i in range(count):
        if not done[i]:
            order[n_out] = sorted_edges[i]
            n_out += 1


cdef void _SF_in_second_pass(
    cnp.uint32_t[::1] edge_indices,
    cnp.uint32_t[::1] tail_indices,
    cnp.uint32_t[::1] head_indices,
    DTYPE_t[::1] v_i_vec,
    DTYPE_t[::1] v_a_vec,
    DTYPE_t[::1] f_i_vec,
    DTYPE_t[::1] f_a_vec,
    size_t h_a_count
) noexcept nogil:
    """SF in second_pass.
    """

    cdef:
        size_t i, edge_idx, vert_idx
        DTYPE_t v_i, f_i, f_a, v_a_new

    for i in range(h_a_count):

        edge_idx = <size_t>edge_indices[i]
        vert_idx = <size_t>tail_indices[edge_idx]

        v_i = v_i_vec[vert_idx]
        f_i = f_i_vec[vert_idx]
        f_a = f_a_vec[edge_idx]

        # update v_a
        v_a_new = v_i * f_a / f_i
        v_a_vec[edge_idx] = v_a_new
        v_i_vec[<size_t>head_indices[edge_idx]] += v_a_new


# author : Francois Pacull
# copyright : Architecture & Performance
# email: francois.pacull@architecture-performance.fr
# license : MIT
