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

from edsger.commons import DTYPE_PY, DTYPE_INF_PY
from edsger.commons cimport (
    DTYPE_INF, UNLABELED, SCANNED, DTYPE_t, ElementState)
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

    # bounds checking is disabled in this module
    if dest_vert_index < 0 or dest_vert_index >= vertex_count:
        raise IndexError(
            f"destination vertex index {dest_vert_index} is out of bounds for "
            f"{vertex_count} vertices"
        )
    if len(demand_indices) > 0 and np.max(demand_indices) >= vertex_count:
        raise IndexError(
            f"origin vertex index is out of bounds for {vertex_count} vertices"
        )
    if demand_values.shape[0] != demand_indices.shape[0]:
        raise ValueError("demand_indices and demand_values should have the same length")
    if csc_indptr.shape[0] != vertex_count + 1 or u_i_vec.shape[0] != vertex_count:
        raise ValueError(
            "csc_indptr should have vertex_count + 1 elements and u_i_vec "
            "vertex_count elements"
        )
    if (
        csc_edge_idx.shape[0] != edge_count
        or c_a_vec.shape[0] != edge_count
        or f_a_vec.shape[0] != edge_count
        or head_indices.shape[0] != edge_count
        or v_a_vec.shape[0] != edge_count
        or csc_indptr[vertex_count] > edge_count
    ):
        raise ValueError("the edge arrays should all have one element per edge")
    if edge_count > 0 and (
        np.max(csc_edge_idx) >= edge_count
        or np.max(tail_indices) >= vertex_count
        or np.max(head_indices) >= vertex_count
    ):
        raise IndexError("edge or vertex index out of bounds in the graph arrays")

    # initialization
    u_i_vec[<size_t>dest_vert_index] = 0.0

    cdef:
        int status
        DTYPE_t u_r
        size_t h_a_count
        cnp.uint32_t[::1] edge_indices_view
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
        edge_indices_view = hyperpath_indices[sorted_positions]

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


# ============================================================================ #
# tests                                                                        #
# ============================================================================ #


from edsger.commons import MIN_FREQ_PY, INF_FREQ_PY

cpdef compute_SF_in_01():
    """
    Single edge network.

    This network has 1 edge and 2 vertices.
    """

    volume = 1.0

    f_a = MIN_FREQ_PY

    csc_indptr = np.array([0, 0, 1], dtype=np.uint32)
    csc_edge_idx = np.array([0], dtype=np.uint32)
    c_a_vec = np.array([1.0], dtype=DTYPE_PY)
    f_a_vec = np.array([f_a], dtype=DTYPE_PY)
    v_a_vec = np.array([0.0], dtype=DTYPE_PY)
    tail_indices = np.array([0], dtype=np.uint32)
    head_indices = np.array([1], dtype=np.uint32)
    demand_indices = np.array([0], dtype=np.uint32)
    demand_values = np.array([volume], dtype=DTYPE_PY)
    vertex_count = 2
    u_i_vec = DTYPE_INF_PY * np.ones(vertex_count, dtype=DTYPE_PY)
    dest_vert_index = 1

    compute_SF_in(
        csc_indptr,
        csc_edge_idx,
        c_a_vec,
        f_a_vec,
        tail_indices,
        head_indices,
        demand_indices,
        demand_values,
        v_a_vec,
        u_i_vec,
        vertex_count,
        dest_vert_index,
    )

    assert v_a_vec[0] == volume
    assert v_a_vec.shape[0] == 1

    f_a = INF_FREQ_PY
    f_a_vec = np.array([f_a], dtype=DTYPE_PY)
    u_i_vec = DTYPE_INF_PY * np.ones(vertex_count, dtype=DTYPE_PY)

    compute_SF_in(
        csc_indptr,
        csc_edge_idx,
        c_a_vec,
        f_a_vec,
        tail_indices,
        head_indices,
        demand_indices,
        demand_values,
        v_a_vec,
        u_i_vec,
        vertex_count,
        dest_vert_index,
    )

    assert v_a_vec[0] == volume
    assert v_a_vec.shape[0] == 1


cpdef compute_SF_in_02():
    """
    Two edges network.

    This network has 2 edges and 2 vertices.
    """

    volume = 1.0

    csc_indptr = np.array([0, 0, 2], dtype=np.uint32)
    csc_edge_idx = np.array([0, 1], dtype=np.uint32)
    c_a_vec = np.array([1.0, 1.0], dtype=DTYPE_PY)
    f_a_vec = np.array([2.0, 1.0], dtype=DTYPE_PY)
    v_a_vec = np.array([0.0, 0.0], dtype=DTYPE_PY)
    tail_indices = np.array([0, 0], dtype=np.uint32)
    head_indices = np.array([1, 1], dtype=np.uint32)
    demand_indices = np.array([0], dtype=np.uint32)
    demand_values = np.array([volume], dtype=DTYPE_PY)
    vertex_count = 2
    u_i_vec = DTYPE_INF_PY * np.ones(vertex_count, dtype=DTYPE_PY)
    dest_vert_index = 1

    compute_SF_in(
        csc_indptr,
        csc_edge_idx,
        c_a_vec,
        f_a_vec,
        tail_indices,
        head_indices,
        demand_indices,
        demand_values,
        v_a_vec,
        u_i_vec,
        vertex_count,
        dest_vert_index,
    )

    assert v_a_vec[0] == 2. / 3.
    assert v_a_vec[1] == 1. / 3.
    assert v_a_vec.shape[0] == 2


# author : Francois Pacull
# copyright : Architecture & Performance
# email: francois.pacull@architecture-performance.fr
# license : MIT
