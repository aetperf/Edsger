"""Tests of the Spiess and Florian kernel (spiess_florian.pyx), on small graphs.

They were compiled into the extension module before 0.4.
"""

import numpy as np

from edsger.commons import DTYPE_INF_PY, DTYPE_PY, INF_FREQ_PY, MIN_FREQ_PY
from edsger.spiess_florian import compute_SF_in


def test_compute_SF_in_01():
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


def test_compute_SF_in_02():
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

    assert v_a_vec[0] == 2.0 / 3.0
    assert v_a_vec[1] == 1.0 / 3.0
    assert v_a_vec.shape[0] == 2
