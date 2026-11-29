# cython: language_level=3
# cython: boundscheck=False
# cython: wraparound=False
# cython: embedsignature=False
# cython: cdivision=True
# cython: initializedcheck=False

"""
Forward and reverse star representations of networks.


cpdef functions:

- convert_graph_to_csr_uint32
    Convert an edge dataframe in COO format into CSR format, with uint32
    data.
- convert_graph_to_csc_uint32
    Convert an edge dataframe in COO format into CSC format, with uint32
    data.
- convert_graph_to_csr_float64
    Convert an edge dataframe in COO format into CSR format, with float64
    data.
- convert_graph_to_csc_float64
    Convert an edge dataframe in COO format into CSC format, with float64
    data.


cdef functions:

- _get_vertex_indices
    Check the vertex indices of the edges and return them as uint32 arrays.
- _convert
    Convert an edge dataframe into CSR or CSC format.
- _coo_to_compressed
    Kernel of the conversion, for uint32 or float64 edge data.
"""

import numpy as np
cimport numpy as cnp

UINT32_MAX = np.iinfo(np.uint32).max
# the graph algorithms take the vertex count as a C int, and compute
# vertex_count + 1
VERTEX_COUNT_MAX = np.iinfo(np.int32).max - 1

ctypedef fused data_t:
    cnp.uint32_t
    cnp.float64_t

cdef _get_vertex_indices(edges, tail, head, vertex_count):
    """
    Return the tail and head vertex indices of the edges as uint32 arrays,
    after checking that they are valid: they are used to index arrays of
    length vertex_count, here and in the graph algorithms, without bounds
    checking.

    Parameters
    ----------
    edges : pandas.core.frame.DataFrame
        The edges dataframe.
    tail : str
        The column name in the edges dataframe for the tail vertex index.
    head : str
        The column name in the edges dataframe for the head vertex index.
    vertex_count : int
        The vertex count in the given network edges.

    Returns
    -------
    tuple[numpy.ndarray, numpy.ndarray]
    """
    # the indices and the CSR/CSC pointers are uint32 arrays, and the vertex
    # count is a C int in the graph algorithms
    if vertex_count > VERTEX_COUNT_MAX:
        raise ValueError(
            f"the vertex count {vertex_count} is larger than {VERTEX_COUNT_MAX}"
        )
    if len(edges) > UINT32_MAX:
        raise ValueError(
            f"the edge count {len(edges)} is larger than {UINT32_MAX}"
        )

    tails = edges[tail].values
    heads = edges[head].values
    # checked before the conversion, which would wrap the invalid values
    if len(tails) > 0 and (
        min(tails.min(), heads.min()) < 0
        or max(tails.max(), heads.max()) >= vertex_count
    ):
        raise ValueError(
            "vertex indices should be non-negative and smaller than the vertex count"
        )
    # no copy when the indices are already contiguous uint32 arrays
    tail_indices = np.ascontiguousarray(tails, dtype=np.uint32)
    head_indices = np.ascontiguousarray(heads, dtype=np.uint32)

    return tail_indices, head_indices


cpdef convert_graph_to_csr_uint32(edges, tail, head, data, vertex_count):
    """
    Convert an edge dataframe in COO format into CSR format, with uint32
    data.

    Parameters
    ----------
    edges : pandas.core.frame.DataFrame
        The edges dataframe.
    tail : str
        The column name in the edges dataframe for the tail vertex index.
    head : str
        The column name in the edges dataframe for the head vertex index.
    data : str
        The column name in the edges dataframe for the edge attribute.
    vertex_count : int
        The vertex count in the given network edges.

    Returns
    -------
    tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray]
        The pointers (uint32), the indices (uint32) and the data.
    """
    return _convert(edges, tail, head, data, vertex_count, False, np.uint32)


cpdef convert_graph_to_csr_float64(edges, tail, head, data, vertex_count):
    """
    Convert an edge dataframe in COO format into CSR format, with float64
    data.

    Parameters
    ----------
    edges : pandas.core.frame.DataFrame
        The edges dataframe.
    tail : str
        The column name in the edges dataframe for the tail vertex index.
    head : str
        The column name in the edges dataframe for the head vertex index.
    data : str
        The column name in the edges dataframe for the edge attribute.
    vertex_count : int
        The vertex count in the given network edges.

    Returns
    -------
    tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray]
        The pointers (uint32), the indices (uint32) and the data.
    """
    return _convert(edges, tail, head, data, vertex_count, False, np.float64)


cpdef convert_graph_to_csc_uint32(edges, tail, head, data, vertex_count):
    """
    Convert an edge dataframe in COO format into CSC format, with uint32
    data.

    Parameters
    ----------
    edges : pandas.core.frame.DataFrame
        The edges dataframe.
    tail : str
        The column name in the edges dataframe for the tail vertex index.
    head : str
        The column name in the edges dataframe for the head vertex index.
    data : str
        The column name in the edges dataframe for the edge attribute.
    vertex_count : int
        The vertex count in the given network edges.

    Returns
    -------
    tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray]
        The pointers (uint32), the indices (uint32) and the data.
    """
    return _convert(edges, tail, head, data, vertex_count, True, np.uint32)


cpdef convert_graph_to_csc_float64(edges, tail, head, data, vertex_count):
    """
    Convert an edge dataframe in COO format into CSC format, with float64
    data.

    Parameters
    ----------
    edges : pandas.core.frame.DataFrame
        The edges dataframe.
    tail : str
        The column name in the edges dataframe for the tail vertex index.
    head : str
        The column name in the edges dataframe for the head vertex index.
    data : str
        The column name in the edges dataframe for the edge attribute.
    vertex_count : int
        The vertex count in the given network edges.

    Returns
    -------
    tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray]
        The pointers (uint32), the indices (uint32) and the data.
    """
    return _convert(edges, tail, head, data, vertex_count, True, np.float64)


cdef tuple _convert(edges, tail, head, data, vertex_count, bint csc, dtype):
    """Convert an edge dataframe in COO format into CSR format (csc=False) or
    CSC format (csc=True), with data of the given dtype (uint32 or
    float64)."""
    tail_indices, head_indices = _get_vertex_indices(
        edges, tail, head, vertex_count
    )
    edge_count = len(edges)
    # the pointers are counted in place: they must start from zero
    indptr = np.zeros(vertex_count + 1, dtype=np.uint32)
    indices = np.empty(edge_count, dtype=np.uint32)
    values = np.ascontiguousarray(edges[data].values, dtype=dtype)
    out_values = np.empty(edge_count, dtype=dtype)
    # CSR: the rows are the tails, CSC: the rows are the heads
    rows, cols = (head_indices, tail_indices) if csc else (tail_indices, head_indices)
    if dtype == np.uint32:
        _coo_to_compressed[cnp.uint32_t](
            rows, cols, values, indptr, indices, out_values)
    else:
        _coo_to_compressed[cnp.float64_t](
            rows, cols, values, indptr, indices, out_values)
    return indptr, indices, out_values


cdef void _coo_to_compressed(
        const cnp.uint32_t[::1] rows,
        const cnp.uint32_t[::1] cols,
        const data_t[::1] values,
        cnp.uint32_t[::1] indptr,
        cnp.uint32_t[::1] indices,
        data_t[::1] out_values) noexcept nogil:
    """
    Counting sort of the edges by row: the compressed format of the graph,
    whose pointers are indptr, the column of each edge being in indices and
    its data in out_values. The edges of a row keep their order.

    assumptions
    ===========
    * indptr is filled with zeros, and has one element more than the row count
    * the rows are smaller than the row count, the edge count fits in uint32
    """
    cdef:
        size_t i, row, dest
        size_t n_vert = <size_t>(indptr.shape[0] - 1)
        size_t n_edge = <size_t>indices.shape[0]
        cnp.uint32_t temp, cumsum, last

    # edge count of each row
    for i in range(n_edge):
        indptr[<size_t>rows[i]] += 1

    # start of each row
    cumsum = 0
    for i in range(n_vert):
        temp = indptr[i]
        indptr[i] = cumsum
        cumsum += temp
    indptr[n_vert] = <cnp.uint32_t>n_edge

    # each edge goes to the next free position of its row
    for i in range(n_edge):
        row = <size_t>rows[i]
        dest = <size_t>indptr[row]
        indices[dest] = cols[i]
        out_values[dest] = values[i]
        indptr[row] += 1

    # the pointers now hold the end of each row: shift them back
    last = 0
    for i in range(n_vert + 1):
        temp = indptr[i]
        indptr[i] = last
        last = temp


# author : Francois Pacull
# copyright : Architecture & Performance
# email: francois.pacull@architecture-performance.fr
# license : MIT
