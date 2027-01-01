"""Transit assignment: Spiess and Florian's hyperpaths (optimal strategies)."""

import numbers
import warnings
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from edsger.commons import (
    A_VERY_SMALL_TIME_INTERVAL_PY,
    DTYPE_INF_PY,
    DTYPE_PY,
    INF_FREQ_PY,
    MIN_FREQ_PY,
)
from edsger.graph_importer import standardize_graph_dataframe
from edsger.spiess_florian import compute_SF_in
from edsger.star import (
    convert_graph_to_csc_uint32,
    convert_graph_to_csr_uint32,
)

if TYPE_CHECKING:
    pass
from edsger._graph import (
    _as_list,
    _check_orientation,
    _edges_as_pandas,
    _Picklable,
)


class HyperpathGenerating(_Picklable):
    """Spiess and Florian's algorithm, for the optimal strategies (hyperpaths)
    in a frequency-based transit network.

    Each edge has a travel time and a frequency. At a vertex, a traveller
    boards the first vehicle to come among a set of attractive edges, so the
    demand is split between these edges in proportion to their frequencies, and
    the travel time includes an expected waiting time. The algorithm computes
    the strategy with the smallest expected travel time to a destination, and
    the resulting volume on each edge.

    Parameters
    ----------
    edges : pandas.DataFrame or polars.DataFrame
        The edges of the graph, one row per edge, without missing values.
    tail : str, optional (default='tail')
        Name of the column with the tail (start) vertex of each edge. The vertex
        identifiers are non-negative integers.
    head : str, optional (default='head')
        Name of the column with the head (end) vertex of each edge.
    trav_time : str, optional (default='trav_time')
        Name of the column with the travel time of each edge.
    freq : str, optional (default='freq')
        Name of the column with the frequency of each edge, in vehicles per
        unit of travel time. An infinite frequency means that there is no
        waiting time on the edge.
    check_edges : bool, optional (default=False)
        Whether to check the edges before building the graph: column names,
        data types, missing and negative values.
    orientation : {'in', 'out'}, optional (default='in')
        Only 'in' (many origins to one destination) is implemented.

    Attributes
    ----------
    edge_count : int
        Number of edges, same as `n_edges`.
    vertex_count : int
        Number of vertices, same as `n_vertices`.
    u_i_vec : numpy.ndarray or None
        After a run, the expected travel time from each vertex to the
        destination.

    Notes
    -----
    The travel times are bounded below by 1e-12 and the frequencies are kept
    in the range [1e-20, 1e20].

    References
    ----------
    Spiess, H. and Florian, M. (1989). Optimal strategies: a new assignment
    model for transit networks. Transportation Research Part B 23(2), 83-102.

    Examples
    --------
    >>> import pandas as pd
    >>> from edsger.path import HyperpathGenerating
    >>> edges = pd.DataFrame(
    ...     {
    ...         "tail": [0, 0, 1],
    ...         "head": [2, 1, 2],
    ...         "trav_time": [25.0, 7.0, 10.0],
    ...         "freq": [1 / 12, 1 / 12, 1 / 6],
    ...     }
    ... )
    >>> hp = HyperpathGenerating(edges)
    >>> hp.run(origin=0, destination=2, volume=100.0)
    >>> hp.u_i_vec
    array([30., 16.,  0.])
    """

    def __init__(
        self,
        edges: pd.DataFrame,
        tail: str = "tail",
        head: str = "head",
        trav_time: str = "trav_time",
        freq: str = "freq",
        check_edges: bool = False,
        orientation: str = "in",
    ) -> None:
        # the arguments are checked before any work on the edges
        _check_orientation(orientation)
        # load the edges
        if check_edges:
            self._check_edges(edges, tail, head, trav_time, freq)
        # Convert to standardized NumPy-backed pandas DataFrame
        self._edges = standardize_graph_dataframe(
            edges, tail, head, trav_time=trav_time, freq=freq
        )
        self.edge_count = len(self._edges)
        if self.edge_count == 0:
            raise ValueError("the graph has no edge")

        # NaN values would be kept by the clipping below, and silently give
        # wrong results: checked even without check_edges, in linear time
        for col in (trav_time, freq):
            if np.isnan(np.asarray(self._edges[col], dtype=np.float64)).any():
                raise ValueError(f"edges['{col}'] should not have any NaN value")

        # remove inf values if any, and values close to zero
        self._edges[trav_time] = np.clip(
            np.asarray(self._edges[trav_time], dtype=DTYPE_PY),
            A_VERY_SMALL_TIME_INTERVAL_PY,
            DTYPE_INF_PY,
        )
        self._edges[freq] = np.clip(
            np.asarray(self._edges[freq], dtype=DTYPE_PY), MIN_FREQ_PY, INF_FREQ_PY
        )

        # create an edge index column
        self._edges = self._edges.reset_index(drop=True)
        data_col = "edge_idx"
        self._edges[data_col] = self._edges.index

        # convert to CSR/CSC format
        self.vertex_count = int(self._edges[[tail, head]].max().max()) + 1
        self._orientation = orientation
        if self._orientation == "out":
            fs_indptr, _, fs_data = convert_graph_to_csr_uint32(
                self._edges, tail, head, data_col, self.vertex_count
            )
            self.__indptr = fs_indptr.astype(np.uint32)
            self._edge_idx = fs_data.astype(np.uint32)
        else:
            rs_indptr, _, rs_data = convert_graph_to_csc_uint32(
                self._edges, tail, head, data_col, self.vertex_count
            )
            self.__indptr = rs_indptr.astype(np.uint32)
            self._edge_idx = rs_data.astype(np.uint32)

        # edge attributes (copies: the columns may be read-only, and are not
        # those of the edges dataframe the user may modify)
        self._trav_time = np.array(self._edges[trav_time], dtype=DTYPE_PY)
        self._freq = np.array(self._edges[freq], dtype=DTYPE_PY)
        self._tail = np.array(self._edges[tail], dtype=np.uint32)
        self._head = np.array(self._edges[head], dtype=np.uint32)

        # node attribute
        self.u_i_vec = None

    @property
    def n_vertices(self) -> int:
        """Number of vertices: the largest vertex identifier plus one."""
        return self.vertex_count

    @property
    def n_edges(self) -> int:
        """Number of edges."""
        return self.edge_count

    @property
    def edges(self) -> pd.DataFrame:
        """The edges of the graph, with an 'edge_idx' column and, after a run,
        the resulting 'volume' of each edge."""
        return self._edges

    def __repr__(self) -> str:
        return (
            f"HyperpathGenerating(vertex_count={int(self.vertex_count):_}, "
            f"edge_count={self.edge_count:_}, orientation={self._orientation!r})"
        )

    def run(
        self,
        origin: int | list[int],
        destination: int,
        volume: float | list[float],
        return_inf: bool | None = None,
    ) -> None:
        """Compute the optimal strategy to a destination and assign the demand.

        The results are stored in the object: the expected travel times in
        `u_i_vec`, and the edge volumes in the 'volume' column of `edges`.

        Parameters
        ----------
        origin : int, or list, tuple or array of int
            The origin vertex, or the origin vertices, of the demand.
        destination : int
            The destination vertex.
        volume : float, or list, tuple or array of float
            The demand from each origin to the destination: non-negative numbers,
            as many as origins.
        return_inf : bool, optional
            Not used. Deprecated since version 1.0, will be removed in version
            2.0.

        Raises
        ------
        NotImplementedError
            If the orientation is 'out'.
        TypeError
            If a vertex is not an integer or a volume is not a number.
        ValueError
            If a vertex is not in the graph, if a volume is negative or NaN, or if
            the origins and the volumes do not have the same length.
        """
        if self._orientation == "out":
            raise NotImplementedError(
                "one-to-many Spiess & Florian's algorithm not implemented yet"
            )

        # input check, before the results of the previous run are cleared
        origin = _as_list(origin)
        volume = _as_list(volume)
        if len(origin) != len(volume):
            raise ValueError(
                f"origin and volume should have the same length, "
                f"got {len(origin)} and {len(volume)}"
            )
        for i, item in enumerate(origin):
            self._check_vertex_idx(item)
            self._check_volume(volume[i])
        self._check_vertex_idx(destination)
        demand_indices = np.array(origin, dtype=np.uint32)

        if return_inf is not None:
            if not isinstance(return_inf, bool):
                raise TypeError("argument 'return_inf' should be a bool")
            warnings.warn(
                "argument 'return_inf' is deprecated and will be removed in "
                "version 2.0: it has no effect",
                DeprecationWarning,
                stacklevel=2,
            )

        demand_values = np.array(volume, dtype=DTYPE_PY)

        # column storing the resulting edge volumes
        self._edges["volume"] = 0.0
        self.u_i_vec = None

        # vertex least travel time
        u_i_vec = np.full(self.vertex_count, DTYPE_INF_PY, dtype=DTYPE_PY)

        # The edge volumes are computed in their own array and then stored in the
        # edges dataframe: with the copy-on-write of pandas 3, the values of a column
        # are read-only and cannot be filled in place.
        edge_volumes = np.zeros(len(self._edges), dtype=DTYPE_PY)

        compute_SF_in(
            self.__indptr,
            self._edge_idx,
            self._trav_time,
            self._freq,
            self._tail,
            self._head,
            demand_indices,  # source vertex indices
            demand_values,
            edge_volumes,
            u_i_vec,
            self.vertex_count,
            destination,
        )
        self._edges["volume"] = edge_volumes
        self.u_i_vec = u_i_vec

    def _check_vertex_idx(self, idx):
        if isinstance(idx, bool) or not isinstance(idx, numbers.Integral):
            raise TypeError(
                f"vertex index should be an integer, got {type(idx).__name__}"
            )
        if idx < 0 or idx >= self.vertex_count:
            raise ValueError(f"vertex {idx} not found in graph")

    def _check_volume(self, v):
        if isinstance(v, bool) or not isinstance(v, numbers.Real):
            raise TypeError(f"volume should be a number, got {type(v).__name__}")
        if not float(v) >= 0.0:
            raise ValueError(f"volume should be non-negative, got {v}")

    def _check_edges(self, edges, tail, head, trav_time, freq):
        edges = _edges_as_pandas(edges, [tail, head, trav_time, freq])

        for col in [tail, head, trav_time, freq]:
            if col not in edges:
                raise KeyError(
                    f"edge column '{col}' not found in graph edges dataframe"
                )

        if edges[[tail, head, trav_time, freq]].isnull().to_numpy().any():
            raise ValueError(
                " ".join(
                    [
                        f"edges[[{tail}, {head}, {trav_time}, {freq}]] ",
                        "should not have any missing value",
                    ]
                )
            )

        for col in [tail, head]:
            if not pd.api.types.is_integer_dtype(edges[col].dtype):
                raise TypeError(f"column '{col}' should be of integer type")

        for col in [trav_time, freq]:
            if not pd.api.types.is_numeric_dtype(edges[col].dtype):
                raise TypeError(f"column '{col}' should be of numeric type")

            if edges[col].min() < 0.0:
                raise ValueError(f"column '{col}' should be nonnegative")
