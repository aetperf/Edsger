"""Common part of the graph classes: the graph built from a dataframe of edges,
the vertex labels, the output types, and the pickling."""

import numbers
import os
import sys
import warnings
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING, Any, Union

import numpy as np
import pandas as pd

from edsger._version import __version__
from edsger.commons import (
    DTYPE_PY,
)
from edsger.path_tracking import compute_path
from edsger.star import (
    convert_graph_to_csc_float64,
    convert_graph_to_csc_uint32,
    convert_graph_to_csr_float64,
    convert_graph_to_csr_uint32,
)

if TYPE_CHECKING:
    import polars


# Result of the methods returning one value per vertex
VertexResult = Union[np.ndarray, pd.Series, "polars.DataFrame"]


OUTPUT_TYPES = ("numpy", "pandas", "polars")


# Largest vertex index, edge count or vertex label of the uint32 arrays
_UINT32_MAX = int(np.iinfo(np.uint32).max)

# Largest vertex count: the Cython routines take it as a C int
_VERTEX_COUNT_MAX = int(np.iinfo(np.int32).max) - 1

# Pyodide: WebAssembly in a browser, without threads
_NO_THREADS = sys.platform == "emscripten"


def _resolve_output(output: str | None, return_series: bool | None) -> str:
    """Return the output type of a method, from its `output` and `return_series`
    arguments: `return_series=True` is the same as `output='pandas'`.

    To be called directly by the public method, for the deprecation warning of
    `return_series` to point at the code of the user."""
    if return_series is not None:
        warnings.warn(
            "argument 'return_series' is deprecated and will be removed in "
            "version 2.0, use output='pandas' instead of return_series=True",
            DeprecationWarning,
            stacklevel=3,
        )
    if output is None:
        return "pandas" if return_series else "numpy"
    if output not in OUTPUT_TYPES:
        raise ValueError(
            f"argument 'output' should be one of {OUTPUT_TYPES}, got {output!r}"
        )
    if return_series and output != "pandas":
        raise ValueError(
            f"return_series=True means output='pandas', it conflicts with "
            f"output={output!r}"
        )
    return output


def _import_polars():
    """Import Polars, which is an optional dependency."""
    try:
        import polars as pl
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError(
            "output='polars' requires Polars: pip install polars"
        ) from exc
    return pl


def _labelled_result(index, values: np.ndarray, name: str, output: str) -> Any:
    """Return values labelled by vertex: a pandas Series indexed by vertex, or a
    Polars DataFrame with a 'vertex_idx' column."""
    if output == "pandas":
        if not isinstance(index, pd.Index):
            index = pd.Index(index)
        index.name = "vertex_idx"
        return pd.Series(values, index=index, name=name)
    pl = _import_polars()
    return pl.DataFrame({"vertex_idx": np.asarray(index), name: values})


def _edges_as_pandas(edges, columns):
    """Return the edges as a pandas DataFrame, for the checks of the input data.

    A Polars DataFrame is converted, for the columns to check that it has.
    The other types are rejected.
    """
    if isinstance(edges, pd.DataFrame):
        return edges
    if type(edges).__module__.startswith("polars") and hasattr(edges, "to_pandas"):
        return edges.select(
            [col for col in columns if col in edges.columns]
        ).to_pandas()
    raise TypeError("edges should be a pandas DataFrame or a Polars DataFrame")


def _path_edge_result(
    tails: np.ndarray,
    heads: np.ndarray,
    weights: np.ndarray | None,
    tail_name: str,
    head_name: str,
    weight_name: str | None,
    output: str,
) -> Any:
    """Return the edges of a path in the output type of `get_path_edges`."""
    if output not in OUTPUT_TYPES:
        raise ValueError(
            f"argument 'output' should be one of {OUTPUT_TYPES}, got {output!r}"
        )
    if output == "numpy":
        if weights is None:
            weights = np.ones(len(tails), dtype=DTYPE_PY)
        return tails, heads, weights
    data = {tail_name: tails, head_name: heads}
    if weights is not None and weight_name is not None:
        data[weight_name] = weights
    if output == "pandas":
        return pd.DataFrame(data)
    return _import_polars().DataFrame(data)


def _is_sorted_unique(tails: np.ndarray, heads: np.ndarray) -> bool:
    """Whether the (tail, head) pairs are strictly increasing, in lexicographic
    order: sorted, with no parallel edge."""
    if len(tails) < 2:
        return True
    t0, t1 = tails[:-1], tails[1:]
    increasing = t1 > t0
    if not np.all(increasing | (t1 == t0)):
        return False
    return bool(np.all(increasing | (heads[1:] > heads[:-1])))


def _dedup_sorted_edges(edges: pd.DataFrame, tail, head, weight) -> pd.DataFrame:
    """The edges sorted by (tail, head), with one edge per pair of vertices: the
    one with the smallest weight, or the first one if `weight` is None. Same
    result as a pandas groupby on (tail, head), with min or first."""
    tails = edges[tail].to_numpy()
    heads = edges[head].to_numpy()
    n = len(tails)
    if _is_sorted_unique(tails, heads):
        if isinstance(edges.index, pd.RangeIndex) and edges.index.start == 0:
            return edges
        return edges.reset_index(drop=True)

    # sort by (tail, head): a single int64 key when it fits, faster than lexsort
    t_min, t_max = int(tails.min()), int(tails.max())
    h_min, h_max = int(heads.min()), int(heads.max())
    span = h_max - h_min + 1
    int64_max = np.iinfo(np.int64).max
    if max(t_max, h_max) <= int64_max and (t_max - t_min + 1) * span <= int64_max:
        key = tails.astype(np.int64) - t_min
        key *= span
        key += heads.astype(np.int64, copy=False)
        key -= h_min
        # stable for the unweighted graph, which keeps the first edge of a pair
        order = np.argsort(key, kind="stable" if weight is None else None)
        key = key[order]
        first = np.empty(n, dtype=bool)
        first[0] = True
        np.not_equal(key[1:], key[:-1], out=first[1:])
        del key
    else:
        order = np.lexsort((heads, tails))
        sorted_tails, sorted_heads = tails[order], heads[order]
        first = np.empty(n, dtype=bool)
        first[0] = True
        first[1:] = (sorted_tails[1:] != sorted_tails[:-1]) | (
            sorted_heads[1:] != sorted_heads[:-1]
        )
        del sorted_tails, sorted_heads

    if first.all():  # no parallel edge, only the order changes
        del first
        keep = order
        starts = None
    else:
        starts = np.flatnonzero(first)
        del first
        keep = order[starts]

    columns = {}
    for col in edges.columns:
        if col == weight and starts is not None:
            # smallest weight of each pair
            columns[col] = np.minimum.reduceat(edges[col].to_numpy()[order], starts)
        else:
            columns[col] = edges[col].to_numpy()[keep]
    return pd.DataFrame(columns)


class _Picklable:
    """Pickling with a check of the Edsger version.

    The internal attributes may change between versions: unpickling an instance
    saved by another version warns that it may not work, and that rebuilding it
    from the edges is safe.
    """

    # attributes that are not pickled; __setstate__ restores them
    _transient: tuple[str, ...] = ()

    def __getstate__(self) -> dict:
        state = {k: v for k, v in self.__dict__.items() if k not in self._transient}
        state["_edsger_version"] = __version__
        return state

    def __setstate__(self, state: dict) -> None:
        state = dict(state)
        version = state.pop("_edsger_version", None)
        if version != __version__:
            warnings.warn(
                f"this {type(self).__name__} instance was pickled with edsger "
                f"{version} and is loaded with edsger {__version__}: it may not "
                "work, rebuild it from the edges if needed",
                UserWarning,
                stacklevel=2,
            )
        self.__dict__.update(state)
        self._restore_transient()

    def _restore_transient(self) -> None:
        """Set the attributes that are not pickled."""


def _check_orientation(orientation):
    """Checks the orientation argument."""
    if orientation not in ["in", "out"]:
        raise ValueError("orientation should be either 'in' or 'out'")


class _Graph(_Picklable):
    """Common part of the classes working on a graph built from a dataframe of
    edges.

    It builds the graph in compressed format (CSR for the 'out' orientation, CSC
    for 'in'), renumbers the vertices if asked to, and translates the vertices
    and the results between the original labels and the internal indices.

    With `permute=True`, `_labels` is the sorted array of the original vertex
    labels: the internal index of a vertex is the position of its label in this
    array. Otherwise `_labels` is None and the internal indices are the labels.
    """

    _algorithm_name = "algorithm"

    # set by _build_graph
    _edge_frame: pd.DataFrame | None
    _tail_name: str
    _head_name: str
    _weight_name: str | None
    _n_edges: int
    _n_vertices: int
    _n_vertices_init: int
    _orientation: str
    _permute: bool
    _labels: np.ndarray | None
    _negative_labels: bool
    _indptr: np.ndarray
    _indices: np.ndarray
    _edge_weights: np.ndarray | None
    _path_links: np.ndarray | None
    _path_links_permuted: np.ndarray | None
    _verbose: bool

    # ------------------------------------------------------------ graph building

    def _build_graph(
        self,
        edges,
        tail: str,
        head: str,
        weight: str | None,
        orientation: str,
        permute: bool,
        verbose: bool,
        compressed: bool = True,
    ) -> None:
        """Build the graph from standardized edges (NumPy-backed pandas DataFrame).

        With `compressed=False`, the CSR/CSC arrays are not built (empty), for
        the algorithms which only use the edge list: the edges are then kept.
        Otherwise they are not: the CSR/CSC arrays hold the same information,
        and `_edge_arrays` rebuilds the edge list from them when needed.

        `weight` is None for an unweighted graph.
        """
        self._tail_name = tail
        self._head_name = head
        self._weight_name = weight
        self._verbose = verbose
        edges = self._remove_parallel_edges(edges, tail, head, weight)

        # reindex the vertices
        self._permute = permute
        self._labels = None
        # negative vertex labels are only possible with permute=True
        self._negative_labels = False
        if self._n_edges == 0:
            self._n_vertices = 0
            self._n_vertices_init = 0
        elif permute:
            edges = self._renumber_vertices(edges, tail, head, weight)
            assert self._labels is not None
            self._negative_labels = bool(self._labels[0] < 0)
            self._n_vertices = len(self._labels)
            self._n_vertices_init = int(self._labels[-1]) + 1
            if self._n_vertices > _VERTEX_COUNT_MAX:
                raise ValueError(
                    f"the graph has {self._n_vertices} vertices, more than "
                    f"{_VERTEX_COUNT_MAX}"
                )
        else:
            tails, heads = np.asarray(edges[tail]), np.asarray(edges[head])
            # checked here too for the graphs that are not compressed, whose
            # conversion to CSR/CSC would catch it
            if min(tails.min(), heads.min()) < 0:
                raise ValueError(
                    "vertex indices should be non-negative and smaller than the "
                    "vertex count: use permute=True for negative labels"
                )
            self._n_vertices = int(max(tails.max(), heads.max()) + 1)
            self._n_vertices_init = self._n_vertices
            if self._n_vertices > _VERTEX_COUNT_MAX:
                raise ValueError(
                    f"the graph has vertex labels larger than {_VERTEX_COUNT_MAX - 1}: "
                    "use permute=True"
                )

        # convert to CSR ('out') or CSC ('in')
        _check_orientation(orientation)
        self._orientation = orientation
        if not compressed:
            self._edge_frame = edges
            self._indptr = np.zeros(1, dtype=np.uint32)
            self._indices = np.empty(0, dtype=np.uint32)
            self._edge_weights = None
        else:
            self._edge_frame = None
            if weight is None:
                # the conversion needs a data column, unused for an unweighted
                # graph: the tail column, with the cheaper uint32 conversion,
                # rather than a copy of the edges with a new weight column
                convert = (
                    convert_graph_to_csr_uint32
                    if orientation == "out"
                    else convert_graph_to_csc_uint32
                )
                data_col = tail
            else:
                convert = (
                    convert_graph_to_csr_float64
                    if orientation == "out"
                    else convert_graph_to_csc_float64
                )
                data_col = weight
            indptr, indices, data = convert(
                edges, tail, head, data_col, self._n_vertices
            )
            self._indptr = indptr.astype(np.uint32, copy=False)
            self._indices = indices.astype(np.uint32, copy=False)
            self._edge_weights = (
                None if weight is None else data.astype(DTYPE_PY, copy=False)
            )

        self._path_links = None
        self._path_links_permuted = None

    def _remove_parallel_edges(self, edges, tail, head, weight) -> pd.DataFrame:
        """Keep one edge per pair of vertices: the one with the smallest weight, or
        the first one for an unweighted graph. The edges are sorted by (tail, head),
        with a new RangeIndex.

        Edges already sorted with no parallel edge, as often, are kept as they are:
        no copy. Otherwise the edges are sorted with NumPy, much faster and with a
        smaller peak memory than a pandas groupby.
        """
        original_count = len(edges)
        edges = _dedup_sorted_edges(edges, tail, head, weight)
        self._n_edges = len(edges)

        removed = original_count - self._n_edges
        if removed > 0 and self._verbose:
            kept = (
                "All the edges count for one."
                if weight is None
                else "For each pair of vertices, kept the edge with minimum weight."
            )
            print(f"Automatically removed {removed} parallel edge(s). {kept}")
        return edges

    def _renumber_vertices(self, edges, tail, head, weight) -> pd.DataFrame:
        """Renumber the vertices with contiguous indices starting from 0, in the
        order of their labels."""
        tails = np.asarray(edges[tail])
        heads = np.asarray(edges[head])
        # pd.factorize is a hash-based renumbering, several times faster than
        # np.unique(return_inverse=True), which sorts all the values
        inverse, labels = pd.factorize(np.concatenate((tails, heads)), sort=True)
        labels = np.asarray(labels)
        inverse = inverse.astype(np.uint32, copy=False)
        data = {tail: inverse[: len(tails)], head: inverse[len(tails) :]}
        if weight is not None:
            data[weight] = np.asarray(edges[weight])
        self._labels = labels
        return pd.DataFrame(data)

    def _edge_arrays(self) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        """The tails, heads and weights (None if unweighted) of the edges, sorted
        by (tail, head), with the internal vertex indices.

        Rebuilt from the CSR/CSC arrays, in linear time, unless the edges were
        kept. The arrays must not be modified: they may be internal arrays.
        """
        frame = self._edge_frame
        if frame is not None:
            weights = (
                None
                if self._weight_name is None
                else np.asarray(frame[self._weight_name])
            )
            return (
                np.asarray(frame[self._tail_name]),
                np.asarray(frame[self._head_name]),
                weights,
            )
        indptr, inner, weights = self._indptr, self._indices, self._edge_weights
        if self._orientation == "in":
            # CSC: sorted by (head, tail), back to CSR with a counting sort
            frame = pd.DataFrame({"t": inner, "h": self._csr_outer(indptr)})
            if weights is None:
                indptr, inner, _ = convert_graph_to_csr_uint32(
                    frame, "t", "h", "t", self._n_vertices
                )
            else:
                frame["w"] = weights
                indptr, inner, weights = convert_graph_to_csr_float64(
                    frame, "t", "h", "w", self._n_vertices
                )
        return self._csr_outer(indptr), inner, weights

    def _csr_outer(self, indptr: np.ndarray) -> np.ndarray:
        """The row of each entry of a CSR (or CSC) matrix."""
        # np.repeat takes intp counts: int32 on 32-bit platforms (WebAssembly)
        counts = np.diff(indptr.astype(np.int64, copy=False)).astype(np.intp)
        return np.repeat(np.arange(self._n_vertices, dtype=np.uint32), counts)

    def _restore_transient(self) -> None:
        # instances pickled before 0.3.2 keep their edges in `_edges`
        if "_edges" in self.__dict__:
            self._edge_frame = self.__dict__.pop("_edges")

    def _check_edges(self, edges, tail, head, weight=None, nonnegative=False):
        """Checks if the edges DataFrame is well-formed. If not, raises an
        appropriate error."""
        columns = [tail, head] + ([] if weight is None else [weight])
        edges = _edges_as_pandas(edges, columns)

        for role, col in (("tail", tail), ("head", head), ("weight", weight)):
            if col is not None and col not in edges:
                raise KeyError(
                    f"edge {role} column '{col}' not found in graph edges dataframe"
                )

        if edges[columns].isnull().to_numpy().any():
            raise ValueError(
                f"edges[[{', '.join(columns)}]] should not have any missing value"
            )

        for col in [tail, head]:
            if not pd.api.types.is_integer_dtype(edges[col].dtype):
                raise TypeError(f"edges['{col}'] should be of integer type")

        if weight is not None:
            if not pd.api.types.is_numeric_dtype(edges[weight].dtype):
                raise TypeError(f"edges['{weight}'] should be of numeric type")
            if nonnegative and edges[weight].min() < 0.0:
                raise ValueError(f"edges['{weight}'] should be nonnegative")
            if not np.isfinite(edges[weight]).all():
                raise ValueError(f"edges['{weight}'] should be finite")

    # ------------------------------------------------------------ representation

    def _repr_items(self) -> list[str]:
        """The `name=value` items of the representation of the instance."""
        return [
            f"n_vertices={self._n_vertices:_}",
            f"n_edges={self._n_edges:_}",
            f"permute={self._permute}",
        ]

    def __repr__(self) -> str:
        return f"{type(self).__name__}({', '.join(self._repr_items())})"

    # ------------------------------------------------------------ properties

    @property
    def edges(self) -> pd.DataFrame:
        """The edges of the graph, without the parallel edges, sorted by (tail,
        head), and with the internal vertex indices if `permute` is True.

        The edges are not stored: this is a new DataFrame, built from the
        compressed graph, with uint32 vertex indices and float64 weights.
        """
        tails, heads, weights = self._edge_arrays()
        data = {self._tail_name: tails, self._head_name: heads}
        if weights is not None:
            data[self._weight_name] = weights
        return pd.DataFrame(data, copy=True)

    @property
    def n_edges(self) -> int:
        """Number of edges of the graph, without the parallel edges."""
        return self._n_edges

    @property
    def n_vertices(self) -> int:
        """Number of vertices. This is the largest vertex identifier plus one, or
        the number of distinct vertices if `permute` is True.
        """
        return self._n_vertices

    @property
    def permute(self) -> bool:
        """Whether the vertices are renumbered internally."""
        return self._permute

    # ------------------------------------------------------------ vertex labels

    @property
    def _large_labels(self) -> bool:
        """Whether some vertex labels do not fit in uint32."""
        return self._labels is not None and bool(self._labels[-1] > _UINT32_MAX)

    @property
    def _label_dtype(self) -> type:
        """Dtype of the vertex labels in the results: uint32 when they all fit,
        int64 otherwise (negative or large labels)."""
        if self._labels is None:
            return np.uint32
        if self._negative_labels or self._large_labels:
            return self._labels.dtype.type
        return np.uint32

    def _check_output(self, output: str) -> None:
        """An array indexed by vertex cannot hold negative vertex labels, nor
        labels that do not fit in uint32 (it would have one element per integer
        up to the largest label)."""
        if output != "numpy":
            return
        if self._negative_labels:
            raise ValueError(
                "the graph has negative vertex labels: the result cannot be an "
                "array indexed by vertex, use output='pandas' "
                "or output='polars'"
            )
        if self._large_labels:
            raise ValueError(
                f"the graph has vertex labels larger than {_UINT32_MAX}: the "
                "result cannot be an array indexed by vertex, use "
                "output='pandas' or output='polars'"
            )

    def _internal_vertex(self, vertex_idx: int) -> int:
        """Return the internal index of a vertex given by its label."""
        _check_vertex_type(vertex_idx)
        if self._labels is not None:
            position = int(np.searchsorted(self._labels, vertex_idx))
            if position == len(self._labels) or self._labels[position] != vertex_idx:
                raise ValueError(f"vertex {vertex_idx} not found in graph")
            return position
        if vertex_idx < 0:
            raise ValueError(f"argument 'vertex_idx={vertex_idx}' must be non-negative")
        if vertex_idx >= self._n_vertices:
            raise ValueError(f"vertex {vertex_idx} not found in graph")
        return int(vertex_idx)

    def _internal_vertices(
        self, vertices: np.ndarray, what: str, what_plural: str
    ) -> np.ndarray:
        """Return the internal indices of an array of vertex labels, as uint32."""
        if self._labels is not None:
            positions = np.searchsorted(self._labels, vertices)
            found = positions < len(self._labels)
            found[found] = self._labels[positions[found]] == vertices[found]
            if not found.all():
                raise ValueError(f"{what} {vertices[~found][0]} not found in graph")
            return positions.astype(np.uint32)
        if np.any(vertices >= self._n_vertices) or np.any(vertices < 0):
            raise ValueError(f"{what_plural} contain invalid vertex indices")
        return vertices.astype(np.uint32)

    def _vertex_result(
        self, values: np.ndarray, name: str, fill, output: str
    ) -> VertexResult:
        """Return a result given for each internal vertex, in the output type.

        A NumPy result is indexed by vertex label, from 0 to the largest label:
        the integers that are not vertices get the `fill` value.
        """
        if output == "numpy":
            if self._labels is None:
                return values
            dense = np.full(self._n_vertices_init, fill, dtype=values.dtype)
            dense[self._labels] = values
            return dense
        if self._labels is None:
            index = pd.RangeIndex(self._n_vertices)
        else:
            index = self._labels
        return _labelled_result(index, values, name, output)

    def _labels_of(self, internal: np.ndarray) -> np.ndarray:
        """Return the labels of internal vertex indices."""
        if self._labels is None:
            return internal
        return self._labels[internal]

    def _path_labels(self, internal: np.ndarray) -> np.ndarray:
        """Return the labels of the vertices of a path: uint32 unless some labels
        are negative or do not fit in uint32."""
        labels = self._labels_of(internal)
        if self._labels is not None:
            labels = labels.astype(self._label_dtype, copy=False)
        return labels

    def _edge_positions(self, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
        """Positions in the compressed graph of the edges from the vertices `rows`
        to the vertices `cols` (internal indices; tails and heads with the CSR
        format, heads and tails with CSC). Each edge must exist."""
        rows = rows.astype(np.int64)
        starts = self._indptr[rows].astype(np.int64)
        counts = self._indptr[rows + 1].astype(np.int64) - starts
        # np.repeat takes intp counts: int32 on 32-bit platforms (WebAssembly)
        counts = counts.astype(np.intp)
        # all the edges leaving the given rows, and the pair each one belongs to
        first = np.repeat(np.cumsum(counts) - counts, counts)
        candidates = np.repeat(starts, counts) + (np.arange(counts.sum()) - first)
        owners = np.repeat(np.arange(len(rows)), counts)
        match = self._indices[candidates] == np.repeat(cols, counts)
        # one match per pair: the parallel edges have been removed
        positions = np.full(len(rows), -1, dtype=np.int64)
        positions[owners[match]] = candidates[match]
        if np.any(positions < 0):
            raise RuntimeError("a path goes through an edge that is not in the graph")
        return positions

    def _path_edges(self, path: np.ndarray, output: str) -> Any:
        """Return the edges along a path, given by its vertices (internal indices)
        in travel order."""
        tails, heads = path[:-1], path[1:]
        if self._orientation == "out":
            positions = self._edge_positions(tails, heads)
        else:
            positions = self._edge_positions(heads, tails)
        weights = None if self._edge_weights is None else self._edge_weights[positions]
        return _path_edge_result(
            self._path_labels(tails),
            self._path_labels(heads),
            weights,
            self._tail_name,
            self._head_name,
            self._weight_name,
            output,
        )

    # ------------------------------------------------------------ public methods

    def get_vertices(self) -> Any:
        """Return the vertices of the graph.

        Returns
        -------
        numpy.ndarray
            The sorted identifiers of the vertices that are the tail or the head of
            at least one edge.
        """
        if self._labels is not None:
            return self._labels.copy()
        tails, heads, _ = self._edge_arrays()
        return np.union1d(tails, heads)


class _VertexGraph(_Graph):
    """Common part of the algorithms run from or to one vertex, with an
    orientation and an optional path tree: `Dijkstra`, `BellmanFord`, `BFS`,
    `DFS`."""

    def _repr_items(self) -> list[str]:
        return super()._repr_items() + [f"orientation={self._orientation!r}"]

    @property
    def orientation(self) -> str:
        """Orientation of the algorithm, either 'out' or 'in'."""
        return self._orientation

    @property
    def path_links(self) -> np.ndarray | None:
        """Path tree of the last run, or None if the paths were not tracked. This
        is the predecessor ('out') or the successor ('in') of each vertex. The
        vertex given to `run` and the vertices that cannot be reached are linked
        to themselves.
        """
        return self._path_links

    # ------------------------------------------------------------ path tree

    def _set_path_links(self, path_links: np.ndarray | None, output: str) -> None:
        """Store the path tree computed on the internal indices."""
        if path_links is None:
            self._path_links = None
            return
        if self._labels is None:
            self._path_links = path_links
            return
        # kept for get_path, which follows the path on the internal indices
        self._path_links_permuted = path_links
        linked_labels = self._labels[path_links]
        if output == "numpy":
            # indexed by vertex label
            self._path_links = np.arange(self._n_vertices_init, dtype=np.uint32)
            self._path_links[self._labels] = linked_labels
        else:
            # in the order of the vertex labels, like the Series or DataFrame
            self._path_links = linked_labels.astype(self._label_dtype, copy=False)

    # ------------------------------------------------------------ public methods

    def get_path(self, vertex_idx: int) -> np.ndarray | None:
        """Return the shortest path between a vertex and the vertex of the last run.

        The last call to `run` must have been made with `path_tracking=True`.

        Parameters
        ----------
        vertex_idx : int
            The other end of the path: the target vertex if the orientation is
            'out', the source vertex if it is 'in'.

        Returns
        -------
        numpy.ndarray or None
            The vertices of the path, starting with `vertex_idx` and ending with the
            vertex given to `run`. With the 'out' orientation, this is the path in
            reverse order, from the target back to the source. With the 'in'
            orientation, it is the path in travel order. If there is no path, the
            array only contains `vertex_idx`. None is returned, with a warning, if
            no path was tracked.
        """
        path = self._internal_path(vertex_idx)
        if path is None:
            return None
        return self._path_labels(path)

    def _internal_path(self, vertex_idx: int) -> np.ndarray | None:
        """The path of `get_path`, with the internal indices, or None with a
        warning if no path was tracked."""
        if self._path_links is None:
            warnings.warn(
                f"Current {type(self).__name__} instance has no path attribute: "
                "make sure path_tracking is set to True, and run the "
                f"{self._algorithm_name}",
                UserWarning,
                stacklevel=3,
            )
            return None
        if self._labels is not None:
            assert self._path_links_permuted is not None
            position = self._internal_vertex(vertex_idx)
            return compute_path(self._path_links_permuted, position)
        _check_vertex_type(vertex_idx)
        return compute_path(self._path_links, vertex_idx)

    def get_path_edges(self, vertex_idx: int, output: str = "pandas") -> Any:
        """Return the edges of the path between a vertex and the vertex of the
        last run.

        The last call to `run` must have been made with `path_tracking=True`.
        This is the path of `get_path`, as a list of edges in travel order.

        Parameters
        ----------
        vertex_idx : int
            The other end of the path: the target vertex if the orientation is
            'out', the source vertex if it is 'in'.
        output : {'pandas', 'polars', 'numpy'}, optional (default='pandas')
            Type of the result.

        Returns
        -------
        pandas.DataFrame, polars.DataFrame, tuple of numpy.ndarray or None
            One row per edge, in travel order, with the tail, head and weight
            columns named as in the input (no weight column for an unweighted
            graph), or with output='numpy' the tuple of arrays
            (tails, heads, weights), the weights being 1 for an unweighted graph.
            When parallel edges were given, the weight is the smallest one, the
            weight of the edge kept in the graph. There is no row if `vertex_idx`
            is the vertex of the run or cannot be reached. None is returned, with
            a warning, if no path was tracked.

        Notes
        -----
        The rows can be joined with the input dataframe on the tail and head
        columns, e.g. to get other attributes of the edges.
        """
        path = self._internal_path(vertex_idx)
        if path is None:
            return None
        if self._orientation == "out":
            # from the vertex of the run to vertex_idx
            path = path[::-1]
        return self._path_edges(path, output)


def _check_n_jobs(n_jobs) -> int:
    """Check the number of threads, None meaning all the CPUs. In Pyodide
    (WebAssembly in a browser), threads cannot be started: always 1."""
    if n_jobs is None:
        return 1 if _NO_THREADS else (os.cpu_count() or 1)
    if isinstance(n_jobs, bool) or not isinstance(n_jobs, numbers.Integral):
        raise TypeError(f"argument 'n_jobs' must be an integer, got {n_jobs!r}")
    if n_jobs < 1:
        raise ValueError(f"argument 'n_jobs' must be positive, got {n_jobs}")
    return 1 if _NO_THREADS else int(n_jobs)


def _map_threads(function, count: int, n_jobs: int) -> None:
    """Call function(i) for i in range(count), over a pool of n_jobs threads."""
    n_jobs = min(n_jobs, count)
    if n_jobs <= 1:
        for i in range(count):
            function(i)
        return
    with ThreadPoolExecutor(max_workers=n_jobs) as executor:
        # list() re-raises the exceptions of the threads
        list(executor.map(function, range(count)))


def _check_vertex_type(vertex_idx) -> None:
    """A vertex is given by an integer label: a float such as 1.7 would be
    truncated silently."""
    if isinstance(vertex_idx, bool) or not isinstance(vertex_idx, numbers.Integral):
        raise TypeError(
            f"a vertex should be an integer, got {type(vertex_idx).__name__}"
        )


def _integer_array(values, name: str) -> np.ndarray:
    """An array-like of vertex labels as an int64 array: floats, booleans and
    non-numeric values are rejected rather than converted."""
    try:
        array = np.asarray(values)
    except (ValueError, TypeError) as exc:
        raise TypeError(f"argument '{name}' must be array-like of integers") from exc
    if array.size == 0:
        # np.asarray([]) is a float array
        return array.astype(np.int64)
    if array.dtype == np.bool_ or not np.issubdtype(array.dtype, np.integer):
        raise TypeError(f"argument '{name}' must be array-like of integers")
    if array.dtype == np.uint64 and array.max() > np.iinfo(np.int64).max:
        raise ValueError(f"argument '{name}' has values too large for int64")
    return array.astype(np.int64, copy=False)


def _as_list(value) -> list:
    """A scalar or a sequence (list, tuple, NumPy array, pandas Series) as a
    list, of Python scalars for an array."""
    if isinstance(value, (np.ndarray, pd.Series)):
        return np.asarray(value).reshape(-1).tolist()
    if isinstance(value, (list, tuple)):
        return list(value)
    return [value]
