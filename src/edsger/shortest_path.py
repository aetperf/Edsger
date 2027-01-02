"""Single source (or single target) shortest paths: Dijkstra and Bellman-Ford."""

from typing import TYPE_CHECKING, Any, Union

import numpy as np
import pandas as pd

from edsger import dijkstra as dijkstra_dec
from edsger import dijkstra_nodec as dijkstra_lazy
from edsger.bellman_ford import (
    compute_bf_sssp,
    compute_bf_sssp_w_path,
    compute_bf_stsp,
    compute_bf_stsp_w_path,
    detect_negative_cycle,
    detect_negative_cycle_csc,
)
from edsger.commons import (
    DTYPE_INF_PY,
    DTYPE_PY,
)
from edsger.graph_importer import standardize_graph_dataframe

if TYPE_CHECKING:
    import polars
from edsger._graph import (
    VertexResult,
    _check_n_jobs,
    _import_polars,
    _integer_array,
    _labelled_result,
    _map_threads,
    _resolve_output,
    _VertexGraph,
)


class Dijkstra(_VertexGraph):
    """Dijkstra's algorithm, for the shortest paths in a directed graph with
    non-negative edge weights.

    The graph is built once from a dataframe of edges. The `run` method can then
    be called any number of times, from or to different vertices.

    Parameters
    ----------
    edges : pandas.DataFrame or polars.DataFrame
        The edges of the graph, one row per edge. pandas dataframes can use NumPy
        or Arrow data types.
    tail : str, optional (default='tail')
        Name of the column with the tail (start) vertex of each edge. The vertex
        identifiers are integers, non-negative unless `permute` is True.
    head : str, optional (default='head')
        Name of the column with the head (end) vertex of each edge.
    weight : str, optional (default='weight')
        Name of the column with the edge weights. Negative and NaN weights are
        rejected with a ValueError, whatever the value of `check_edges`.
    orientation : {'out', 'in'}, optional (default='out')
        'out' for the paths from one vertex to all the others (single source),
        'in' for the paths from all the vertices to one vertex (single target).
    check_edges : bool, optional (default=False)
        Whether to check the edges before building the graph: column names,
        data types, missing and non-finite values.
    permute : bool, optional (default=False)
        Whether to renumber the vertices internally, with contiguous indices
        starting from 0. Without it, the internal arrays have one element per
        integer between 0 and the largest vertex identifier. The arguments and
        the results of the methods use the original identifiers in both cases.
        Negative identifiers are only accepted with this option, and the results
        must then be labelled by vertex (`output='pandas'` or `'polars'`).
    verbose : bool, optional (default=False)
        Whether to print the number of parallel edges that were removed.
    lazy : bool, optional (default=False)
        Whether to use the variant of the algorithm without decrease-key
        operation, in which a vertex can be inserted several times in the
        priority queue. Both variants return the same path lengths, but may
        return different paths of the same length. `lazy=True` can be faster on
        graphs with 2 or 3 edges per vertex, such as road networks, or with
        nearly equal weights. It is slower, and uses more memory, on graphs with
        more edges per vertex and varied weights.

    Notes
    -----
    When several edges have the same tail and head vertices, only the one with
    the smallest weight is kept.

    Examples
    --------
    >>> import pandas as pd
    >>> from edsger.path import Dijkstra
    >>> edges = pd.DataFrame(
    ...     {"tail": [0, 0, 1], "head": [1, 2, 2], "weight": [1.0, 4.0, 2.0]}
    ... )
    >>> Dijkstra(edges).run(vertex_idx=0)
    array([0., 1., 3.])
    """

    _algorithm_name = "shortest path algorithm"

    def __init__(
        self,
        edges: pd.DataFrame,
        tail: str = "tail",
        head: str = "head",
        weight: str = "weight",
        orientation: str = "out",
        check_edges: bool = False,
        permute: bool = False,
        verbose: bool = False,
        lazy: bool = False,
    ) -> None:
        self._lazy = lazy

        if check_edges:
            self._check_edges(edges, tail, head, weight, nonnegative=True)
        # Convert to standardized NumPy-backed pandas DataFrame
        edges = standardize_graph_dataframe(edges, tail, head, weight)
        # Dijkstra's algorithm is not valid with negative weights: they are
        # rejected whatever the value of check_edges, and so are NaN weights
        # (the min is NaN if any weight is)
        if len(edges) > 0 and not np.asarray(edges[weight]).min() >= 0.0:
            raise ValueError(f"edges['{weight}'] should be nonnegative")

        self._build_graph(edges, tail, head, weight, orientation, permute, verbose)

    def _repr_items(self) -> list[str]:
        return super()._repr_items() + [f"lazy={self._lazy}"]

    @property
    def _dijkstra(self):
        """The Cython module of the Dijkstra variant."""
        return dijkstra_lazy if self._lazy else dijkstra_dec

    @property
    def lazy(self) -> bool:
        """Whether the variant without decrease-key operation is used."""
        return self._lazy

    def _heap_length(self, heap_length_ratio: float) -> int:
        """Initial capacity of the priority queue."""
        if not isinstance(heap_length_ratio, float):
            raise TypeError(
                f"argument 'heap_length_ratio={heap_length_ratio}' must be of float type"
            )
        heap_length_ratio = min(heap_length_ratio, 1.0)
        if heap_length_ratio <= 0.0:
            raise ValueError(
                f"argument 'heap_length_ratio={heap_length_ratio}' must be strictly "
                "positive"
            )
        return int(np.rint(heap_length_ratio * self._n_vertices))

    def _termination_nodes(self, termination_nodes) -> np.ndarray | None:
        """Check the termination nodes and return their internal indices."""
        if termination_nodes is None:
            return None
        nodes = _integer_array(termination_nodes, "termination_nodes")
        if nodes.ndim != 1:
            raise ValueError("argument 'termination_nodes' must be 1-dimensional")
        if len(nodes) == 0:
            raise ValueError("argument 'termination_nodes' must not be empty")
        return self._internal_vertices(nodes, "termination node", "termination nodes")

    def _compute(
        self,
        vertex: int,
        path_links: np.ndarray | None,
        termination: np.ndarray | None,
        heap_length: int,
    ) -> np.ndarray:
        """Run the Cython routine matching the orientation and the options."""
        name = "compute_" + ("sssp" if self._orientation == "out" else "stsp")
        args: list[Any] = [self._indptr, self._indices, self._edge_weights]
        if path_links is not None:
            name += "_w_path"
            args.append(path_links)
        if termination is not None:
            name += "_early_termination"
            args.append(termination)
        args += [vertex, self._n_vertices, heap_length]
        return getattr(self._dijkstra, name)(*args)

    def run(
        self,
        vertex_idx: int,
        path_tracking: bool = False,
        return_inf: bool = True,
        return_series: bool | None = None,
        heap_length_ratio: float = 1.0,
        termination_nodes: list[int] | None = None,
        output: str | None = None,
    ) -> VertexResult:
        """Compute the shortest path lengths from or to a given vertex.

        Parameters
        ----------
        vertex_idx : int
            The source vertex if the orientation is 'out', the target vertex if it
            is 'in'.
        path_tracking : bool, optional (default=False)
            Whether to store the shortest path tree, so that the paths can be
            retrieved with `get_path`.
        return_inf : bool, optional (default=True)
            Whether to return `numpy.inf` as the path length of the vertices that
            cannot be reached. If False, the largest float64 value is returned
            instead.
        return_series : bool, optional
            Deprecated since version 1.0, will be removed in version 2.0: use
            `output='pandas'` instead of `return_series=True`.
        heap_length_ratio : float, optional (default=1.0)
            Initial capacity of the priority queue, as a fraction of the number of
            vertices, in (0, 1]. The queue grows when it is full, so this only
            changes the size of the first memory allocation.
        termination_nodes : array-like of int, optional (default=None)
            Vertices at which to stop. The algorithm ends as soon as the path
            lengths of all these vertices are known, and only their path lengths
            are returned, in the given order.
        output : {'numpy', 'pandas', 'polars'}, optional (default='numpy')
            Type of the result. 'pandas' returns a Series named 'path_length'
            indexed by vertex ('vertex_idx'), 'polars' a DataFrame with the
            columns 'vertex_idx' and 'path_length'.

        Returns
        -------
        numpy.ndarray, pandas.Series or polars.DataFrame
            The path lengths, as float64. Without `termination_nodes`, the array
            has one element per integer between 0 and the largest vertex
            identifier: element i is the length of the shortest path from the
            source to vertex i ('out'), or from vertex i to the target ('in').
            The Series and the DataFrame have one row per vertex. With
            `termination_nodes`, there is one element per termination node.

        Raises
        ------
        ValueError
            If `vertex_idx` or a termination node is not a vertex of the graph, or
            if the graph has negative vertex identifiers and the output is
            'numpy'.
        """
        output = _resolve_output(output, return_series)
        self._check_output(output)
        vertex_new = self._internal_vertex(vertex_idx)
        heap_length = self._heap_length(heap_length_ratio)
        termination = self._termination_nodes(termination_nodes)

        path_links = (
            np.arange(self._n_vertices, dtype=np.uint32) if path_tracking else None
        )
        path_lengths = self._compute(vertex_new, path_links, termination, heap_length)
        self._set_path_links(path_links, output)

        # deal with infinity, in place: the array has just been allocated by the
        # Dijkstra routine, and a copy of it is costly on large graphs
        if return_inf:
            path_lengths[path_lengths == DTYPE_INF_PY] = np.inf

        if termination is not None:
            # one path length per termination node, in the given order
            if output == "numpy":
                return path_lengths
            return _labelled_result(
                np.asarray(termination_nodes), path_lengths, "path_length", output
            )

        fill = np.inf if return_inf else DTYPE_INF_PY
        return self._vertex_result(path_lengths, "path_length", fill, output)

    def run_many(
        self,
        vertices: list[int],
        termination_nodes: list[int] | None = None,
        return_inf: bool = True,
        output: str | None = None,
        n_jobs: int | None = None,
        heap_length_ratio: float = 1.0,
    ) -> Union[np.ndarray, pd.DataFrame, "polars.DataFrame"]:
        """Compute the shortest path lengths from or to several vertices, in parallel.

        Each vertex is a separate run of the algorithm. The runs are distributed
        over a pool of threads: the Cython routine does not hold the GIL.

        Parameters
        ----------
        vertices : array-like of int
            The source vertices if the orientation is 'out', the target vertices
            if it is 'in'.
        termination_nodes : array-like of int, optional (default=None)
            The other ends of the paths: if given, each run stops as soon as the
            path lengths of these vertices are known, and only these path lengths
            are returned. With the 'out' orientation, this gives an
            origin-destination matrix of the path lengths from `vertices` to
            `termination_nodes`.
        return_inf : bool, optional (default=True)
            Whether to return `numpy.inf` as the path length of the vertices that
            cannot be reached. If False, the largest float64 value is returned
            instead.
        output : {'numpy', 'pandas', 'polars'}, optional (default='numpy')
            Type of the result, see below.
        n_jobs : int, optional (default=None)
            Number of threads. None uses all the CPUs (`os.cpu_count()`).
            In Pyodide, which has no threads, the sources are processed one
            after the other.
        heap_length_ratio : float, optional (default=1.0)
            Initial capacity of the priority queue, as in `run`.

        Returns
        -------
        numpy.ndarray, pandas.DataFrame or polars.DataFrame
            The path lengths, as float64. The NumPy array has one row per vertex
            of `vertices`, and one column per integer between 0 and the largest
            vertex identifier, or one column per termination node. The pandas
            DataFrame has the same rows, labelled by `vertices`, and one column
            per vertex of the graph or per termination node. The Polars DataFrame
            has one row per pair of vertices, with the columns 'origin',
            'destination' and 'path_length'. The pandas index and columns are
            named 'origin' and 'destination' as well. With the 'in' orientation,
            `vertices` are the destinations.

        Raises
        ------
        ValueError
            If a vertex or a termination node is not a vertex of the graph, or if
            the graph has negative vertex identifiers and the output is 'numpy'.

        Notes
        -----
        Without termination nodes, the result holds one path length per pair of
        vertices: 8 bytes times the number of runs times the number of vertices.
        """
        output = _resolve_output(output, None)
        self._check_output(output)
        vertex_labels = _integer_array(vertices, "vertices")
        if vertex_labels.ndim != 1:
            raise ValueError("argument 'vertices' must be 1-dimensional")
        sources = self._internal_vertices(vertex_labels, "vertex", "vertices")
        heap_length = self._heap_length(heap_length_ratio)
        termination = self._termination_nodes(termination_nodes)
        n_jobs = _check_n_jobs(n_jobs)

        inf = np.inf if return_inf else DTYPE_INF_PY
        # with permute=True, the NumPy output has one column per integer between
        # 0 and the largest label: the rows are scattered to the label columns,
        # in the output array itself rather than in a copy
        dense = termination is None and self._labels is not None and output == "numpy"
        if dense:
            path_lengths = np.full((len(sources), self._n_vertices_init), inf)
            row_columns = self._labels
        else:
            n_columns = self._n_vertices if termination is None else len(termination)
            path_lengths = np.empty((len(sources), n_columns), dtype=DTYPE_PY)
            row_columns = slice(None)

        def compute_row(i):
            row = self._compute(int(sources[i]), None, termination, heap_length)
            if return_inf:
                row[row == DTYPE_INF_PY] = np.inf
            path_lengths[i, row_columns] = row

        _map_threads(compute_row, len(sources), n_jobs)
        if output == "numpy":
            return path_lengths
        # column labels
        if termination is not None:
            columns = np.asarray(termination_nodes)
        elif self._labels is not None:
            columns = self._labels
        else:
            columns = np.arange(self._n_vertices)
        return self._matrix_result(path_lengths, vertex_labels, columns, output)

    def _matrix_result(
        self,
        path_lengths: np.ndarray,
        vertex_labels: np.ndarray,
        columns: np.ndarray,
        output: str,
    ) -> Union[pd.DataFrame, "polars.DataFrame"]:
        """The path lengths of `run_many` as a pandas or a Polars DataFrame."""
        if self._orientation == "out":
            row_name, column_name = "origin", "destination"
        else:
            row_name, column_name = "destination", "origin"
        if output == "pandas":
            return pd.DataFrame(
                path_lengths,
                index=pd.Index(vertex_labels, name=row_name),
                columns=pd.Index(columns, name=column_name),
            )
        pl = _import_polars()
        long = pl.DataFrame(
            {
                row_name: np.repeat(vertex_labels, len(columns)),
                column_name: np.tile(columns, len(vertex_labels)),
                "path_length": path_lengths.reshape(-1),
            }
        )
        return long.select(["origin", "destination", "path_length"])


class BellmanFord(_VertexGraph):
    """Bellman-Ford algorithm, for the shortest paths in a directed graph whose
    edge weights can be negative.

    The graph is built once from a dataframe of edges. The `run` method can then
    be called any number of times, from or to different vertices. The shortest
    paths are not defined when the graph has a cycle of negative total weight:
    such a cycle is detected and reported.

    Parameters
    ----------
    edges : pandas.DataFrame or polars.DataFrame
        The edges of the graph, one row per edge. pandas dataframes can use NumPy
        or Arrow data types.
    tail : str, optional (default='tail')
        Name of the column with the tail (start) vertex of each edge. The vertex
        identifiers are integers, non-negative unless `permute` is True.
    head : str, optional (default='head')
        Name of the column with the head (end) vertex of each edge.
    weight : str, optional (default='weight')
        Name of the column with the edge weights, which can be negative.
    orientation : {'out', 'in'}, optional (default='out')
        'out' for the paths from one vertex to all the others (single source),
        'in' for the paths from all the vertices to one vertex (single target).
    check_edges : bool, optional (default=False)
        Whether to check the edges before building the graph: column names,
        data types, missing and non-finite values.
    permute : bool, optional (default=False)
        Whether to renumber the vertices internally, with contiguous indices
        starting from 0. Without it, the internal arrays have one element per
        integer between 0 and the largest vertex identifier. The arguments and
        the results of the methods use the original identifiers in both cases.
        Negative identifiers are only accepted with this option, and the results
        must then be labelled by vertex (`output='pandas'` or `'polars'`).
    verbose : bool, optional (default=False)
        Whether to print the number of parallel edges that were removed.

    Notes
    -----
    When several edges have the same tail and head vertices, only the one with
    the smallest weight is kept.

    Examples
    --------
    >>> import pandas as pd
    >>> from edsger.path import BellmanFord
    >>> edges = pd.DataFrame(
    ...     {"tail": [0, 0, 1], "head": [1, 2, 2], "weight": [1.0, 4.0, -2.0]}
    ... )
    >>> BellmanFord(edges).run(vertex_idx=0)
    array([ 0.,  1., -1.])
    """

    _algorithm_name = "shortest path algorithm"

    def __init__(
        self,
        edges: pd.DataFrame,
        tail: str = "tail",
        head: str = "head",
        weight: str = "weight",
        orientation: str = "out",
        check_edges: bool = False,
        permute: bool = False,
        verbose: bool = False,
    ) -> None:
        if check_edges:
            self._check_edges(edges, tail, head, weight)
        # Convert to standardized NumPy-backed pandas DataFrame
        edges = standardize_graph_dataframe(edges, tail, head, weight)
        self._build_graph(edges, tail, head, weight, orientation, permute, verbose)

        # the negative cycles are only searched for if there is a negative weight
        assert self._edge_weights is not None
        self._has_negative_weights = bool(np.any(self._edge_weights < 0))
        self._has_negative_cycle = False

    def run(
        self,
        vertex_idx: int,
        path_tracking: bool = False,
        return_inf: bool = True,
        return_series: bool | None = None,
        detect_negative_cycles: bool = True,
        output: str | None = None,
    ) -> VertexResult:
        """Compute the shortest path lengths from or to a given vertex.

        Parameters
        ----------
        vertex_idx : int
            The source vertex if the orientation is 'out', the target vertex if it
            is 'in'.
        path_tracking : bool, optional (default=False)
            Whether to store the shortest path tree, so that the paths can be
            retrieved with `get_path`.
        return_inf : bool, optional (default=True)
            Whether to return `numpy.inf` as the path length of the vertices that
            cannot be reached. If False, the largest float64 value is returned
            instead.
        return_series : bool, optional
            Deprecated since version 1.0, will be removed in version 2.0: use
            `output='pandas'` instead of `return_series=True`.
        detect_negative_cycles : bool, optional (default=True)
            Whether to look for a negative cycle once the path lengths are computed,
            and raise a ValueError if there is one. The graph is only searched if
            it has at least one negative weight.
        output : {'numpy', 'pandas', 'polars'}, optional (default='numpy')
            Type of the result. 'pandas' returns a Series named 'path_length'
            indexed by vertex ('vertex_idx'), 'polars' a DataFrame with the
            columns 'vertex_idx' and 'path_length'.

        Returns
        -------
        numpy.ndarray, pandas.Series or polars.DataFrame
            The path lengths, as float64. The array has one element per integer
            between 0 and the largest vertex identifier: element i is the length of
            the shortest path from the source to vertex i ('out'), or from vertex i
            to the target ('in'). The Series and the DataFrame have one row per
            vertex.

        Raises
        ------
        ValueError
            If `vertex_idx` is not a vertex of the graph, if a negative cycle is
            detected, or if the graph has negative vertex identifiers and the
            output is 'numpy'.
        """
        output = _resolve_output(output, return_series)
        self._check_output(output)
        vertex_new = self._internal_vertex(vertex_idx)

        out = self._orientation == "out"
        weights = self._edge_weights
        assert weights is not None
        if path_tracking:
            path_links = np.arange(self._n_vertices, dtype=np.uint32)
            compute = compute_bf_sssp_w_path if out else compute_bf_stsp_w_path
            path_lengths = compute(
                self._indptr,
                self._indices,
                weights,
                path_links,
                vertex_new,
                self._n_vertices,
            )
        else:
            path_links = None
            compute = compute_bf_sssp if out else compute_bf_stsp
            path_lengths = compute(
                self._indptr,
                self._indices,
                weights,
                vertex_new,
                self._n_vertices,
            )
        self._set_path_links(path_links, output)

        # detect negative cycles if requested (only if negative weights exist)
        if detect_negative_cycles and self._has_negative_weights:
            detect = detect_negative_cycle if out else detect_negative_cycle_csc
            self._has_negative_cycle = detect(
                self._indptr,
                self._indices,
                weights,
                path_lengths,
                self._n_vertices,
            )
            if self._has_negative_cycle:
                raise ValueError("Negative cycle detected in the graph")

        # deal with infinity, in place: the array has just been allocated
        if return_inf:
            path_lengths[path_lengths == DTYPE_INF_PY] = np.inf

        fill = np.inf if return_inf else DTYPE_INF_PY
        return self._vertex_result(path_lengths, "path_length", fill, output)

    def has_negative_cycle(self):
        """Tell whether a negative cycle was found.

        Returns
        -------
        bool
            The result of the last run made with `detect_negative_cycles=True`.
        """
        return self._has_negative_cycle
