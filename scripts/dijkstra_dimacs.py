"""
Run Dijkstra's algorithm (SSSP) on DIMACS networks.

Example :
> python dijkstra_dimacs.py -n USA -r 4 -c True
"""

import os
import platform
import sys
from argparse import ArgumentParser
from time import perf_counter

import numpy as np
import pandas as pd
from loguru import logger
from memory_usage import MB, measure, nbytes
from memory_usage import METHOD as MEMORY_METHOD
from scipy.sparse import coo_array
from scipy.sparse.csgraph import dijkstra

from edsger.path import Dijkstra

logger.remove()
fmt = (
    "<green>{time:YYYY-MM-DD HH:mm:ss.SSS}</green> | <level>{level: <8}</level> |"
    + " <level>{message}</level>"
)
logger.add(sys.stderr, format=fmt)

# Determine default data directory based on OS
if platform.system() == "Windows":
    # Check common Windows paths
    if os.path.exists(
        r"C:\Users\fpacu\Documents\Workspace\Edsger\data\DIMACS_road_networks"
    ):
        default_data_dir = (
            r"C:\Users\fpacu\Documents\Workspace\Edsger\data\DIMACS_road_networks"
        )
    else:
        default_data_dir = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "data",
            "DIMACS_road_networks",
        )
else:
    default_data_dir = "/home/francois/Data/DIMACS_road_networks/"

# Use environment variable if set, otherwise use OS-specific default
default_data_dir = os.getenv("DIMACS_DATA_DIR", default_data_dir)

parser = ArgumentParser(description="Command line interface to dijkstra_dimacs.py")
parser.add_argument(
    "-d",
    "--dir",
    dest="data_dir",
    help="Data folder with network sub-folders",
    metavar="TXT",
    type=str,
    required=False,
    default=default_data_dir,
)
parser.add_argument(
    "-n",
    "--network",
    dest="network_name",
    help="network name, must be 'NY', 'BAY', 'COL', 'FLA', 'NW', "
    + "'NE', 'CAL', 'LKS', 'E', 'W', 'CTR', 'USA'",
    metavar="TXT",
    type=str,
    required=True,
)
parser.add_argument(
    "-l",
    "--library",
    dest="library_name",
    help='library name, must be "E" (Edsger), "GT" (graph-tool), "NK" (NetworKit), '
    '"S" (SciPy), "IG" (igraph), "RX" (rustworkx)',
    metavar="TXT",
    type=str,
    required=False,
    default="E",
)
parser.add_argument(
    "-f",
    "--from",
    dest="idx_from",
    help="source vertex index",
    metavar="INT",
    type=int,
    required=False,
    default=1000,
)
parser.add_argument(
    "-r",
    "--repeat",
    dest="repeat",
    help="repeat",
    metavar="INT",
    type=int,
    required=False,
    default=1,
)
parser.add_argument(
    "-c",
    "--check_result",
    dest="check_result",
    help="check the resulting path lengths against SciPy",
    action="store_true",
)
parser.add_argument(
    "-q",
    "--heap_length_ratio",
    dest="heap_length_ratio",
    help="heap length ratio (0, 1]",
    metavar="FLOAT",
    type=float,
    required=False,
    default=1.0,
)
args = parser.parse_args()


def log_memory(name, phase, memories):
    """Log the memory of a phase: the memory retained by the first one (e.g. the
    result of the first run), and the largest peak."""
    retained = memories[0].retained_mb
    peak = max(m.peak_mb for m in memories)
    logger.info(
        f"{name} memory - {phase}: retained {retained:9.1f} MB, peak {peak:9.1f} MB"
    )


def build_scipy_graph(edges, vertex_count):
    """SciPy CSR graph; the temporary COO graph is not kept."""
    data = edges["weight"].values
    row = edges["tail"].values.astype(np.int32)
    col = edges["head"].values.astype(np.int32)
    graph_coo = coo_array((data, (row, col)), shape=(vertex_count, vertex_count))
    return graph_coo.tocsr()


data_dir = args.data_dir
data_dir = os.path.abspath(data_dir)
reg = args.network_name
reg = reg.upper()
idx_from = args.idx_from
repeat = args.repeat
check_result = args.check_result
lib = args.library_name.upper()
heap_length_ratio = args.heap_length_ratio

# lib name check
assert lib in ["E", "GT", "NK", "S", "IG", "RX"]

data_dir_found = os.path.exists(data_dir)
if data_dir_found:
    logger.info(f"data dir : {data_dir}")
else:
    logger.critical(f"data dir '{data_dir}' not found")
    sys.exit()

# network name check
regions_usa = [
    "NY",
    "BAY",
    "COL",
    "FLA",
    "NW",
    "NE",
    "CAL",
    "LKS",
    "E",
    "W",
    "CTR",
    "USA",
]
if reg in regions_usa:
    logger.info(f"region : {reg}")
else:
    logger.critical(f"region '{reg}' invalid")
    sys.exit()

if isinstance(idx_from, int) and (idx_from >= 0):
    logger.info(f"idx_from : {idx_from}")
else:
    logger.critical(f"invalid value '{idx_from}' for idx_from")
    sys.exit()

if isinstance(repeat, int) and (repeat > 0):
    logger.info(f"repeat : {repeat}")
else:
    logger.critical(f"invalid value '{repeat}' for repeat")
    sys.exit()

if isinstance(check_result, bool):
    logger.info(f"check result : {check_result}")
else:
    logger.critical(f"invalid value '{check_result}' for check_result")
    sys.exit()

# locate the parquet file
network_file_path = os.path.join(
    data_dir, os.path.join(reg, f"USA-road-t.{reg}.gr.parquet")
)
network_file_found = os.path.exists(network_file_path)
if network_file_found:
    logger.info(f"network file path : {network_file_path}")
else:
    logger.critical(f"network file path '{network_file_path}' not found")
    sys.exit()

# load the network into a Pandas dataframe
edges = pd.read_parquet(network_file_path)
edges = edges.rename(columns={"source": "tail", "target": "head", "tt": "weight"})
edge_count = len(edges)
vertex_count = edges[["tail", "head"]].max().max() + 1
logger.info(f"{edge_count} edges and {vertex_count} vertices")
logger.info(f"memory measurement : {MEMORY_METHOD}")

if lib == "E":
    # Edsger
    # ------

    import edsger

    logger.info(f"Edsger version : {edsger.__version__}")
    logger.info(f"Edsger location : {os.path.dirname(edsger.__file__)}")
    logger.info("Edsger init")
    edges[["tail", "head"]] = edges[["tail", "head"]].astype(np.uint32)
    with measure() as graph_memory:
        sp = Dijkstra(edges, orientation="out", check_edges=False)
    log_memory("Edsger", "graph", [graph_memory])
    logger.info(
        "Edsger graph data - "
        f"indptr: {nbytes(sp._indptr) / MB:.1f} MB, "
        f"indices: {nbytes(sp._indices) / MB:.1f} MB, "
        f"weights: {nbytes(sp._edge_weights) / MB:.1f} MB"
    )

    # SSSP

    results = []
    run_memories = []
    logger.info("Edsger run")
    for i in range(repeat):
        d = {}

        with measure() as run_memory:
            start = perf_counter()

            dist_matrix = sp.run(
                vertex_idx=idx_from,
                return_inf=True,
                heap_length_ratio=heap_length_ratio,
            )

            end = perf_counter()
        run_memories.append(run_memory)
        elapsed_time = end - start
        logger.info(
            f"Edsger Dijkstra {i + 1}/{repeat} - Elapsed time: {elapsed_time:8.4f} s"
        )

        d = {
            "library": "edsger",
            "network": reg,
            "trial": i,
            "elapsed_time": elapsed_time,
        }
        results.append(d)

    df = pd.DataFrame.from_records(results)
    logger.info(f"Edsger min elapsed time : {df.elapsed_time.min():8.4f} s")
    log_memory("Edsger", "run", run_memories)

elif lib == "GT":
    # graph-tool
    # ----------

    logger.info("graph-tool init")

    import graph_tool as gt
    from graph_tool import topology as gt_topology

    with measure() as graph_memory:
        # create the graph
        g = gt.Graph(directed=True)

        # create the vertices
        g.add_vertex(vertex_count)

        # create the edges
        g.add_edge_list(edges[["tail", "head"]].values)

        # edge property for the travel time
        eprop_t = g.new_edge_property("float")
        g.edge_properties["t"] = eprop_t  # internal property
        g.edge_properties["t"].a = edges["weight"].values
        del eprop_t
    log_memory("graph-tool", "graph", [graph_memory])

    # SSSP

    results = []
    run_memories = []
    logger.info("graph-tool Run")
    for i in range(repeat):
        d = {}

        with measure() as run_memory:
            start = perf_counter()

            dist = gt_topology.shortest_distance(
                g,
                source=g.vertex(idx_from),
                weights=g.ep.t,
                negative_weights=False,
                directed=True,
            )
            dist_matrix = dist.a

            end = perf_counter()
        run_memories.append(run_memory)
        elapsed_time = end - start
        logger.info(
            f"graph-tool Dijkstra {i + 1}/{repeat} - Elapsed time: {elapsed_time:8.4f} s"
        )

        d = {
            "library": "graph-tool",
            "network": reg,
            "trial": i,
            "elapsed_time": elapsed_time,
        }
        results.append(d)

    df = pd.DataFrame.from_records(results)
    logger.info(f"graph-tool min elapsed time : {df.elapsed_time.min():8.4f} s")
    log_memory("graph-tool", "run", run_memories)

elif lib == "NK":
    # NetworKit
    # ---------

    import networkit as nk

    nk_file_format = nk.graphio.Format.NetworkitBinary
    networkit_file_path = os.path.join(
        data_dir, f"{reg}/USA-road-t.{reg}.gr.NetworkitBinary"
    )

    def build_networkit_graph():
        """NetworKit graph from the edges dataframe."""
        graph = nk.Graph(
            n=vertex_count, weighted=True, directed=True, edgesIndexed=False
        )
        for row in edges.itertuples():
            graph.addEdge(row.tail, row.head, w=row.weight)
        return graph

    with measure() as graph_memory:
        if os.path.exists(networkit_file_path):
            g = nk.graphio.readGraph(networkit_file_path, nk_file_format)
            if g.numberOfNodes() != vertex_count:
                # a file written by another version of NetworKit can be read
                # as a graph without vertices: the file is left as it is
                logger.warning(
                    f"{networkit_file_path} read with {g.numberOfNodes()} vertices "
                    f"instead of {vertex_count}: graph built from the edges"
                )
                g = build_networkit_graph()

        else:
            g = build_networkit_graph()
            nk.graphio.writeGraph(g, networkit_file_path, nk_file_format)
    log_memory("NetworKit", "graph", [graph_memory])

    # the memory of the algorithm object counts for the run
    with measure() as init_memory:
        nk_dijkstra = nk.distance.Dijkstra(
            g, idx_from, storePaths=False, storeNodesSortedByDistance=False
        )

    # SSSP

    results = []
    run_memories = []
    logger.info("NetworKit Run")
    for i in range(repeat):
        d = {}

        with measure() as run_memory:
            start = perf_counter()

            nk_dijkstra.run()
            dist_matrix = np.asarray(nk_dijkstra.getDistances(asarray=True))
            dist_matrix = np.where(dist_matrix >= 1.79769313e308, np.inf, dist_matrix)

            end = perf_counter()
        run_memory.retained += init_memory.retained
        run_memory.peak += init_memory.retained
        run_memories.append(run_memory)
        elapsed_time = end - start
        logger.info(
            f"NetworKit Dijkstra {i + 1}/{repeat} - Elapsed time: {elapsed_time:8.4f} s"
        )

        d = {
            "library": "NetworKit",
            "network": reg,
            "trial": i,
            "elapsed_time": elapsed_time,
        }
        results.append(d)

    df = pd.DataFrame.from_records(results)
    logger.info(f"NetworKit min elapsed time : {df.elapsed_time.min():8.4f} s")
    log_memory("NetworKit", "run", run_memories)

elif lib == "S":
    # SciPy
    # -----

    logger.info("SciPy init")
    with measure() as graph_memory:
        graph_csr = build_scipy_graph(edges, vertex_count)
    log_memory("SciPy", "graph", [graph_memory])

    # SSSP

    results = []
    run_memories = []
    logger.info("SciPy run")
    for i in range(repeat):
        d = {}

        with measure() as run_memory:
            start = perf_counter()

            dist_matrix = dijkstra(
                csgraph=graph_csr,
                directed=True,
                indices=idx_from,
                return_predecessors=False,
            )

            end = perf_counter()
        run_memories.append(run_memory)
        elapsed_time = end - start
        logger.info(
            f"SciPy Dijkstra {i + 1}/{repeat} - Elapsed time: {elapsed_time:8.4f} s"
        )

        d = {
            "library": "SciPy",
            "network": reg,
            "trial": i,
            "elapsed_time": elapsed_time,
        }
        results.append(d)

    df = pd.DataFrame.from_records(results)
    logger.info(f"SciPy min elapsed time : {df.elapsed_time.min():8.4f} s")
    log_memory("SciPy", "run", run_memories)

elif lib == "IG":
    # igraph
    # ------

    logger.info("igraph init")

    import igraph as ig

    with measure() as graph_memory:
        g = ig.Graph(n=int(vertex_count), directed=True)
        # the edges are added by chunks: igraph needs about 170 bytes of
        # temporary memory per added edge
        chunk_size = 10_000_000
        for chunk_start in range(0, edge_count, chunk_size):
            chunk = edges.iloc[chunk_start : chunk_start + chunk_size]
            g.add_edges(chunk[["tail", "head"]].values)
        del chunk
        g.es["weight"] = edges["weight"].values
    log_memory("igraph", "graph", [graph_memory])

    # SSSP

    results = []
    run_memories = []
    logger.info("igraph run")
    for i in range(repeat):
        d = {}

        with measure() as run_memory:
            start = perf_counter()

            distances = g.distances(
                source=idx_from, weights="weight", mode="out", algorithm="dijkstra"
            )

            end = perf_counter()
        run_memories.append(run_memory)
        elapsed_time = end - start
        logger.info(
            f"igraph Dijkstra {i + 1}/{repeat} - Elapsed time: {elapsed_time:8.4f} s"
        )

        d = {
            "library": "igraph",
            "network": reg,
            "trial": i,
            "elapsed_time": elapsed_time,
        }
        results.append(d)

    # the result is a list with one list of path lengths per source
    dist_matrix = np.array(distances[0])
    df = pd.DataFrame.from_records(results)
    logger.info(f"igraph min elapsed time : {df.elapsed_time.min():8.4f} s")
    log_memory("igraph", "run", run_memories)

elif lib == "RX":
    # rustworkx
    # ---------

    logger.info("rustworkx init")

    import rustworkx as rx

    with measure() as graph_memory:
        g = rx.PyDiGraph()
        g.add_nodes_from([None] * int(vertex_count))
        # the edges are given as (tail, head, weight) tuples: by chunks, so
        # that the tuples of the whole graph are not in memory at once
        chunk_size = 1_000_000
        for chunk_start in range(0, edge_count, chunk_size):
            chunk = edges.iloc[chunk_start : chunk_start + chunk_size]
            g.extend_from_weighted_edge_list(
                list(
                    zip(
                        chunk["tail"].tolist(),
                        chunk["head"].tolist(),
                        chunk["weight"].tolist(),
                        strict=True,
                    )
                )
            )
        del chunk
    log_memory("rustworkx", "graph", [graph_memory])

    # SSSP

    results = []
    run_memories = []
    logger.info("rustworkx run")
    for i in range(repeat):
        d = {}

        with measure() as run_memory:
            start = perf_counter()

            # the weight of an edge is a Python float: the cost function,
            # called for each edge, is the float type itself
            lengths = rx.dijkstra_shortest_path_lengths(g, idx_from, edge_cost_fn=float)

            end = perf_counter()
        run_memories.append(run_memory)
        elapsed_time = end - start
        logger.info(
            f"rustworkx Dijkstra {i + 1}/{repeat} - Elapsed time: {elapsed_time:8.4f} s"
        )

        d = {
            "library": "rustworkx",
            "network": reg,
            "trial": i,
            "elapsed_time": elapsed_time,
        }
        results.append(d)

    # the result maps the vertices reached from the source, itself excluded,
    # to their path length
    dist_matrix = np.full(int(vertex_count), np.inf)
    dist_matrix[idx_from] = 0.0
    reached = np.fromiter(lengths.keys(), dtype=np.int64, count=len(lengths))
    dist_matrix[reached] = np.fromiter(
        lengths.values(), dtype=np.float64, count=len(lengths)
    )
    df = pd.DataFrame.from_records(results)
    logger.info(f"rustworkx min elapsed time : {df.elapsed_time.min():8.4f} s")
    log_memory("rustworkx", "run", run_memories)


if check_result and lib != "S":
    logger.info("result check")

    # SciPy
    logger.info("SciPy init")
    with measure() as graph_memory:
        graph_csr = build_scipy_graph(edges, vertex_count)
    log_memory("SciPy", "graph", [graph_memory])

    logger.info("SciPy run")
    with measure() as run_memory:
        start = perf_counter()
        dist_matrix_ref = dijkstra(
            csgraph=graph_csr,
            directed=True,
            indices=idx_from,
            return_predecessors=False,
        )
        end = perf_counter()
    elapsed_time = end - start
    log_memory("SciPy", "run", [run_memory])

    logger.info(f"SciPy Dijkstra - Elapsed time: {elapsed_time:8.4f} s")
    logger.info(f"isinf : {np.isinf(dist_matrix_ref).any()}")
    logger.info(
        f"allclose : {np.allclose(dist_matrix_ref, dist_matrix, equal_nan=True)}"
    )


logger.info("exit")
