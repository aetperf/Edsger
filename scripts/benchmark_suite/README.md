# Benchmark suite

Single-source shortest paths (Dijkstra) with Edsger, SciPy, graph-tool, NetworKit, igraph and rustworkx, on graphs of different kinds: a library tuned on road networks only can be slow elsewhere.

| Graph | Kind | Weights |
|---|---|---|
| `road-NY`, `road-USA` | DIMACS road networks | travel time |
| `transit-MBTA` | transit network of Boston, from a GTFS feed | travel time, many of them zero |
| `grid` | square grid, 1024 x 1024 | `real`, `int` |
| `random` | uniform random graph, 2^20 vertices | `real`, `int` |
| `rmat` | R-MAT, scale 20: skewed degrees | `real`, `int` |
| `social-pokec` | SNAP soc-Pokec, social network | `real`, `int` |
| `web-BerkStan` | SNAP web-BerkStan, web links | `real`, `int` |
| `social-datagen` | LDBC Graphalytics datagen-7.5-fb | supplied |

The graphs without weights are given two kinds: `real`, uniform in (0, 1], and `int`, integers from 1 to 10, with many equal path lengths.

## Method

- **Released binaries only.** Edsger is the PyPI wheel. `sssp.py` stops if Edsger is imported from a build of the repository.
- **Same input.** Each graph is normalised once: contiguous vertices, no self-loop, no parallel edge, edges sorted by tail and head.
- **Three sources per graph**, drawn with a fixed seed among the vertices that reach at least a quarter of the graph. Each is run 3 times. The reported time is the mean over the sources of their best run.
- **Only the computation is timed**, not the graph build nor the conversion of the result to a NumPy array.
- **Every result is checked** against the path lengths of SciPy.
- **One core, one library at a time.** The runner waits while other processes use more than 1.5 cores, runs the disturbed measures again, and marks those that stay disturbed.
- **Every graph is reported**, those where Edsger is not the fastest included. In the geometric mean, a graph with two kinds of weights counts once.

## Linux (published results)

```bash
uv venv --python 3.14 ~/.cache/edsger-bench/venv
uv pip install --python ~/.cache/edsger-bench/venv/bin/python --only-binary :all: -r requirements.txt
PY=~/.cache/edsger-bench/venv/bin/python

$PY graphs.py     # once: downloads and prepares the graphs
$PY run_suite.py --cpu 4 --graph-tool-python ~/miniconda3/envs/edsger-bench-gt/bin/python
$PY report.py     # the tables again, from results_linux.json
$PY plot.py       # the figure of the documentation (needs matplotlib)
```

`--cpu` pins the runs to a core: choose a performance core. `--resume` continues an interrupted suite. The graphs go to `EDSGER_BENCH_DIR`, and the DIMACS networks are read from `DIMACS_DATA_DIR`.

## Windows (occasional check)

Not published: it is there to catch a slow or broken Windows wheel. Without graph-tool, and on a few graphs:

```powershell
py -3.14 -m venv bench-venv
bench-venv\Scripts\pip install --only-binary :all: -r requirements.txt
$env:EDSGER_BENCH_DIR = "C:\edsger_bench"
bench-venv\Scripts\python graphs.py grid random web-BerkStan
bench-venv\Scripts\python run_suite.py -l edsger scipy networkit -g grid-real random-real web-BerkStan-int
```

Compare the ratios to SciPy with those of Linux, not the times: the computers differ. Windows does not pin the runs or wait for a quiet computer.
