# Stability

Edsger follows [semantic versioning](https://semver.org/). Code that uses the public API of version 1.0 works with all the 1.x versions.

## Public API

- The names in `edsger.__all__`: the graph classes, `ConvergenceError` and `__version__`. They are imported from `edsger`, or from `edsger.path`, `edsger.components`, `edsger.spanning_tree` and `edsger.centrality`.
- `edsger.gtfs`: `from_gtfs` and `TransitNetwork`.
- `edsger.networks`: the test networks.

These are the names, the arguments and the results described in the [API reference](api.md). The names starting with an underscore are not public.

## Internal modules

All the other modules are internal, and may change or be removed in any version. This includes the Cython functions on CSR and CSC arrays, such as `edsger.dijkstra.compute_sssp`, and `edsger.commons.validate_graph`. They can still be imported, but a program that calls them should pin the version of Edsger.

## Deprecations

A public name or argument is first deprecated: it still works, and gives a `DeprecationWarning` with its replacement. It is only removed in the next major version. Python hides most of these warnings by default; `python -W default` and pytest show them.

| Deprecated | Since | Replacement |
|---|---|---|
| `return_series=True` | 1.0 | `output="pandas"` |
| `return_inf` in `HyperpathGenerating.run` | 1.0 | none, it has no effect |

## What may change in a minor version

- The supported versions of Python, NumPy and pandas: an old version may be dropped.
- The pickle files of the graphs: they are meant for the version of Edsger that wrote them, see [Saving a built graph](quickstart.md#saving-a-built-graph).
- The last digits of the floating-point results, and the path returned when several are equally short.
- The speed, the memory use, and the text of the messages.
