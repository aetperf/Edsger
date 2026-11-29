# Installation

Edsger requires Python 3.11 or later.

```bash
pip install edsger
```

NumPy and pandas are installed as dependencies. Two other packages are optional: [PyArrow](https://arrow.apache.org/docs/python/) for pandas dataframes with Arrow data types, and Polars for Polars dataframes.

```bash
pip install "edsger[arrow,polars]"
```

## Binary wheels

Wheels are published on [PyPI](https://pypi.org/project/edsger/) for CPython 3.11 to 3.15, and for the free-threaded builds of CPython 3.14 and 3.15, on the following platforms.

| System | Architecture | Compiler |
|---|---|---|
| Linux (glibc and musl) | x86_64, aarch64 | Clang |
| Windows | x86_64, ARM64 | MSVC |
| macOS | x86_64, arm64 | Apple Clang |

On the other platforms, pip builds the package from the source distribution, which requires a C compiler.

The wheels only use the baseline instruction set of their architecture, so that they run on any CPU of this architecture. A build from source is tuned for the CPU of the build machine, see below.

On the free-threaded builds of CPython, the algorithms run without the GIL: several graphs, or several copies of a graph, can be processed by parallel threads. A graph object can be shared by several threads: each run returns its own result, while the path stored for `get_path` is the one of the last run to finish.

## From source

```bash
git clone https://github.com/aetperf/Edsger.git
cd Edsger
pip install .
```

A build from source on Linux or macOS uses `-march=native`: the binary is tuned for the CPU of the build machine and may not run on another one. To build binaries meant to run on other machines, e.g. for a package repository, set `EDSGER_PORTABLE=1`: the baseline instruction set of the architecture is then used, as in the wheels and the conda packages. The compiler is the default one of the Python installation. Another compiler can be selected with the `CC` environment variable.

```bash
CC=clang pip install .
```

On Linux, the Dijkstra code is about 10% faster when compiled with Clang than with GCC, see [Benchmarks](benchmarks.md).

## Check

```python
import edsger

edsger.__version__
```
