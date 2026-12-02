"""The examples of the docstrings are run, so that they stay up to date."""

import doctest
import importlib

import numpy as np
import pytest

MODULES = [
    "edsger.centrality",
    "edsger.components",
    "edsger.gtfs",
    "edsger.networks",
    "edsger.path",
    "edsger.spanning_tree",
]


# doctest patches linecache: it cannot run in several threads at a time
@pytest.mark.thread_unsafe
# int32 is the default integer of NumPy on 32-bit platforms (WebAssembly):
# the outputs then print without the ", dtype=int32" of the examples
@pytest.mark.skipif(
    np.dtype(np.intp).itemsize < 8, reason="int32 arrays print differently"
)
@pytest.mark.parametrize("name", MODULES)
def test_docstring_examples(name):
    module = importlib.import_module(name)
    finder = doctest.DocTestFinder(exclude_empty=True)
    # the examples of the classes re-exported by a module are run with the
    # module where they are defined
    tests = [
        test
        for test in finder.find(module)
        if test.name.split(".")[1] == name.split(".")[1]
    ]
    runner = doctest.DocTestRunner(optionflags=doctest.NORMALIZE_WHITESPACE)
    for test in tests:
        runner.run(test)
    results = runner.summarize(verbose=False)
    assert results.attempted > 0
    assert results.failed == 0
