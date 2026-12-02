"""Platform-dependent test selection."""

import sys

import pytest

# Pyodide (WebAssembly in a browser, or Node.js) cannot start threads
CAN_START_THREADS = sys.platform != "emscripten"


def pytest_collection_modifyitems(config, items):
    if CAN_START_THREADS:
        return
    skip = pytest.mark.skip(reason="threads cannot be started on this platform")
    for item in items:
        if "requires_threads" in item.keywords:
            item.add_marker(skip)
