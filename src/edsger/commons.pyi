"""Type stubs for edsger.commons Cython module.

The C-level definitions (DTYPE_INF, check_graph_arguments, check_pointers,
check_indices) are only available to the other Cython modules, through
commons.pxd.
"""

import numpy as np
import numpy.typing as npt

DTYPE_PY: type[np.float64]
DTYPE_INF_PY: float
INF_FREQ_PY: float
MIN_FREQ_PY: float
A_VERY_SMALL_TIME_INTERVAL_PY: float

def validate_graph(
    indptr: npt.NDArray[np.uint32],
    indices: npt.NDArray[np.uint32],
    data: npt.ArrayLike | None = None,
    nonnegative: bool = True,
) -> None: ...
