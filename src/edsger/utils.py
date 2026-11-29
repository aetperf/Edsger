"""Deprecated module, kept for backward compatibility.

``generate_random_network`` and ``create_sf_network`` are in
:mod:`edsger.networks`.
"""

import warnings

import pandas as pd

from edsger import networks

__all__ = ["create_sf_network", "generate_random_network"]


def _deprecated(name: str) -> None:
    warnings.warn(
        f"edsger.utils.{name} is deprecated, use edsger.networks.{name}",
        DeprecationWarning,
        stacklevel=3,
    )


def generate_random_network(*args, **kwargs) -> pd.DataFrame:
    """Deprecated alias of :func:`edsger.networks.generate_random_network`."""
    _deprecated("generate_random_network")
    return networks.generate_random_network(*args, **kwargs)


def create_sf_network(
    dwell_time: float = 0.0, board_alight_ratio: float = 0.5
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Deprecated: the edges of :func:`edsger.networks.create_sf_network`,
    with the demand of the example (one unit from vertex 0 to vertex 12).

    The default dwell time is 0, while it is 1.0e-6 in
    :func:`edsger.networks.create_sf_network`.
    """
    _deprecated("create_sf_network")
    edges = networks.create_sf_network(
        dwell_time=dwell_time, board_alight_ratio=board_alight_ratio
    )
    demand = pd.DataFrame(
        {"origin_vertex_id": [0], "destination_vertex_id": [12], "demand": [1.0]}
    )
    return edges, demand
