"""TSEMO: Thompson Sampling Efficient Multi-objective Optimization in Python."""

from .core import (
    TSEMO,
    SpectralGPSample,
    nsga2,
    hypervolume,
    non_dominated_mask,
    fast_non_dominated_sort,
    crowding_distance,
)
from .benchmarks import zdt1, zdt2, vlmop2

__version__ = "0.1.0"

__all__ = [
    "TSEMO", "SpectralGPSample", "nsga2", "hypervolume", "non_dominated_mask",
    "fast_non_dominated_sort", "crowding_distance", "zdt1", "zdt2", "vlmop2",
]
