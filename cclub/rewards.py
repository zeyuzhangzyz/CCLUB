"""The scalarised reward."""
from __future__ import annotations

import numpy as np


def scalarize(safety: np.ndarray, utility: np.ndarray, w) -> np.ndarray:
    """mu = w * u + (1 - w) * s, with w the weight on utility."""
    return w * utility + (1.0 - w) * safety
