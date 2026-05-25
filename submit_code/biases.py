"""Bias and privacy-level generators shared by multiple scenarios."""

from __future__ import annotations

from itertools import product
from typing import List, Sequence

import numpy as np


def monotone_biases(step_small: float, step_big: float, n_sites: int) -> List[List[float]]:
    """Reproduce the discrete monotone bias grid."""
    if n_sites < 2:
        raise ValueError("n_sites must be at least 2 (target + source sites).")
    levels = [0.0, float(step_small), float(step_big)]
    n_source = n_sites - 1
    combos = [
        combo
        for combo in product(levels, repeat=n_source)
        if all(combo[i] <= combo[i + 1] for i in range(n_source - 1))
    ]
    order = {value: idx for idx, value in enumerate(levels)}
    combos.sort(key=lambda combo: tuple(order[val] for val in reversed(combo)))
    all_biases = [[0.0] + list(combo) for combo in combos]
    return all_biases[:9]


def continuous_biases(
    end_val: float, num_points: int, n_sites: int, start_exp: float = -5.0
) -> List[List[float]]:
    """Log-spaced continuous bias grid."""
    if end_val <= 0:
        raise ValueError("end_val must be positive for log-space sampling.")
    exponents = np.logspace(start_exp, np.log(end_val), num_points, base=np.e)
    return [[0.0] + [float(v)] * (n_sites - 1) for v in exponents]
