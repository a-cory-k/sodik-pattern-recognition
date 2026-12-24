from __future__ import annotations

import numpy as np
from numba import float64, njit


@njit(float64(float64, float64), cache=True, inline="always")
def _theta_from_q(qx: float, qy: float) -> float:
    if qx * qx + qy * qy <= 1e-12:
        return -1.0
    theta = 0.5 * np.arctan2(qy, qx)
    if theta < 0.0:
        theta += np.pi
    return theta


@njit(float64(float64, float64), cache=True, inline="always")
def _angle_distance_pi(a: float, b: float) -> float:
    diff = abs(a - b)
    if diff > np.pi:
        diff -= np.pi
    if diff > 0.5 * np.pi:
        diff = np.pi - diff
    return diff
