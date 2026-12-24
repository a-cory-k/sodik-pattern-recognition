from __future__ import annotations

import math


def theta_bin_center(theta_bin: int, theta_bin_size: float) -> float:
    return (float(theta_bin) * theta_bin_size) % math.pi


def rho_t_to_xy(rho: float, t: float, theta: float) -> tuple[float, float]:
    normal_x = math.cos(theta)
    normal_y = math.sin(theta)
    tangent_x = -normal_y
    tangent_y = normal_x
    return rho * normal_x + t * tangent_x, rho * normal_y + t * tangent_y
