from __future__ import annotations

import numpy as np


def _lut_step(
    bin_size: float,
    max_error: float | None,
    *,
    default_subbins_per_bin: int,
) -> float:
    if max_error is None:
        return float(bin_size) / float(default_subbins_per_bin)
    if max_error <= 0.0:
        raise ValueError("LUT max error must be positive")
    subbins = max(1, int(np.ceil(float(bin_size) / float(max_error))))
    return float(bin_size) / float(subbins)


# def _build_distance_weight_lut(
#     delta_theta: float,
#     rho_epsilon: float,
#     theta_step: float,
#     rho_step: float,
# ) -> np.ndarray:
#     theta_count = int(np.ceil(delta_theta / theta_step)) + 1
#     rho_count = int(np.ceil(rho_epsilon / rho_step)) + 1
#     lut = np.zeros((theta_count, rho_count), dtype=np.float32)
#     for theta_idx in range(theta_count):
#         theta_dist = float(theta_idx) * theta_step
#         if theta_dist >= delta_theta:
#             continue
#         theta_ratio = theta_dist / delta_theta
#         theta_weight = 1.0 - theta_ratio * theta_ratio
#         for rho_idx in range(rho_count):
#             rho_dist = float(rho_idx) * rho_step
#             if rho_dist >= rho_epsilon:
#                 continue
#             rho_ratio = rho_dist / rho_epsilon
#             rho_weight = 1.0 - rho_ratio * rho_ratio
#             lut[theta_idx, rho_idx] = theta_weight * rho_weight
#     return lut


def _build_distance_weight_lut(
    delta_theta: float,
    rho_epsilon: float,
    theta_step: float,
    rho_step: float,
) -> np.ndarray:
    theta_count = int(np.ceil(delta_theta / theta_step)) + 1
    rho_count = int(np.ceil(rho_epsilon / rho_step)) + 1

    lut = np.zeros((theta_count, rho_count), dtype=np.float32)

    inv_delta_theta = 1.0 / delta_theta
    inv_rho_epsilon = 1.0 / rho_epsilon

    for theta_idx in range(theta_count):
        theta_dist = float(theta_idx) * theta_step
        theta_ratio = theta_dist * inv_delta_theta

        if theta_ratio >= 1.0:
            continue

        theta_ratio_sq = theta_ratio * theta_ratio

        for rho_idx in range(rho_count):
            rho_dist = float(rho_idx) * rho_step
            rho_ratio = rho_dist * inv_rho_epsilon

            if rho_ratio >= 1.0:
                continue

            rho_ratio_sq = rho_ratio * rho_ratio

            joint = 1.0 - theta_ratio_sq - rho_ratio_sq

            if joint > 0.0:
                lut[theta_idx, rho_idx] = np.float32(joint)

    return lut
