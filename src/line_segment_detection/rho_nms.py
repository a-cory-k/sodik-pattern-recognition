from __future__ import annotations

import numpy as np
from numba import boolean, float64, int64, njit

from .numba_types import F32_1D, I32_1D


@njit(
    boolean(int64, F32_1D, F32_1D, F32_1D, I32_1D, int64, int64, float64),
    cache=True,
    inline="always",
)
def _is_suppressed_by_rho_neighbor(
    candidate_idx: int,
    candidate_t_start: np.ndarray,
    candidate_t_end: np.ndarray,
    candidate_score: np.ndarray,
    candidate_rho_indices: np.ndarray,
    candidate_count: int,
    rho_radius_bins: int,
    overlap_ratio_threshold: float,
) -> bool:
    score = float(candidate_score[candidate_idx])
    rho_idx = int(candidate_rho_indices[candidate_idx])
    t0 = float(candidate_t_start[candidate_idx])
    t1 = float(candidate_t_end[candidate_idx])
    if t1 < t0:
        tmp = t0
        t0 = t1
        t1 = tmp
    length = t1 - t0
    if length <= 1e-12:
        return True

    for other_idx in range(candidate_count):
        if other_idx == candidate_idx:
            continue
        other_rho = int(candidate_rho_indices[other_idx])
        rho_delta = other_rho - rho_idx
        if rho_delta < 0:
            rho_delta = -rho_delta
        if rho_delta > rho_radius_bins:
            continue

        other_score = float(candidate_score[other_idx])
        if other_score < score:
            continue
        if other_score == score and other_idx >= candidate_idx:
            continue

        other_t0 = float(candidate_t_start[other_idx])
        other_t1 = float(candidate_t_end[other_idx])
        if other_t1 < other_t0:
            tmp = other_t0
            other_t0 = other_t1
            other_t1 = tmp

        overlap = min(t1, other_t1) - max(t0, other_t0)
        if overlap <= 0.0:
            continue
        if overlap / length >= overlap_ratio_threshold:
            return True

    return False
