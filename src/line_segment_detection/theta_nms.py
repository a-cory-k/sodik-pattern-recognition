from __future__ import annotations

import numpy as np
from numba import boolean, float64, int64, njit, prange

from .numba_types import BOOL_1D, F32_1D, F64_1D, I32_1D, I64_1D


@njit(cache=True, parallel=True)
def _theta_nms_output_candidates(
    output_t_start: np.ndarray,
    output_t_end: np.ndarray,
    output_score: np.ndarray,
    output_rho_indices: np.ndarray,
    output_counts_by_theta: np.ndarray,
    theta_values: np.ndarray,
    cos_theta: np.ndarray,
    sin_theta: np.ndarray,
    rho_min: float,
    rho_bin_size: float,
    max_output_candidates_per_theta: int,
    theta_radius_bins: int,
    endpoint_distance: float,
    overlap_ratio_threshold: float,
    accepted_mask: np.ndarray,
) -> None:
    theta_count = theta_values.shape[0]
    output_capacity = accepted_mask.shape[0]

    for output_idx in prange(output_capacity):
        accepted_mask[output_idx] = False

        theta_idx = output_idx // max_output_candidates_per_theta
        if theta_idx < 0 or theta_idx >= theta_count:
            continue
        local_idx = output_idx - theta_idx * max_output_candidates_per_theta
        if local_idx >= int(output_counts_by_theta[theta_idx]):
            continue

        if not _is_suppressed_by_theta_neighbor(
            output_idx,
            theta_idx,
            output_t_start,
            output_t_end,
            output_score,
            output_rho_indices,
            output_counts_by_theta,
            cos_theta,
            sin_theta,
            rho_min,
            rho_bin_size,
            max_output_candidates_per_theta,
            theta_radius_bins,
            endpoint_distance,
            overlap_ratio_threshold,
        ):
            accepted_mask[output_idx] = True


@njit(cache=True, inline="always")
def _is_suppressed_by_theta_neighbor(
    candidate_output_idx: int,
    candidate_theta_idx: int,
    output_t_start: np.ndarray,
    output_t_end: np.ndarray,
    output_score: np.ndarray,
    output_rho_indices: np.ndarray,
    output_counts_by_theta: np.ndarray,
    cos_theta: np.ndarray,
    sin_theta: np.ndarray,
    rho_min: float,
    rho_bin_size: float,
    max_output_candidates_per_theta: int,
    theta_radius_bins: int,
    endpoint_distance: float,
    overlap_ratio_threshold: float,
) -> bool:
    theta_count = cos_theta.shape[0]
    candidate_score = float(output_score[candidate_output_idx])
    candidate_rho_idx = int(output_rho_indices[candidate_output_idx])
    candidate_rho = (
        rho_min + float(candidate_rho_idx) * rho_bin_size
    )
    candidate_t0 = float(output_t_start[candidate_output_idx])
    candidate_t1 = float(output_t_end[candidate_output_idx])
    if candidate_t1 < candidate_t0:
        tmp = candidate_t0
        candidate_t0 = candidate_t1
        candidate_t1 = tmp
    candidate_length = candidate_t1 - candidate_t0
    if candidate_length <= 1e-12:
        return True

    candidate_cos = float(cos_theta[candidate_theta_idx])
    candidate_sin = float(sin_theta[candidate_theta_idx])

    for theta_delta in range(-theta_radius_bins, theta_radius_bins + 1):
        suppressor_theta_idx = candidate_theta_idx + theta_delta
        if suppressor_theta_idx < 0:
            suppressor_theta_idx += theta_count
        elif suppressor_theta_idx >= theta_count:
            suppressor_theta_idx -= theta_count

        start = suppressor_theta_idx * max_output_candidates_per_theta
        end = start + int(output_counts_by_theta[suppressor_theta_idx])
        suppressor_cos = float(cos_theta[suppressor_theta_idx])
        suppressor_sin = float(sin_theta[suppressor_theta_idx])

        for suppressor_output_idx in range(start, end):
            if suppressor_output_idx == candidate_output_idx:
                continue

            suppressor_score = float(output_score[suppressor_output_idx])
            if suppressor_score < candidate_score:
                continue
            if (
                suppressor_score == candidate_score
                and suppressor_output_idx >= candidate_output_idx
            ):
                continue

            if _theta_candidate_suppresses(
                candidate_rho,
                candidate_t0,
                candidate_t1,
                candidate_length,
                candidate_cos,
                candidate_sin,
                suppressor_output_idx,
                output_t_start,
                output_t_end,
                output_rho_indices,
                suppressor_cos,
                suppressor_sin,
                rho_min,
                rho_bin_size,
                endpoint_distance,
                overlap_ratio_threshold,
            ):
                return True

    return False


@njit(
    boolean(
        float64,
        float64,
        float64,
        float64,
        float64,
        float64,
        int64,
        F32_1D,
        F32_1D,
        I32_1D,
        float64,
        float64,
        float64,
        float64,
        float64,
        float64,
    ),
    cache=True,
    inline="always",
)
def _theta_candidate_suppresses(
    candidate_rho: float,
    candidate_t0: float,
    candidate_t1: float,
    candidate_length: float,
    candidate_cos: float,
    candidate_sin: float,
    suppressor_output_idx: int,
    output_t_start: np.ndarray,
    output_t_end: np.ndarray,
    output_rho_indices: np.ndarray,
    suppressor_cos: float,
    suppressor_sin: float,
    rho_min: float,
    rho_bin_size: float,
    endpoint_distance: float,
    overlap_ratio_threshold: float,
) -> bool:
    suppressor_rho_idx = int(output_rho_indices[suppressor_output_idx])
    suppressor_rho = (
        rho_min + float(suppressor_rho_idx) * rho_bin_size
    )
    suppressor_t0 = float(output_t_start[suppressor_output_idx])
    suppressor_t1 = float(output_t_end[suppressor_output_idx])
    if suppressor_t1 < suppressor_t0:
        tmp = suppressor_t0
        suppressor_t0 = suppressor_t1
        suppressor_t1 = tmp

    candidate_x0 = candidate_rho * candidate_cos - candidate_t0 * candidate_sin
    candidate_y0 = candidate_rho * candidate_sin + candidate_t0 * candidate_cos
    candidate_x1 = candidate_rho * candidate_cos - candidate_t1 * candidate_sin
    candidate_y1 = candidate_rho * candidate_sin + candidate_t1 * candidate_cos

    rho0_in_suppressor = (
        candidate_x0 * suppressor_cos + candidate_y0 * suppressor_sin
    )
    rho1_in_suppressor = (
        candidate_x1 * suppressor_cos + candidate_y1 * suppressor_sin
    )
    if abs(rho0_in_suppressor - suppressor_rho) > endpoint_distance:
        return False
    if abs(rho1_in_suppressor - suppressor_rho) > endpoint_distance:
        return False

    t0_in_suppressor = -candidate_x0 * suppressor_sin + candidate_y0 * suppressor_cos
    t1_in_suppressor = -candidate_x1 * suppressor_sin + candidate_y1 * suppressor_cos
    if t1_in_suppressor < t0_in_suppressor:
        tmp = t0_in_suppressor
        t0_in_suppressor = t1_in_suppressor
        t1_in_suppressor = tmp

    overlap = (
        min(suppressor_t1, t1_in_suppressor)
        - max(suppressor_t0, t0_in_suppressor)
    )
    if overlap <= 0.0:
        return False

    return overlap / candidate_length >= overlap_ratio_threshold


_theta_nms_output_candidates.compile(
    (
        F32_1D,
        F32_1D,
        F32_1D,
        I32_1D,
        I64_1D,
        F64_1D,
        F64_1D,
        F64_1D,
        float64,
        float64,
        int64,
        int64,
        float64,
        float64,
        BOOL_1D,
    )
)

_is_suppressed_by_theta_neighbor.compile(
    (
        int64,
        int64,
        F32_1D,
        F32_1D,
        F32_1D,
        I32_1D,
        I64_1D,
        F64_1D,
        F64_1D,
        float64,
        float64,
        int64,
        int64,
        float64,
        float64,
    )
)
