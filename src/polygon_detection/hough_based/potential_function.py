"""Scratch-based piecewise-linear potential H(t) construction.

The caller keeps active intervals sorted by t-start and t-end during the rho
sweep. This builder merges those two event streams in one pass, without
building or sorting a separate t-event array for each rho row.
"""

import numpy as np
from numba import float32, float64, int32, int64, njit

F32_1D = float32[::1]
F32_2D = float32[:, ::1]
F64_1D = float64[::1]
I32_1D = int32[::1]


@njit(cache=True, inline="always")
def _abs_int(a: int) -> int:
    if a < 0:
        return -a
    return a


@njit(cache=True, inline="always")
def _weighted_quality(
    interval_id: int,
    interval_rho_center_sub: np.ndarray,
    interval_rho_half_sub: np.ndarray,
    interval_quality: np.ndarray,
    rho_sub: int,
    rho_weight_lut: np.ndarray,
) -> float:
    half_sub = interval_rho_half_sub[interval_id]
    d_sub = _abs_int(rho_sub - interval_rho_center_sub[interval_id])
    if d_sub > half_sub:
        return 0.0
    return interval_quality[interval_id] * rho_weight_lut[half_sub, d_sub]


@njit(cache=True)
def build_potential_scratch(
    active_start_ids: np.ndarray,
    active_end_ids: np.ndarray,
    active_interval_count: int,
    interval_rho_center_sub: np.ndarray,
    interval_rho_half_sub: np.ndarray,
    interval_t0: np.ndarray,
    interval_t1: np.ndarray,
    interval_quality: np.ndarray,
    rho_sub: int,
    rho_weight_lut: np.ndarray,
    alpha: float,
    out_starts: np.ndarray,
    out_ends: np.ndarray,
    out_h_starts: np.ndarray,
    out_slopes: np.ndarray,
    slope_floor: float,
    flat_eps: float,
    same_x_eps: float,
) -> int:
    """Build piecewise-linear H(t) by merging sorted start/end streams."""
    if active_interval_count <= 0:
        return 0

    start_pos = 0
    end_pos = 0

    next_start = np.inf
    if start_pos < active_interval_count:
        next_start = interval_t0[active_start_ids[start_pos]]
    next_end = np.inf
    if end_pos < active_interval_count:
        next_end = interval_t1[active_end_ids[end_pos]]

    first_t = next_start
    if next_end < first_t:
        first_t = next_end

    piece_count = 0
    h = 0.0
    coverage = 0.0

    out_starts[piece_count] = first_t
    out_ends[piece_count] = first_t
    out_h_starts[piece_count] = 0.0
    out_slopes[piece_count] = -alpha
    piece_count += 1

    prev_t = first_t

    while start_pos < active_interval_count or end_pos < active_interval_count:
        next_start = np.inf
        if start_pos < active_interval_count:
            next_start = interval_t0[active_start_ids[start_pos]]
        next_end = np.inf
        if end_pos < active_interval_count:
            next_end = interval_t1[active_end_ids[end_pos]]

        current_t = next_start
        if next_end < current_t:
            current_t = next_end

        if current_t > prev_t + same_x_eps:
            slope = coverage - alpha
            if abs(slope) <= flat_eps:
                slope = slope_floor

            out_starts[piece_count] = prev_t
            out_ends[piece_count] = current_t
            out_h_starts[piece_count] = h
            out_slopes[piece_count] = slope
            piece_count += 1

            h += slope * (current_t - prev_t)

        while start_pos < active_interval_count:
            interval_id = active_start_ids[start_pos]
            if abs(interval_t0[interval_id] - current_t) > same_x_eps:
                break
            coverage += _weighted_quality(
                interval_id,
                interval_rho_center_sub,
                interval_rho_half_sub,
                interval_quality,
                rho_sub,
                rho_weight_lut,
            )
            start_pos += 1

        while end_pos < active_interval_count:
            interval_id = active_end_ids[end_pos]
            if abs(interval_t1[interval_id] - current_t) > same_x_eps:
                break
            coverage -= _weighted_quality(
                interval_id,
                interval_rho_center_sub,
                interval_rho_half_sub,
                interval_quality,
                rho_sub,
                rho_weight_lut,
            )
            end_pos += 1

        prev_t = current_t

    out_starts[piece_count] = prev_t
    out_ends[piece_count] = prev_t
    out_h_starts[piece_count] = h
    out_slopes[piece_count] = -alpha
    piece_count += 1

    return piece_count


_abs_int.compile((int64,))
_weighted_quality.compile((int64, I32_1D, I32_1D, F32_1D, int64, F32_2D))
build_potential_scratch.compile(
    (
        I32_1D,
        I32_1D,
        int64,
        I32_1D,
        I32_1D,
        F32_1D,
        F32_1D,
        F32_1D,
        int64,
        F32_2D,
        float64,
        F64_1D,
        F64_1D,
        F64_1D,
        F64_1D,
        float64,
        float64,
        float64,
    )
)
