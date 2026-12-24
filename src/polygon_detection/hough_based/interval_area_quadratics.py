from __future__ import annotations

import math

import numpy as np
import numpy.typing as npt
from numba import njit

__all__ = [
    "compute_interval_area_quadratic_piece_count_bounds",
    "compute_interval_area_quadratic_pieces",
]


def compute_interval_area_quadratic_pieces(
    interval_starts: np.ndarray,
    interval_ends: np.ndarray,
    growth_rates: np.ndarray,
    alpha: float,
    min_length: float,
    max_length: float,
    zero_eps: float = 1e-9,
) -> tuple[
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
]:
    """Return sparse nonzero intervals and quadratic pieces.

    The returned tuple is:

    1. combined nonzero intervals where either ``A_-`` or ``A_+`` is nonzero
    2. nonzero intervals for the negative/left direction ``A_-``
    3. nonzero intervals for the positive/right direction ``A_+``
    4. quadratic pieces for ``A_-``
    5. quadratic pieces for ``A_+``

    Interval arrays have rows ``(start, end)``. Piece arrays have rows
    ``(start, end, c0, c1, c2)`` and evaluate as:
    ``A(p) = c0 + c1 * p + c2 * p * p``.
    """
    starts = np.asarray(interval_starts, dtype=np.float64)
    ends = np.asarray(interval_ends, dtype=np.float64)
    rates = np.asarray(growth_rates, dtype=np.float64)
    if starts.ndim != 1 or ends.ndim != 1 or rates.ndim != 1:
        raise ValueError(
            "interval_starts, interval_ends, and growth_rates must be 1D")
    if starts.shape[0] != ends.shape[0] or starts.shape[0] != rates.shape[0]:
        raise ValueError(
            "interval_starts, interval_ends, and growth_rates must align")
    if starts.shape[0] == 0:
        return (
            np.empty((0, 2), dtype=np.float64),
            np.empty((0, 2), dtype=np.float64),
            np.empty((0, 2), dtype=np.float64),
            np.empty((0, 5), dtype=np.float64),
            np.empty((0, 5), dtype=np.float64),
        )
    if np.any(ends <= starts):
        raise ValueError("every interval end must be greater than its start")
    if max_length < min_length:
        raise ValueError(
            "max_length must be greater than or equal to min_length")
    if min_length < 0.0:
        raise ValueError("min_length must be non-negative")

    return _compute_interval_area_quadratic_pieces_numba(
        starts,
        ends,
        rates,
        float(alpha),
        float(min_length),
        float(max_length),
        float(zero_eps),
    )


def compute_interval_area_quadratic_piece_count_bounds(
    interval_starts: np.ndarray,
    interval_ends: np.ndarray,
    growth_rates: np.ndarray,
    alpha: float,
    min_length: float,
    max_length: float,
    zero_eps: float = 1e-9,
) -> tuple[int, int, int, int, int]:
    starts = np.asarray(interval_starts, dtype=np.float64)
    ends = np.asarray(interval_ends, dtype=np.float64)
    rates = np.asarray(growth_rates, dtype=np.float64)
    if starts.shape[0] == 0:
        return 0, 0, 0, 0, 0
    return _compute_interval_area_quadratic_piece_count_bounds_numba(
        starts,
        ends,
        rates,
        float(alpha),
        float(min_length),
        float(max_length),
        float(zero_eps),
    )


@njit(cache=True)
def _compute_interval_area_quadratic_pieces_numba(
    interval_starts: np.ndarray,
    interval_ends: np.ndarray,
    growth_rates: np.ndarray,
    alpha: float,
    min_length: float,
    max_length: float,
    zero_eps: float,
) -> tuple[np.ndarray, np.ndarray]:
    starts, ends, h_starts, slopes = _build_potential_arrays_numba(
        interval_starts,
        interval_ends,
        growth_rates,
        alpha,
    )
    return _compute_area_piece_arrays_numba(
        starts,
        ends,
        h_starts,
        slopes,
        min_length,
        max_length,
        zero_eps,
    )


@njit(cache=True)
def _compute_interval_area_quadratic_piece_count_bounds_numba(
    interval_starts: np.ndarray,
    interval_ends: np.ndarray,
    growth_rates: np.ndarray,
    alpha: float,
    min_length: float,
    max_length: float,
    zero_eps: float,
) -> tuple[int, int, int, int, int]:
    starts, ends, h_starts, slopes = _build_potential_arrays_numba(
        interval_starts,
        interval_ends,
        growth_rates,
        alpha,
    )
    minus_piece_bound = _count_area_piece_breakpoint_bound_numba(
        starts, ends, h_starts, slopes, min_length, max_length, True, zero_eps
    )
    plus_piece_bound = _count_area_piece_breakpoint_bound_numba(
        starts, ends, h_starts, slopes, min_length, max_length, False, zero_eps
    )
    return (
        minus_piece_bound + plus_piece_bound,
        minus_piece_bound,
        plus_piece_bound,
        minus_piece_bound,
        plus_piece_bound,
    )


@njit(cache=True)
def _build_potential_arrays_numba(
    interval_starts: np.ndarray,
    interval_ends: np.ndarray,
    growth_rates: np.ndarray,
    alpha: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    interval_count = interval_starts.shape[0]
    raw_knots = np.empty(2 * interval_count, dtype=np.float64)
    raw_count = 0
    for i in range(interval_count):
        raw_knots[raw_count] = interval_starts[i]
        raw_count += 1
        raw_knots[raw_count] = interval_ends[i]
        raw_count += 1

    sorted_knots = np.sort(raw_knots[:raw_count])
    unique_knots = np.empty(raw_count, dtype=np.float64)
    unique_count = 0
    for i in range(raw_count):
        value = sorted_knots[i]
        if unique_count == 0 or abs(value - unique_knots[unique_count - 1]) > 1e-9:
            unique_knots[unique_count] = value
            unique_count += 1

    piece_count = unique_count + 1
    starts = np.empty(piece_count, dtype=np.float64)
    ends = np.empty(piece_count, dtype=np.float64)
    h_starts = np.empty(piece_count, dtype=np.float64)
    slopes = np.empty(piece_count, dtype=np.float64)

    starts[0] = unique_knots[0]
    ends[0] = unique_knots[0]
    h_starts[0] = 0.0
    slopes[0] = -alpha

    h = 0.0
    for i in range(unique_count - 1):
        start = unique_knots[i]
        end = unique_knots[i + 1]
        midpoint = 0.5 * (start + end)
        coverage = 0.0
        for j in range(interval_count):
            if interval_starts[j] <= midpoint <= interval_ends[j]:
                if growth_rates[j] > coverage:
                    coverage = growth_rates[j]
        slope = coverage - alpha

        piece_idx = i + 1
        starts[piece_idx] = start
        ends[piece_idx] = end
        h_starts[piece_idx] = h
        slopes[piece_idx] = slope
        h += slope * (end - start)

    last_idx = piece_count - 1
    starts[last_idx] = unique_knots[unique_count - 1]
    ends[last_idx] = unique_knots[unique_count - 1]
    h_starts[last_idx] = h
    slopes[last_idx] = -alpha

    return starts, ends, h_starts, slopes


@njit(cache=True)
def _compute_area_piece_arrays_numba(
    starts: np.ndarray,
    ends: np.ndarray,
    h_starts: np.ndarray,
    slopes: np.ndarray,
    min_length: float,
    max_length: float,
    zero_eps: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n = starts.shape[0]
    flat_count = 0
    for i in range(n):
        if ends[i] > starts[i] and abs(slopes[i]) <= 1e-12:
            flat_count += 1
    max_boundary_contributions = 2 * (2 * n - 1)
    max_internal_contributions = n * (n - 1)
    max_flat_contributions = 4 * flat_count * n
    max_contributions = (
        max_boundary_contributions
        + max_internal_contributions
        + max_flat_contributions
    )
    max_events = 2 * max_contributions

    minus_events = np.empty((max_events, 4), dtype=np.float64)
    plus_events = np.empty((max_events, 4), dtype=np.float64)
    minus_count = 0
    plus_count = 0

    plus_count = _add_moving_boundary_events_numba(
        starts, ends, h_starts, slopes, min_length, -1.0,
        False, plus_events, plus_count, zero_eps
    )
    plus_count = _add_moving_boundary_events_numba(
        starts, ends, h_starts, slopes, max_length, 1.0,
        False, plus_events, plus_count, zero_eps
    )
    plus_count = _add_internal_kink_events_numba(
        starts, ends, h_starts, slopes, min_length, max_length,
        False, plus_events, plus_count, zero_eps
    )
    plus_count = _add_flat_piece_events_numba(
        starts, ends, h_starts, slopes, min_length, max_length,
        False, plus_events, plus_count, zero_eps
    )

    minus_count = _add_moving_boundary_events_numba(
        starts, ends, h_starts, slopes, -max_length, 1.0,
        True, minus_events, minus_count, zero_eps
    )
    minus_count = _add_moving_boundary_events_numba(
        starts, ends, h_starts, slopes, -min_length, -1.0,
        True, minus_events, minus_count, zero_eps
    )
    minus_count = _add_internal_kink_events_numba(
        starts, ends, h_starts, slopes, min_length, max_length,
        True, minus_events, minus_count, zero_eps
    )
    minus_count = _add_flat_piece_events_numba(
        starts, ends, h_starts, slopes, min_length, max_length,
        True, minus_events, minus_count, zero_eps
    )

    minus_pieces = _sweep_events_numba(minus_events, minus_count, zero_eps)
    plus_pieces = _sweep_events_numba(plus_events, plus_count, zero_eps)
    minus_intervals = _pieces_to_nonzero_intervals_numba(
        minus_pieces, zero_eps)
    plus_intervals = _pieces_to_nonzero_intervals_numba(plus_pieces, zero_eps)
    combined_intervals = _merge_two_interval_arrays_numba(
        minus_intervals, plus_intervals
    )
    return (
        combined_intervals,
        minus_intervals,
        plus_intervals,
        minus_pieces,
        plus_pieces,
    )


@njit(cache=True)
def _count_area_piece_breakpoint_bound_numba(
    starts: np.ndarray,
    ends: np.ndarray,
    h_starts: np.ndarray,
    slopes: np.ndarray,
    min_length: float,
    max_length: float,
    minus_side: bool,
    zero_eps: float,
) -> int:
    n = starts.shape[0]
    flat_count = 0
    for i in range(n):
        if ends[i] > starts[i] and abs(slopes[i]) <= 1e-12:
            flat_count += 1

    max_boundary_points = 4 * (2 * n - 1)
    max_internal_points = 2 * n * (n - 1)
    max_flat_points = 8 * flat_count * n
    points = np.empty(
        max_boundary_points + max_internal_points + max_flat_points,
        dtype=np.float64,
    )
    point_count = 0

    if minus_side:
        point_count = _add_moving_boundary_breakpoints_numba(
            starts, ends, h_starts, slopes, -max_length, 1.0,
            True, points, point_count, zero_eps
        )
        point_count = _add_moving_boundary_breakpoints_numba(
            starts, ends, h_starts, slopes, -min_length, -1.0,
            True, points, point_count, zero_eps
        )
    else:
        point_count = _add_moving_boundary_breakpoints_numba(
            starts, ends, h_starts, slopes, min_length, -1.0,
            False, points, point_count, zero_eps
        )
        point_count = _add_moving_boundary_breakpoints_numba(
            starts, ends, h_starts, slopes, max_length, 1.0,
            False, points, point_count, zero_eps
        )

    point_count = _add_internal_kink_breakpoints_numba(
        starts, ends, h_starts, slopes, min_length, max_length,
        minus_side, points, point_count, zero_eps
    )
    point_count = _add_flat_piece_breakpoints_numba(
        starts, ends, h_starts, slopes, min_length, max_length,
        minus_side, points, point_count, zero_eps
    )
    if point_count < 2:
        return 0

    order = np.argsort(points[:point_count])
    unique_count = 0
    previous = 0.0
    for i in range(point_count):
        value = points[order[i]]
        if not math.isfinite(value):
            continue
        if unique_count == 0 or abs(value - previous) > 1e-9:
            unique_count += 1
            previous = value
    if unique_count <= 1:
        return 0
    return unique_count - 1


@njit(cache=True)
def _add_breakpoint_pair_numba(
    start: float,
    end: float,
    points: np.ndarray,
    point_count: int,
) -> int:
    if end <= start:
        return point_count
    points[point_count] = start
    point_count += 1
    points[point_count] = end
    point_count += 1
    return point_count


@njit(cache=True)
def _add_active_breakpoints_numba(
    start: float,
    end: float,
    coefficient: float,
    d0: float,
    d1: float,
    points: np.ndarray,
    point_count: int,
    zero_eps: float,
) -> int:
    if end <= start or abs(coefficient) <= zero_eps:
        return point_count

    active_start = start
    active_end = end
    if abs(d1) < 1e-12:
        if d0 <= 0.0:
            return point_count
    else:
        root = -d0 / d1
        if d1 > 0.0:
            active_start = max(start, root)
        else:
            active_end = min(end, root)
        if active_end <= active_start:
            return point_count

    return _add_breakpoint_pair_numba(active_start, active_end, points, point_count)


@njit(cache=True)
def _add_moving_boundary_breakpoints_numba(
    starts: np.ndarray,
    ends: np.ndarray,
    h_starts: np.ndarray,
    slopes: np.ndarray,
    shift: float,
    coefficient_sign: float,
    p_minus_boundary: bool,
    points: np.ndarray,
    point_count: int,
    zero_eps: float,
) -> int:
    n = starts.shape[0]
    p_idx = 0
    boundary_idx = 0
    while p_idx < n and boundary_idx < n:
        p_start, p_end = _extended_domain_numba(starts, ends, p_idx)
        boundary_start, boundary_end = _extended_domain_numba(
            starts, ends, boundary_idx
        )
        boundary_start -= shift
        boundary_end -= shift

        start = max(p_start, boundary_start)
        end = min(p_end, boundary_end)
        if end > start:
            p_slope = slopes[p_idx]
            p_intercept = h_starts[p_idx] - p_slope * starts[p_idx]
            boundary_slope = slopes[boundary_idx]
            if abs(boundary_slope) > 1e-12:
                boundary_intercept = h_starts[boundary_idx] - (
                    boundary_slope * starts[boundary_idx]
                )
                shifted_intercept = boundary_intercept + boundary_slope * shift
                coefficient = coefficient_sign * 0.5 / boundary_slope
                if p_minus_boundary:
                    d0 = p_intercept - shifted_intercept
                    d1 = p_slope - boundary_slope
                else:
                    d0 = shifted_intercept - p_intercept
                    d1 = boundary_slope - p_slope
                point_count = _add_active_breakpoints_numba(
                    start, end, coefficient, d0, d1,
                    points, point_count, zero_eps
                )

        if p_end <= boundary_end:
            p_idx += 1
        else:
            boundary_idx += 1
    return point_count


@njit(cache=True)
def _add_internal_kink_breakpoints_numba(
    starts: np.ndarray,
    ends: np.ndarray,
    h_starts: np.ndarray,
    slopes: np.ndarray,
    min_length: float,
    max_length: float,
    minus_side: bool,
    points: np.ndarray,
    point_count: int,
    zero_eps: float,
) -> int:
    n = starts.shape[0]
    for kink_idx in range(1, n):
        kink = starts[kink_idx]
        level = h_starts[kink_idx]
        slope_left = slopes[kink_idx - 1]
        slope_right = slopes[kink_idx]
        inv_left = 0.0
        inv_right = 0.0
        if abs(slope_left) > 1e-12:
            inv_left = 1.0 / slope_left
        if abs(slope_right) > 1e-12:
            inv_right = 1.0 / slope_right
        if minus_side:
            coefficient = -0.5 * inv_left + 0.5 * inv_right
            p_start = kink + min_length
            p_end = kink + max_length
        else:
            coefficient = 0.5 * inv_left - 0.5 * inv_right
            p_start = kink - max_length
            p_end = kink - min_length
        if abs(coefficient) <= zero_eps:
            continue

        for piece_idx in range(n):
            piece_start, piece_end = _extended_domain_numba(
                starts, ends, piece_idx
            )
            start = max(p_start, piece_start)
            end = min(p_end, piece_end)
            if end <= start:
                continue

            slope = slopes[piece_idx]
            intercept = h_starts[piece_idx] - slope * starts[piece_idx]
            if minus_side:
                d0 = intercept - level
                d1 = slope
            else:
                d0 = level - intercept
                d1 = -slope
            point_count = _add_active_breakpoints_numba(
                start, end, coefficient, d0, d1,
                points, point_count, zero_eps
            )
    return point_count


@njit(cache=True)
def _add_flat_piece_breakpoints_numba(
    starts: np.ndarray,
    ends: np.ndarray,
    h_starts: np.ndarray,
    slopes: np.ndarray,
    min_length: float,
    max_length: float,
    minus_side: bool,
    points: np.ndarray,
    point_count: int,
    zero_eps: float,
) -> int:
    n = starts.shape[0]
    if minus_side:
        offset_a = -max_length
        offset_b = -min_length
    else:
        offset_a = min_length
        offset_b = max_length

    for flat_idx in range(n):
        if ends[flat_idx] <= starts[flat_idx] or abs(slopes[flat_idx]) > 1e-12:
            continue
        flat_start = starts[flat_idx]
        flat_end = ends[flat_idx]
        flat_level = h_starts[flat_idx]
        overlap_start = flat_start - offset_b
        overlap_end = flat_end - offset_a

        for p_idx in range(n):
            p_start, p_end = _extended_domain_numba(starts, ends, p_idx)
            start = max(p_start, overlap_start)
            end = min(p_end, overlap_end)
            if end <= start:
                continue

            p_slope = slopes[p_idx]
            p_intercept = h_starts[p_idx] - p_slope * starts[p_idx]
            if minus_side:
                d0 = p_intercept - flat_level
                d1 = p_slope
            else:
                d0 = flat_level - p_intercept
                d1 = -p_slope

            local_points = np.empty(6, dtype=np.float64)
            local_count = 0
            local_points[local_count] = start
            local_count += 1
            local_points[local_count] = end
            local_count += 1
            lower_switch = flat_start - offset_a
            upper_switch = flat_end - offset_b
            if start < lower_switch < end:
                local_points[local_count] = lower_switch
                local_count += 1
            if start < upper_switch < end:
                local_points[local_count] = upper_switch
                local_count += 1
            if abs(d1) > 1e-12:
                root = -d0 / d1
                if start < root < end:
                    local_points[local_count] = root
                    local_count += 1

            _sort_in_place_numba(local_points, local_count)
            for i in range(local_count - 1):
                sub_start = local_points[i]
                sub_end = local_points[i + 1]
                if sub_end <= sub_start:
                    continue
                mid = 0.5 * (sub_start + sub_end)
                lower = flat_start
                moving_lower = mid + offset_a
                if moving_lower > lower:
                    lower = moving_lower
                upper = flat_end
                moving_upper = mid + offset_b
                if moving_upper < upper:
                    upper = moving_upper
                if upper <= lower:
                    continue
                if d0 + d1 * mid <= 0.0:
                    continue
                point_count = _add_breakpoint_pair_numba(
                    sub_start, sub_end, points, point_count
                )
    return point_count


@njit(cache=True)
def _add_moving_boundary_events_numba(
    starts: np.ndarray,
    ends: np.ndarray,
    h_starts: np.ndarray,
    slopes: np.ndarray,
    shift: float,
    coefficient_sign: float,
    p_minus_boundary: bool,
    events: np.ndarray,
    event_count: int,
    zero_eps: float,
) -> int:
    n = starts.shape[0]
    p_idx = 0
    boundary_idx = 0
    while p_idx < n and boundary_idx < n:
        p_start, p_end = _extended_domain_numba(starts, ends, p_idx)
        boundary_start, boundary_end = _extended_domain_numba(
            starts, ends, boundary_idx
        )
        boundary_start -= shift
        boundary_end -= shift

        start = max(p_start, boundary_start)
        end = min(p_end, boundary_end)
        if end > start:
            p_slope = slopes[p_idx]
            p_intercept = h_starts[p_idx] - p_slope * starts[p_idx]
            boundary_slope = slopes[boundary_idx]
            if abs(boundary_slope) <= 1e-12:
                if p_end <= boundary_end:
                    p_idx += 1
                else:
                    boundary_idx += 1
                continue
            boundary_intercept = h_starts[boundary_idx] - (
                boundary_slope * starts[boundary_idx]
            )
            shifted_intercept = boundary_intercept + boundary_slope * shift
            coefficient = coefficient_sign * 0.5 / boundary_slope
            if p_minus_boundary:
                d0 = p_intercept - shifted_intercept
                d1 = p_slope - boundary_slope
            else:
                d0 = shifted_intercept - p_intercept
                d1 = boundary_slope - p_slope

            event_count = _add_active_events_numba(
                start, end, coefficient, d0, d1, events, event_count, zero_eps
            )

        if p_end <= boundary_end:
            p_idx += 1
        else:
            boundary_idx += 1
    return event_count


@njit(cache=True)
def _add_internal_kink_events_numba(
    starts: np.ndarray,
    ends: np.ndarray,
    h_starts: np.ndarray,
    slopes: np.ndarray,
    min_length: float,
    max_length: float,
    minus_side: bool,
    events: np.ndarray,
    event_count: int,
    zero_eps: float,
) -> int:
    n = starts.shape[0]
    for kink_idx in range(1, n):
        kink = starts[kink_idx]
        level = h_starts[kink_idx]
        slope_left = slopes[kink_idx - 1]
        slope_right = slopes[kink_idx]
        inv_left = 0.0
        inv_right = 0.0
        if abs(slope_left) > 1e-12:
            inv_left = 1.0 / slope_left
        if abs(slope_right) > 1e-12:
            inv_right = 1.0 / slope_right
        if minus_side:
            coefficient = -0.5 * inv_left + 0.5 * inv_right
            p_start = kink + min_length
            p_end = kink + max_length
        else:
            coefficient = 0.5 * inv_left - 0.5 * inv_right
            p_start = kink - max_length
            p_end = kink - min_length
        if abs(coefficient) <= zero_eps:
            continue

        for piece_idx in range(n):
            piece_start, piece_end = _extended_domain_numba(
                starts, ends, piece_idx
            )
            start = max(p_start, piece_start)
            end = min(p_end, piece_end)
            if end <= start:
                continue

            slope = slopes[piece_idx]
            intercept = h_starts[piece_idx] - slope * starts[piece_idx]
            if minus_side:
                d0 = intercept - level
                d1 = slope
            else:
                d0 = level - intercept
                d1 = -slope

            event_count = _add_active_events_numba(
                start, end, coefficient, d0, d1, events, event_count, zero_eps
            )
    return event_count


@njit(cache=True)
def _add_flat_piece_events_numba(
    starts: np.ndarray,
    ends: np.ndarray,
    h_starts: np.ndarray,
    slopes: np.ndarray,
    min_length: float,
    max_length: float,
    minus_side: bool,
    events: np.ndarray,
    event_count: int,
    zero_eps: float,
) -> int:
    n = starts.shape[0]
    if minus_side:
        offset_a = -max_length
        offset_b = -min_length
    else:
        offset_a = min_length
        offset_b = max_length

    for flat_idx in range(n):
        if ends[flat_idx] <= starts[flat_idx] or abs(slopes[flat_idx]) > 1e-12:
            continue
        flat_start = starts[flat_idx]
        flat_end = ends[flat_idx]
        flat_level = h_starts[flat_idx]
        overlap_start = flat_start - offset_b
        overlap_end = flat_end - offset_a

        for p_idx in range(n):
            p_start, p_end = _extended_domain_numba(starts, ends, p_idx)
            start = max(p_start, overlap_start)
            end = min(p_end, overlap_end)
            if end <= start:
                continue

            p_slope = slopes[p_idx]
            p_intercept = h_starts[p_idx] - p_slope * starts[p_idx]
            if minus_side:
                d0 = p_intercept - flat_level
                d1 = p_slope
            else:
                d0 = flat_level - p_intercept
                d1 = -p_slope

            points = np.empty(6, dtype=np.float64)
            count = 0
            points[count] = start
            count += 1
            points[count] = end
            count += 1
            lower_switch = flat_start - offset_a
            upper_switch = flat_end - offset_b
            if start < lower_switch < end:
                points[count] = lower_switch
                count += 1
            if start < upper_switch < end:
                points[count] = upper_switch
                count += 1
            if abs(d1) > 1e-12:
                root = -d0 / d1
                if start < root < end:
                    points[count] = root
                    count += 1

            _sort_in_place_numba(points, count)
            for i in range(count - 1):
                sub_start = points[i]
                sub_end = points[i + 1]
                if sub_end <= sub_start:
                    continue
                mid = 0.5 * (sub_start + sub_end)
                lower = flat_start
                lower_l0 = flat_start
                lower_l1 = 0.0
                moving_lower = mid + offset_a
                if moving_lower > lower:
                    lower_l0 = offset_a
                    lower_l1 = 1.0
                    lower = moving_lower

                upper = flat_end
                upper_l0 = flat_end
                upper_l1 = 0.0
                moving_upper = mid + offset_b
                if moving_upper < upper:
                    upper_l0 = offset_b
                    upper_l1 = 1.0
                    upper = moving_upper

                if upper <= lower:
                    continue
                d_mid = d0 + d1 * mid
                if d_mid <= 0.0:
                    continue

                length0 = upper_l0 - lower_l0
                length1 = upper_l1 - lower_l1
                c0 = length0 * d0
                c1 = length0 * d1 + length1 * d0
                c2 = length1 * d1
                if max(abs(c0), abs(c1), abs(c2)) <= zero_eps:
                    continue

                events[event_count, 0] = sub_start
                events[event_count, 1] = c0
                events[event_count, 2] = c1
                events[event_count, 3] = c2
                event_count += 1
                events[event_count, 0] = sub_end
                events[event_count, 1] = -c0
                events[event_count, 2] = -c1
                events[event_count, 3] = -c2
                event_count += 1
    return event_count


@njit(cache=True)
def _sort_in_place_numba(values: np.ndarray, count: int) -> None:
    for i in range(1, count):
        value = values[i]
        j = i - 1
        while j >= 0 and values[j] > value:
            values[j + 1] = values[j]
            j -= 1
        values[j + 1] = value


@njit(cache=True)
def _add_active_events_numba(
    start: float,
    end: float,
    coefficient: float,
    d0: float,
    d1: float,
    events: np.ndarray,
    event_count: int,
    zero_eps: float,
) -> int:
    if end <= start:
        return event_count

    active_start = start
    active_end = end
    if abs(d1) < 1e-12:
        if d0 <= 0.0:
            return event_count
    else:
        root = -d0 / d1
        if d1 > 0.0:
            active_start = max(start, root)
        else:
            active_end = min(end, root)
        if active_end <= active_start:
            return event_count

    c0 = coefficient * d0 * d0
    c1 = 2.0 * coefficient * d0 * d1
    c2 = coefficient * d1 * d1
    if max(abs(c0), abs(c1), abs(c2)) <= zero_eps:
        return event_count

    events[event_count, 0] = active_start
    events[event_count, 1] = c0
    events[event_count, 2] = c1
    events[event_count, 3] = c2
    event_count += 1
    events[event_count, 0] = active_end
    events[event_count, 1] = -c0
    events[event_count, 2] = -c1
    events[event_count, 3] = -c2
    event_count += 1
    return event_count


@njit(cache=True)
def _sweep_events_numba(
    events: np.ndarray,
    event_count: int,
    zero_eps: float,
) -> np.ndarray:
    if event_count == 0:
        return np.empty((0, 5), dtype=np.float64)

    order = np.argsort(events[:event_count, 0])
    pieces = np.empty((event_count, 5), dtype=np.float64)
    piece_count = 0
    c0 = 0.0
    c1 = 0.0
    c2 = 0.0
    previous_x = events[order[0], 0]
    i = 0
    while i < event_count:
        idx = order[i]
        x = events[idx, 0]
        if x > previous_x and max(abs(c0), abs(c1), abs(c2)) > zero_eps:
            pieces[piece_count, 0] = previous_x
            pieces[piece_count, 1] = x
            pieces[piece_count, 2] = c0
            pieces[piece_count, 3] = c1
            pieces[piece_count, 4] = c2
            piece_count += 1

        while i < event_count:
            idx = order[i]
            if abs(events[idx, 0] - x) > 1e-9:
                break
            c0 += events[idx, 1]
            c1 += events[idx, 2]
            c2 += events[idx, 3]
            i += 1
        previous_x = x

    return pieces[:piece_count]


@njit(cache=True)
def _pieces_to_nonzero_intervals_numba(
    pieces: np.ndarray,
    zero_eps: float,
) -> np.ndarray:
    interval_count = 0
    intervals = np.empty((pieces.shape[0], 2), dtype=np.float64)
    for i in range(pieces.shape[0]):
        start = pieces[i, 0]
        end = pieces[i, 1]
        c0 = pieces[i, 2]
        c1 = pieces[i, 3]
        c2 = pieces[i, 4]
        if end <= start:
            continue

        mid = 0.5 * (start + end)
        start_value = c0 + c1 * start + c2 * start * start
        mid_value = c0 + c1 * mid + c2 * mid * mid
        end_value = c0 + c1 * end + c2 * end * end
        if max(start_value, mid_value, end_value) <= zero_eps:
            continue

        if interval_count > 0 and start <= intervals[interval_count - 1, 1] + 1e-9:
            if end > intervals[interval_count - 1, 1]:
                intervals[interval_count - 1, 1] = end
        else:
            intervals[interval_count, 0] = start
            intervals[interval_count, 1] = end
            interval_count += 1

    return intervals[:interval_count]


@njit(cache=True)
def _merge_two_interval_arrays_numba(
    left: np.ndarray,
    right: np.ndarray,
) -> np.ndarray:
    merged = np.empty((left.shape[0] + right.shape[0], 2), dtype=np.float64)
    merged_count = 0
    left_idx = 0
    right_idx = 0

    while left_idx < left.shape[0] or right_idx < right.shape[0]:
        if right_idx >= right.shape[0] or (
            left_idx < left.shape[0] and left[left_idx,
                                              0] <= right[right_idx, 0]
        ):
            start = left[left_idx, 0]
            end = left[left_idx, 1]
            left_idx += 1
        else:
            start = right[right_idx, 0]
            end = right[right_idx, 1]
            right_idx += 1

        if merged_count > 0 and start <= merged[merged_count - 1, 1] + 1e-9:
            if end > merged[merged_count - 1, 1]:
                merged[merged_count - 1, 1] = end
        else:
            merged[merged_count, 0] = start
            merged[merged_count, 1] = end
            merged_count += 1

    return merged[:merged_count]


@njit(cache=True)
def _extended_domain_numba(
    starts: np.ndarray,
    ends: np.ndarray,
    idx: int,
) -> tuple[float, float]:
    if idx == 0:
        return -np.inf, ends[idx]
    if idx == starts.shape[0] - 1:
        return starts[idx], np.inf
    return starts[idx], ends[idx]
