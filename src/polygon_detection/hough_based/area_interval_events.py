"""
One-pass ordered-event plus/minus area, sampled into packed nonzero t-bin runs.

This module is meant to be called from other Numba-compiled code. There are no
Python dataclasses and no object-style returns. The caller owns all scratch and
output arrays; functions fill those arrays and return counts.

For each rho row and each side, the packed output is:

    rho[run_count]
    t_offsets[run_count]
    t_starts[run_count]
    t_ends[run_count]
    t_values[value_count]

Each run is half-open in t: [t_starts[i], t_ends[i]). Values are sampled at bin
centers. For a coordinate t known to lie inside a run:

    local_idx = int(floor((t - t_starts[i]) / t_bin_size))
    value = t_values[t_offsets[i] + local_idx]

The H pieces are assumed to be sorted and piecewise-linear:

    H(t) = h_starts[i] + slopes[i] * (t - starts[i]) on [starts[i], ends[i])

The first and last pieces are treated as extended to -inf and +inf, matching the
previous no-flat event formulation. Event intervals are clipped to the finite
sampling domain [t_min, t_max], so the internally stored event deltas are local
(value, first derivative, second derivative) deltas at finite event positions.

Computed functions:

    plus(p)  = integral_{q in [p + min_length, p + max_length]}
               max(H(q) - H(p), 0) dq

    minus(p) = integral_{q in [p - max_length, p - min_length]}
               max(H(p) - H(q), 0) dq

Main entry points:

    build_area_plus_minus_events_no_flat_onepass_sorted_scratch(...)
    compute_area_plus_minus_sampled_no_flat_append_onepass_scratch(...)
    compute_area_plus_minus_sampled_no_flat_onepass_scratch(...)
"""

import numpy as np
from numba import njit


@njit(cache=True, inline="always")
def max_area_event_capacity_no_flat(h_piece_capacity: int) -> int:
    """Conservative per-side event capacity for the no-flat formulation."""
    n = h_piece_capacity
    if n < 1:
        n = 1
    max_boundary_contributions = 2 * (2 * n - 1)
    max_internal_contributions = n * (n - 1)
    max_contributions = max_boundary_contributions + max_internal_contributions
    return 2 * max_contributions


@njit(cache=True, inline="always")
def max_sample_bin_capacity(t_min: float, t_max: float, t_bin_size: float) -> int:
    if t_max <= t_min or t_bin_size <= 0.0:
        return 0
    return int(np.ceil((t_max - t_min) / t_bin_size))


@njit(cache=True, inline="always")
def _extended_domain_piece(starts: np.ndarray, ends: np.ndarray, piece_count: int, idx: int):
    if idx == 0:
        return -np.inf, ends[idx]
    if idx == piece_count - 1:
        return starts[idx], np.inf
    return starts[idx], ends[idx]


@njit(cache=True, inline="always")
def _ceil_to_int(x: float) -> int:
    return int(np.ceil(x))


@njit(cache=True)
def _insert_local_event_sorted_scratch(
    x: float,
    dv: float,
    ds: float,
    dk: float,
    event_x: np.ndarray,
    event_dv: np.ndarray,
    event_ds: np.ndarray,
    event_dk: np.ndarray,
    event_count: int,
) -> int:
    """Insert one local event into arrays sorted by event_x.

    The event deltas are local at x:
        value      += dv
        derivative += ds
        curvature  += dk
    after the sweep state has been advanced to x.
    """
    if event_count >= event_x.shape[0]:
        raise ValueError("event capacity exceeded")

    i = event_count
    while i > 0 and event_x[i - 1] > x:
        event_x[i] = event_x[i - 1]
        event_dv[i] = event_dv[i - 1]
        event_ds[i] = event_ds[i - 1]
        event_dk[i] = event_dk[i - 1]
        i -= 1

    event_x[i] = x
    event_dv[i] = dv
    event_ds[i] = ds
    event_dk[i] = dk
    return event_count + 1


@njit(cache=True)
def _add_local_event_pair_from_global_quadratic_sorted_scratch(
    start: float,
    end: float,
    c0: float,
    c1: float,
    c2: float,
    event_x: np.ndarray,
    event_dv: np.ndarray,
    event_ds: np.ndarray,
    event_dk: np.ndarray,
    event_count: int,
) -> int:
    """Add +Q on [start,end) and -Q at end, stored as local event deltas."""
    if end <= start:
        return event_count

    start_value = c0 + c1 * start + c2 * start * start
    start_slope = c1 + 2.0 * c2 * start
    curvature = 2.0 * c2

    end_value = c0 + c1 * end + c2 * end * end
    end_slope = c1 + 2.0 * c2 * end

    event_count = _insert_local_event_sorted_scratch(
        start,
        start_value,
        start_slope,
        curvature,
        event_x,
        event_dv,
        event_ds,
        event_dk,
        event_count,
    )
    event_count = _insert_local_event_sorted_scratch(
        end,
        -end_value,
        -end_slope,
        -curvature,
        event_x,
        event_dv,
        event_ds,
        event_dk,
        event_count,
    )
    return event_count


@njit(cache=True)
def _add_active_quadratic_events_sorted_scratch(
    start: float,
    end: float,
    coefficient: float,
    d0: float,
    d1: float,
    clip_start: float,
    clip_end: float,
    event_x: np.ndarray,
    event_dv: np.ndarray,
    event_ds: np.ndarray,
    event_dk: np.ndarray,
    event_count: int,
    zero_eps: float,
) -> int:
    """Add coefficient * (d0 + d1*p)^2 where d0+d1*p > 0, clipped finite."""
    if end <= start or abs(coefficient) <= zero_eps:
        return event_count

    active_start = start
    active_end = end

    if abs(d1) < 1e-12:
        if d0 <= 0.0:
            return event_count
    else:
        root = -d0 / d1
        if d1 > 0.0:
            if root > active_start:
                active_start = root
        else:
            if root < active_end:
                active_end = root

        if active_end <= active_start:
            return event_count

    if active_start < clip_start:
        active_start = clip_start
    if active_end > clip_end:
        active_end = clip_end
    if active_end <= active_start:
        return event_count

    c0 = coefficient * d0 * d0
    c1 = coefficient * 2.0 * d0 * d1
    c2 = coefficient * d1 * d1

    if max(abs(c0), abs(c1), abs(c2)) <= zero_eps:
        return event_count

    return _add_local_event_pair_from_global_quadratic_sorted_scratch(
        active_start,
        active_end,
        c0,
        c1,
        c2,
        event_x,
        event_dv,
        event_ds,
        event_dk,
        event_count,
    )


@njit(cache=True)
def _add_moving_boundary_events_for_p_piece_no_flat_onepass_sorted_scratch(
    starts: np.ndarray,
    ends: np.ndarray,
    h_starts: np.ndarray,
    slopes: np.ndarray,
    piece_count: int,
    p_idx: int,
    boundary_idx: int,
    shift: float,
    coefficient_sign: float,
    p_minus_boundary: bool,
    clip_start: float,
    clip_end: float,
    event_x: np.ndarray,
    event_dv: np.ndarray,
    event_ds: np.ndarray,
    event_dk: np.ndarray,
    event_count: int,
    zero_eps: float,
):
    """Generate one shifted-boundary stream for a single p piece.

    q = p + shift. The boundary_idx cursor is monotone across p pieces and is
    returned updated. This is the primitive that lets the public builder do one
    outer pass over H pieces while maintaining four shifted-boundary cursors.
    """
    p_start_raw, p_end_raw = _extended_domain_piece(
        starts, ends, piece_count, p_idx)

    p_start = p_start_raw
    p_end = p_end_raw
    if p_start < clip_start:
        p_start = clip_start
    if p_end > clip_end:
        p_end = clip_end

    if p_end <= p_start:
        return boundary_idx, event_count

    while boundary_idx < piece_count:
        boundary_start, boundary_end = _extended_domain_piece(
            starts, ends, piece_count, boundary_idx)
        boundary_start -= shift
        boundary_end -= shift
        if boundary_end > p_start:
            break
        boundary_idx += 1

    q_idx = boundary_idx

    p_slope = slopes[p_idx]
    p_intercept = h_starts[p_idx] - p_slope * starts[p_idx]

    while q_idx < piece_count:
        boundary_start, boundary_end = _extended_domain_piece(
            starts, ends, piece_count, q_idx)
        boundary_start -= shift
        boundary_end -= shift

        if boundary_start >= p_end:
            break

        start = p_start
        if boundary_start > start:
            start = boundary_start

        end = p_end
        if boundary_end < end:
            end = boundary_end

        if end > start:
            boundary_slope = slopes[q_idx]
            if abs(boundary_slope) > 1e-12:
                boundary_intercept = h_starts[q_idx] - \
                    boundary_slope * starts[q_idx]
                shifted_intercept = boundary_intercept + boundary_slope * shift
                coefficient = coefficient_sign * 0.5 / boundary_slope

                if p_minus_boundary:
                    d0 = p_intercept - shifted_intercept
                    d1 = p_slope - boundary_slope
                else:
                    d0 = shifted_intercept - p_intercept
                    d1 = boundary_slope - p_slope

                event_count = _add_active_quadratic_events_sorted_scratch(
                    start,
                    end,
                    coefficient,
                    d0,
                    d1,
                    clip_start,
                    clip_end,
                    event_x,
                    event_dv,
                    event_ds,
                    event_dk,
                    event_count,
                    zero_eps,
                )

        if boundary_end <= p_end:
            q_idx += 1
        else:
            break

    return q_idx, event_count


@njit(cache=True)
def _advance_first_piece_overlapping_range_no_flat(
    starts: np.ndarray,
    ends: np.ndarray,
    piece_count: int,
    cursor: int,
    range_start: float,
) -> int:
    idx = cursor
    while idx < piece_count:
        _, piece_end = _extended_domain_piece(starts, ends, piece_count, idx)
        if piece_end > range_start:
            return idx
        idx += 1
    return piece_count


@njit(cache=True)
def _add_internal_kink_events_for_one_kink_plus_minus_no_flat_sorted_scratch(
    starts: np.ndarray,
    ends: np.ndarray,
    h_starts: np.ndarray,
    slopes: np.ndarray,
    piece_count: int,
    kink_idx: int,
    min_length: float,
    max_length: float,
    clip_start: float,
    clip_end: float,
    plus_piece_cursor: int,
    minus_piece_cursor: int,
    plus_event_x: np.ndarray,
    plus_event_dv: np.ndarray,
    plus_event_ds: np.ndarray,
    plus_event_dk: np.ndarray,
    plus_event_count: int,
    minus_event_x: np.ndarray,
    minus_event_dv: np.ndarray,
    minus_event_ds: np.ndarray,
    minus_event_dk: np.ndarray,
    minus_event_count: int,
    zero_eps: float,
):
    """Generate plus and minus kink events for one kink.

    The piece cursors are monotone because kink ranges move monotonically as
    kink_idx increases.
    """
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

    plus_coefficient = 0.5 * inv_left - 0.5 * inv_right
    minus_coefficient = -0.5 * inv_left + 0.5 * inv_right

    # plus(p): kink at q=k affects p in [k-max_length, k-min_length]
    plus_p_start = kink - max_length
    plus_p_end = kink - min_length

    # minus(p): kink at q=k affects p in [k+min_length, k+max_length]
    minus_p_start = kink + min_length
    minus_p_end = kink + max_length

    plus_scan_start = plus_p_start
    plus_scan_end = plus_p_end
    if plus_scan_start < clip_start:
        plus_scan_start = clip_start
    if plus_scan_end > clip_end:
        plus_scan_end = clip_end

    if plus_scan_end > plus_scan_start and abs(plus_coefficient) > zero_eps:
        plus_piece_cursor = _advance_first_piece_overlapping_range_no_flat(
            starts, ends, piece_count, plus_piece_cursor, plus_scan_start
        )
        piece_idx = plus_piece_cursor
        while piece_idx < piece_count:
            piece_start, piece_end = _extended_domain_piece(
                starts, ends, piece_count, piece_idx)
            if piece_start >= plus_scan_end:
                break

            start = plus_scan_start
            if piece_start > start:
                start = piece_start
            end = plus_scan_end
            if piece_end < end:
                end = piece_end

            if end > start:
                slope = slopes[piece_idx]
                intercept = h_starts[piece_idx] - slope * starts[piece_idx]

                # plus kink term: max(level - H(p), 0)
                d0 = level - intercept
                d1 = -slope

                plus_event_count = _add_active_quadratic_events_sorted_scratch(
                    start,
                    end,
                    plus_coefficient,
                    d0,
                    d1,
                    clip_start,
                    clip_end,
                    plus_event_x,
                    plus_event_dv,
                    plus_event_ds,
                    plus_event_dk,
                    plus_event_count,
                    zero_eps,
                )

            piece_idx += 1

    minus_scan_start = minus_p_start
    minus_scan_end = minus_p_end
    if minus_scan_start < clip_start:
        minus_scan_start = clip_start
    if minus_scan_end > clip_end:
        minus_scan_end = clip_end

    if minus_scan_end > minus_scan_start and abs(minus_coefficient) > zero_eps:
        minus_piece_cursor = _advance_first_piece_overlapping_range_no_flat(
            starts, ends, piece_count, minus_piece_cursor, minus_scan_start
        )
        piece_idx = minus_piece_cursor
        while piece_idx < piece_count:
            piece_start, piece_end = _extended_domain_piece(
                starts, ends, piece_count, piece_idx)
            if piece_start >= minus_scan_end:
                break

            start = minus_scan_start
            if piece_start > start:
                start = piece_start
            end = minus_scan_end
            if piece_end < end:
                end = piece_end

            if end > start:
                slope = slopes[piece_idx]
                intercept = h_starts[piece_idx] - slope * starts[piece_idx]

                # minus kink term: max(H(p) - level, 0)
                d0 = intercept - level
                d1 = slope

                minus_event_count = _add_active_quadratic_events_sorted_scratch(
                    start,
                    end,
                    minus_coefficient,
                    d0,
                    d1,
                    clip_start,
                    clip_end,
                    minus_event_x,
                    minus_event_dv,
                    minus_event_ds,
                    minus_event_dk,
                    minus_event_count,
                    zero_eps,
                )

            piece_idx += 1

    return plus_piece_cursor, minus_piece_cursor, plus_event_count, minus_event_count


@njit(cache=True)
def build_area_plus_minus_events_no_flat_onepass_sorted_scratch(
    starts: np.ndarray,
    ends: np.ndarray,
    h_starts: np.ndarray,
    slopes: np.ndarray,
    piece_count: int,
    min_length: float,
    max_length: float,
    clip_start: float,
    clip_end: float,
    plus_event_x: np.ndarray,
    plus_event_dv: np.ndarray,
    plus_event_ds: np.ndarray,
    plus_event_dk: np.ndarray,
    minus_event_x: np.ndarray,
    minus_event_dv: np.ndarray,
    minus_event_ds: np.ndarray,
    minus_event_dk: np.ndarray,
    zero_eps: float,
):
    """Fill plus/minus event arrays in one outer pass over H pieces.

    Internally this maintains four monotone shifted-boundary cursors:
        plus min:   q = p + min_length, sign -1
        plus max:   q = p + max_length, sign +1
        minus max:  q = p - max_length, sign +1
        minus min:  q = p - min_length, sign -1

    Kink events are generated in the same outer pass when kink_idx == p_idx.
    Event arrays are kept sorted online by insertion, so no final sort is used.

    Returns:
        plus_event_count, minus_event_count
    """
    plus_event_count = 0
    minus_event_count = 0

    plus_min_boundary_idx = 0
    plus_max_boundary_idx = 0
    minus_max_boundary_idx = 0
    minus_min_boundary_idx = 0

    plus_kink_piece_cursor = 0
    minus_kink_piece_cursor = 0

    for p_idx in range(piece_count):
        plus_min_boundary_idx, plus_event_count = _add_moving_boundary_events_for_p_piece_no_flat_onepass_sorted_scratch(
            starts,
            ends,
            h_starts,
            slopes,
            piece_count,
            p_idx,
            plus_min_boundary_idx,
            min_length,
            -1.0,
            False,
            clip_start,
            clip_end,
            plus_event_x,
            plus_event_dv,
            plus_event_ds,
            plus_event_dk,
            plus_event_count,
            zero_eps,
        )

        plus_max_boundary_idx, plus_event_count = _add_moving_boundary_events_for_p_piece_no_flat_onepass_sorted_scratch(
            starts,
            ends,
            h_starts,
            slopes,
            piece_count,
            p_idx,
            plus_max_boundary_idx,
            max_length,
            1.0,
            False,
            clip_start,
            clip_end,
            plus_event_x,
            plus_event_dv,
            plus_event_ds,
            plus_event_dk,
            plus_event_count,
            zero_eps,
        )

        minus_max_boundary_idx, minus_event_count = _add_moving_boundary_events_for_p_piece_no_flat_onepass_sorted_scratch(
            starts,
            ends,
            h_starts,
            slopes,
            piece_count,
            p_idx,
            minus_max_boundary_idx,
            -max_length,
            1.0,
            True,
            clip_start,
            clip_end,
            minus_event_x,
            minus_event_dv,
            minus_event_ds,
            minus_event_dk,
            minus_event_count,
            zero_eps,
        )

        minus_min_boundary_idx, minus_event_count = _add_moving_boundary_events_for_p_piece_no_flat_onepass_sorted_scratch(
            starts,
            ends,
            h_starts,
            slopes,
            piece_count,
            p_idx,
            minus_min_boundary_idx,
            -min_length,
            -1.0,
            True,
            clip_start,
            clip_end,
            minus_event_x,
            minus_event_dv,
            minus_event_ds,
            minus_event_dk,
            minus_event_count,
            zero_eps,
        )

        if p_idx > 0:
            (
                plus_kink_piece_cursor,
                minus_kink_piece_cursor,
                plus_event_count,
                minus_event_count,
            ) = _add_internal_kink_events_for_one_kink_plus_minus_no_flat_sorted_scratch(
                starts,
                ends,
                h_starts,
                slopes,
                piece_count,
                p_idx,
                min_length,
                max_length,
                clip_start,
                clip_end,
                plus_kink_piece_cursor,
                minus_kink_piece_cursor,
                plus_event_x,
                plus_event_dv,
                plus_event_ds,
                plus_event_dk,
                plus_event_count,
                minus_event_x,
                minus_event_dv,
                minus_event_ds,
                minus_event_dk,
                minus_event_count,
                zero_eps,
            )

    return plus_event_count, minus_event_count


@njit(cache=True)
def _append_positive_sample_to_runs_scratch(
    rho_value: float,
    bin_idx: int,
    value: float,
    t_min: float,
    t_bin_size: float,
    out_rho: np.ndarray,
    out_t_offsets: np.ndarray,
    out_t_starts: np.ndarray,
    out_t_ends: np.ndarray,
    out_t_values: np.ndarray,
    run_count: int,
    value_count: int,
    same_x_eps: float,
):
    if value_count >= out_t_values.shape[0]:
        raise ValueError("t value capacity exceeded")

    bin_start = t_min + bin_idx * t_bin_size
    bin_end = bin_start + t_bin_size

    if (
        run_count > 0
        and abs(out_rho[run_count - 1] - rho_value) <= same_x_eps
        and abs(out_t_ends[run_count - 1] - bin_start) <= same_x_eps
    ):
        out_t_ends[run_count - 1] = bin_end
    else:
        if run_count >= out_rho.shape[0]:
            raise ValueError("run capacity exceeded")
        out_rho[run_count] = rho_value
        out_t_offsets[run_count] = value_count
        out_t_starts[run_count] = bin_start
        out_t_ends[run_count] = bin_end
        run_count += 1

    out_t_values[value_count] = value
    value_count += 1
    return run_count, value_count


@njit(cache=True)
def _sample_local_quadratic_interval_to_runs_scratch(
    a: float,
    b: float,
    value_at_a: float,
    slope_at_a: float,
    curvature: float,
    rho_value: float,
    t_min: float,
    t_max: float,
    t_bin_size: float,
    out_rho: np.ndarray,
    out_t_offsets: np.ndarray,
    out_t_starts: np.ndarray,
    out_t_ends: np.ndarray,
    out_t_values: np.ndarray,
    run_count: int,
    value_count: int,
    value_eps: float,
    same_x_eps: float,
):
    if b <= a + same_x_eps:
        return run_count, value_count
    if b <= t_min or a >= t_max:
        return run_count, value_count

    total_bins = max_sample_bin_capacity(t_min, t_max, t_bin_size)
    if total_bins <= 0:
        return run_count, value_count

    start_clip = a
    if start_clip < t_min:
        start_clip = t_min
    end_clip = b
    if end_clip > t_max:
        end_clip = t_max

    first_idx = _ceil_to_int(
        (start_clip - t_min - 0.5 * t_bin_size) / t_bin_size)
    last_exclusive = _ceil_to_int(
        (end_clip - t_min - 0.5 * t_bin_size) / t_bin_size)

    if first_idx < 0:
        first_idx = 0
    if last_exclusive > total_bins:
        last_exclusive = total_bins

    for bin_idx in range(first_idx, last_exclusive):
        t = t_min + (bin_idx + 0.5) * t_bin_size
        if t < a - same_x_eps or t >= b - same_x_eps:
            continue
        if t < t_min or t >= t_max:
            continue

        dx = t - a
        value = value_at_a + slope_at_a * dx + 0.5 * curvature * dx * dx

        if value > value_eps:
            run_count, value_count = _append_positive_sample_to_runs_scratch(
                rho_value,
                bin_idx,
                value,
                t_min,
                t_bin_size,
                out_rho,
                out_t_offsets,
                out_t_starts,
                out_t_ends,
                out_t_values,
                run_count,
                value_count,
                same_x_eps,
            )

    return run_count, value_count


@njit(cache=True)
def sweep_sorted_local_area_events_to_sampled_runs_scratch(
    event_x: np.ndarray,
    event_dv: np.ndarray,
    event_ds: np.ndarray,
    event_dk: np.ndarray,
    event_count: int,
    rho_value: float,
    t_min: float,
    t_max: float,
    t_bin_size: float,
    out_rho: np.ndarray,
    out_t_offsets: np.ndarray,
    out_t_starts: np.ndarray,
    out_t_ends: np.ndarray,
    out_t_values: np.ndarray,
    initial_run_count: int,
    initial_value_count: int,
    value_eps: float,
    same_x_eps: float,
):
    """Sweep sorted local events and append positive sampled bins to packed arrays."""
    if event_count <= 0:
        return initial_run_count, initial_value_count

    run_count = initial_run_count
    value_count = initial_value_count

    value = 0.0
    slope = 0.0
    curvature = 0.0

    previous_x = event_x[0]
    i = 0

    while i < event_count:
        x = event_x[i]

        if x > previous_x + same_x_eps:
            if max(abs(value), abs(slope), abs(curvature)) > value_eps:
                run_count, value_count = _sample_local_quadratic_interval_to_runs_scratch(
                    previous_x,
                    x,
                    value,
                    slope,
                    curvature,
                    rho_value,
                    t_min,
                    t_max,
                    t_bin_size,
                    out_rho,
                    out_t_offsets,
                    out_t_starts,
                    out_t_ends,
                    out_t_values,
                    run_count,
                    value_count,
                    value_eps,
                    same_x_eps,
                )

            dx = x - previous_x
            value = value + slope * dx + 0.5 * curvature * dx * dx
            slope = slope + curvature * dx
            previous_x = x

        # Apply all events at approximately the same x. The deltas are local at x.
        while i < event_count:
            if abs(event_x[i] - x) > same_x_eps:
                break
            value += event_dv[i]
            slope += event_ds[i]
            curvature += event_dk[i]
            i += 1

        previous_x = x

    return run_count, value_count


@njit(cache=True)
def compute_area_plus_minus(
    starts: np.ndarray,
    ends: np.ndarray,
    h_starts: np.ndarray,
    slopes: np.ndarray,
    piece_count: int,
    rho_value: float,
    min_length: float,
    max_length: float,
    t_min: float,
    t_max: float,
    t_bin_size: float,
    plus_event_x: np.ndarray,
    plus_event_dv: np.ndarray,
    plus_event_ds: np.ndarray,
    plus_event_dk: np.ndarray,
    minus_event_x: np.ndarray,
    minus_event_dv: np.ndarray,
    minus_event_ds: np.ndarray,
    minus_event_dk: np.ndarray,
    plus_rho: np.ndarray,
    plus_t_offsets: np.ndarray,
    plus_t_starts: np.ndarray,
    plus_t_ends: np.ndarray,
    plus_t_values: np.ndarray,
    minus_rho: np.ndarray,
    minus_t_offsets: np.ndarray,
    minus_t_starts: np.ndarray,
    minus_t_ends: np.ndarray,
    minus_t_values: np.ndarray,
    value_eps: float,
    zero_eps: float,
    same_x_eps: float,
):
    """Build plus/minus events in one H pass, then sample both sides.

    Returns:
        plus_event_count,
        plus_run_count,
        plus_value_count,
        minus_event_count,
        minus_run_count,
        minus_value_count
    """
    plus_event_count, minus_event_count = build_area_plus_minus_events_no_flat_onepass_sorted_scratch(
        starts,
        ends,
        h_starts,
        slopes,
        piece_count,
        min_length,
        max_length,
        t_min,
        t_max,
        plus_event_x,
        plus_event_dv,
        plus_event_ds,
        plus_event_dk,
        minus_event_x,
        minus_event_dv,
        minus_event_ds,
        minus_event_dk,
        zero_eps,
    )

    plus_run_count, plus_value_count = sweep_sorted_local_area_events_to_sampled_runs_scratch(
        plus_event_x,
        plus_event_dv,
        plus_event_ds,
        plus_event_dk,
        plus_event_count,
        rho_value,
        t_min,
        t_max,
        t_bin_size,
        plus_rho,
        plus_t_offsets,
        plus_t_starts,
        plus_t_ends,
        plus_t_values,
        0,
        0,
        value_eps,
        same_x_eps,
    )

    minus_run_count, minus_value_count = sweep_sorted_local_area_events_to_sampled_runs_scratch(
        minus_event_x,
        minus_event_dv,
        minus_event_ds,
        minus_event_dk,
        minus_event_count,
        rho_value,
        t_min,
        t_max,
        t_bin_size,
        minus_rho,
        minus_t_offsets,
        minus_t_starts,
        minus_t_ends,
        minus_t_values,
        0,
        0,
        value_eps,
        same_x_eps,
    )

    return (
        plus_event_count,
        plus_run_count,
        plus_value_count,
        minus_event_count,
        minus_run_count,
        minus_value_count,
    )
