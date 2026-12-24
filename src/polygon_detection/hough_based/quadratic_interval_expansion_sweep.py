"""Main periodic theta expansion + rho/t sweep scaffold.

This file connects:

1. periodic theta routing / projected rho-t interval construction,
2. scratch-based potential H(t) construction,
3. plus/minus sampled area-score extraction.

It intentionally does not return projected interval/event arrays. Those are
thread-local scratch and are forgotten after each theta/rho work item.

The active intervals are kept sorted by t-start/t-end during the rho sweep so
the potential function can merge them in one pass. This was benchmarked on
Shadow-ArUco1/images/00001.png and was slightly faster than rebuilding and
sorting t-events per rho bin.

The main function returns diagnostic counts per theta and sampled score rows:

    [theta_idx, rho, t, sqrt(area)]
"""

import numpy as np
from numba import boolean, float32, float64, int16, int32, int64, get_num_threads, get_thread_id, njit, prange, types

from .potential_function import (
    build_potential_scratch,
)
from .area_interval_events import (
    compute_area_plus_minus,
    max_area_event_capacity_no_flat,
    max_sample_bin_capacity,
)
from line_profiler import profile

F32_1D = float32[::1]
F32_2D = float32[:, ::1]
F64_1D = float64[::1]
F64_2D = float64[:, ::1]
I8_1D = types.int8[::1]
I16_1D = int16[::1]
I32_1D = int32[::1]
I64_1D = int64[::1]


@njit(cache=True, inline="always")
def _ceil_div_int(a: int, b: int) -> int:
    return -((-a) // b)


@njit(cache=True, inline="always")
def _round_to_int(x: float) -> int:
    return int(np.floor(x + 0.5))


@njit(cache=True, inline="always")
def _piece_sample_count(start: float, end: float) -> int:
    first_bin = int(np.floor(start))
    end_bin = int(np.ceil(end))
    if end_bin <= first_bin:
        return 0
    return end_bin - first_bin


@njit(cache=True)
def _fill_piece_samples(
    theta_bin: int,
    rho_bin: int,
    piece_start: np.ndarray,
    piece_end: np.ndarray,
    piece_c0: np.ndarray,
    piece_c1: np.ndarray,
    piece_c2: np.ndarray,
    piece_count: int,
    base_idx: int,
    samples: np.ndarray,
) -> None:
    write_idx = base_idx
    for piece_idx in range(piece_count):
        start = piece_start[piece_idx]
        end = piece_end[piece_idx]
        first_bin = int(np.floor(start))
        end_bin = int(np.ceil(end))
        for t_bin in range(first_bin, end_bin):
            t = float(t_bin) + 0.5
            if t < start:
                t = start
            elif t > end:
                t = end
            area = piece_c0[piece_idx] + piece_c1[piece_idx] * \
                t + piece_c2[piece_idx] * t * t
            score = 0.0
            if area > 0.0:
                score = np.sqrt(area)
            samples[write_idx, 0] = theta_bin
            samples[write_idx, 1] = rho_bin
            samples[write_idx, 2] = t_bin
            samples[write_idx, 3] = score
            write_idx += 1


@njit(cache=True)
def _fill_interval_rows(
    theta_bin: int,
    rho_start: float,
    rho_end: float,
    interval_start: np.ndarray,
    interval_end: np.ndarray,
    interval_count: int,
    base_idx: int,
    intervals: np.ndarray,
) -> None:
    for interval_idx in range(interval_count):
        out_idx = base_idx + interval_idx
        intervals[out_idx, 0] = theta_bin
        intervals[out_idx, 1] = rho_start
        intervals[out_idx, 2] = rho_end
        intervals[out_idx, 3] = interval_start[interval_idx]
        intervals[out_idx, 4] = interval_end[interval_idx]


@njit(cache=True)
def _fill_sample_rows_from_runs(
    theta_bin: int,
    t_bin_size: float,
    run_rho: np.ndarray,
    run_t_offsets: np.ndarray,
    run_t_starts: np.ndarray,
    run_t_ends: np.ndarray,
    run_t_values: np.ndarray,
    run_count: int,
    base_idx: int,
    samples: np.ndarray,
) -> None:
    write_idx = base_idx
    for run_idx in range(run_count):
        value_offset = run_t_offsets[run_idx]
        bin_count = int(np.floor(
            (run_t_ends[run_idx] - run_t_starts[run_idx]) / t_bin_size + 0.5
        ))
        for local_idx in range(bin_count):
            area = run_t_values[value_offset + local_idx]
            score = 0.0
            if area > 0.0:
                score = np.sqrt(area)
            samples[write_idx, 0] = theta_bin
            samples[write_idx, 1] = run_rho[run_idx]
            samples[write_idx, 2] = run_t_starts[run_idx] + \
                (local_idx + 0.5) * t_bin_size
            samples[write_idx, 3] = score
            write_idx += 1


@njit(cache=True)
def _copy_run_values(
    run_t_offsets: np.ndarray,
    run_t_values: np.ndarray,
    run_idx: int,
    run_count: int,
    value_count: int,
    value_write_idx: int,
    out_values: np.ndarray,
) -> int:
    value_start = run_t_offsets[run_idx]
    if run_idx + 1 < run_count:
        value_end = run_t_offsets[run_idx + 1]
    else:
        value_end = value_count
    for value_idx in range(value_start, value_end):
        out_values[value_write_idx] = run_t_values[value_idx]
        value_write_idx += 1
    return value_write_idx


@njit(cache=True)
def _append_combined_packed_runs(
    rho_value: float,
    plus_run_t_offsets: np.ndarray,
    plus_run_t_starts: np.ndarray,
    plus_run_t_ends: np.ndarray,
    plus_run_t_values: np.ndarray,
    plus_run_count: int,
    plus_value_count: int,
    minus_run_t_offsets: np.ndarray,
    minus_run_t_starts: np.ndarray,
    minus_run_t_ends: np.ndarray,
    minus_run_t_values: np.ndarray,
    minus_run_count: int,
    minus_value_count: int,
    run_base_idx: int,
    value_base_idx: int,
    out_offsets: np.ndarray,
    out_rhos: np.ndarray,
    out_t0: np.ndarray,
    out_t1: np.ndarray,
    out_dirs: np.ndarray,
    out_values: np.ndarray,
) -> None:
    plus_idx = 0
    minus_idx = 0
    run_write_idx = run_base_idx
    value_write_idx = value_base_idx

    while plus_idx < plus_run_count or minus_idx < minus_run_count:
        take_plus = False
        if minus_idx >= minus_run_count:
            take_plus = True
        elif plus_idx < plus_run_count:
            if plus_run_t_starts[plus_idx] <= minus_run_t_starts[minus_idx]:
                take_plus = True

        out_offsets[run_write_idx] = value_write_idx
        out_rhos[run_write_idx] = rho_value
        if take_plus:
            out_t0[run_write_idx] = plus_run_t_starts[plus_idx]
            out_t1[run_write_idx] = plus_run_t_ends[plus_idx]
            out_dirs[run_write_idx] = 1
            value_write_idx = _copy_run_values(
                plus_run_t_offsets,
                plus_run_t_values,
                plus_idx,
                plus_run_count,
                plus_value_count,
                value_write_idx,
                out_values,
            )
            plus_idx += 1
        else:
            out_t0[run_write_idx] = minus_run_t_starts[minus_idx]
            out_t1[run_write_idx] = minus_run_t_ends[minus_idx]
            out_dirs[run_write_idx] = -1
            value_write_idx = _copy_run_values(
                minus_run_t_offsets,
                minus_run_t_values,
                minus_idx,
                minus_run_count,
                minus_value_count,
                value_write_idx,
                out_values,
            )
            minus_idx += 1
        run_write_idx += 1


@njit(cache=True)
def build_rho_weight_lut(max_half_sub: int) -> np.ndarray:
    """rho_weight_lut[half_sub, d_sub] = softened inverted parabola."""
    lut = np.zeros((max_half_sub + 1, max_half_sub + 1), dtype=np.float32)

    for half in range(max_half_sub + 1):
        denom = half + 1.0
        for d in range(half + 1):
            x = d / denom
            lut[half, d] = 1.0 - x * x

    return lut


@njit(cache=True)
def _sort_rho_events_by_bin(
    event_bin: np.ndarray,
    event_type: np.ndarray,
    event_interval: np.ndarray,
    n: int,
) -> None:
    gap = n // 2
    while gap > 0:
        for i in range(gap, n):
            key_bin = event_bin[i]
            key_type = event_type[i]
            key_interval = event_interval[i]

            j = i
            while j >= gap and event_bin[j - gap] > key_bin:
                event_bin[j] = event_bin[j - gap]
                event_type[j] = event_type[j - gap]
                event_interval[j] = event_interval[j - gap]
                j -= gap

            event_bin[j] = key_bin
            event_type[j] = key_type
            event_interval[j] = key_interval

        gap //= 2


@njit(cache=True)
def _insert_active_interval_sorted_scratch(
    interval_id: int,
    sorted_ids: np.ndarray,
    sorted_pos: np.ndarray,
    active_count: int,
    sort_values: np.ndarray,
) -> int:
    value = sort_values[interval_id]
    pos = active_count
    while pos > 0 and sort_values[sorted_ids[pos - 1]] > value:
        moved_id = sorted_ids[pos - 1]
        sorted_ids[pos] = moved_id
        sorted_pos[moved_id] = pos
        pos -= 1
    sorted_ids[pos] = interval_id
    sorted_pos[interval_id] = pos
    return active_count + 1


@njit(cache=True)
def _remove_active_interval_sorted_scratch(
    interval_id: int,
    sorted_ids: np.ndarray,
    sorted_pos: np.ndarray,
    active_count: int,
) -> int:
    pos = sorted_pos[interval_id]
    if pos < 0:
        return active_count
    next_count = active_count - 1
    for i in range(pos, next_count):
        moved_id = sorted_ids[i + 1]
        sorted_ids[i] = moved_id
        sorted_pos[moved_id] = i
    sorted_pos[interval_id] = -1
    return next_count


@njit(cache=True, parallel=True)
def build_expanded_theta_records(
    theta_offsets: np.ndarray,
    t0_arr: np.ndarray,
    t1_arr: np.ndarray,
    theta_bin_size: float,
    max_angle_bins: int,
    length_switch_px: float,
    band_width_px: float,
):
    """Build periodic target-theta routing records.

    Input theta bins are signless and periodic over [0, pi). For each source
    segment, only target theta bins inside its length-dependent angular radius
    are routed.
    """
    n_theta = theta_offsets.shape[0] - 1
    n_segments = t0_arr.shape[0]

    lengths = np.empty(n_segments, dtype=np.float32)
    tolerance_bins = np.empty(n_segments, dtype=np.int32)
    pair_counts = np.zeros((n_theta, n_theta), dtype=np.int32)

    for src_theta in prange(n_theta):
        src_start = theta_offsets[src_theta]
        src_end = theta_offsets[src_theta + 1]

        for seg_id in range(src_start, src_end):
            length = t1_arr[seg_id] - t0_arr[seg_id]
            lengths[seg_id] = length

            if length <= 0.0:
                tol_bins = 0
            elif length <= length_switch_px:
                tol_bins = max_angle_bins
            else:
                x = band_width_px / length
                if x > 1.0:
                    x = 1.0
                elif x < 0.0:
                    x = 0.0
                tol = np.arcsin(x)
                tol_bins = int(np.floor(tol / theta_bin_size))
                if tol_bins > max_angle_bins:
                    tol_bins = max_angle_bins
                if tol_bins < 0:
                    tol_bins = 0

            tolerance_bins[seg_id] = tol_bins

            for delta_bin in range(-tol_bins, tol_bins + 1):
                dst_theta = src_theta + delta_bin
                while dst_theta < 0:
                    dst_theta += n_theta
                while dst_theta >= n_theta:
                    dst_theta -= n_theta
                pair_counts[src_theta, dst_theta] += 1

    target_counts = np.zeros(n_theta, dtype=np.int32)
    for dst_theta in prange(n_theta):
        s = 0
        for src_theta in range(n_theta):
            s += pair_counts[src_theta, dst_theta]
        target_counts[dst_theta] = s

    target_offsets = np.zeros(n_theta + 1, dtype=np.int32)
    for dst_theta in range(n_theta):
        target_offsets[dst_theta + 1] = target_offsets[dst_theta] + \
            target_counts[dst_theta]

    total = target_offsets[n_theta]

    pair_starts = np.empty((n_theta, n_theta), dtype=np.int32)
    for dst_theta in range(n_theta):
        pos = target_offsets[dst_theta]
        for src_theta in range(n_theta):
            pair_starts[src_theta, dst_theta] = pos
            pos += pair_counts[src_theta, dst_theta]

    pair_cursors = np.empty((n_theta, n_theta), dtype=np.int32)
    for src_theta in range(n_theta):
        for dst_theta in range(n_theta):
            pair_cursors[src_theta,
                         dst_theta] = pair_starts[src_theta, dst_theta]

    expanded_segment_ids = np.empty(total, dtype=np.int32)
    expanded_delta_bins = np.empty(total, dtype=np.int16)
    expanded_seam_signs = np.empty(total, dtype=np.int8)

    for src_theta in prange(n_theta):
        src_start = theta_offsets[src_theta]
        src_end = theta_offsets[src_theta + 1]

        for seg_id in range(src_start, src_end):
            tol_bins = tolerance_bins[seg_id]

            for delta_bin in range(-tol_bins, tol_bins + 1):
                dst_theta = src_theta + delta_bin
                seam_sign = 1
                while dst_theta < 0:
                    dst_theta += n_theta
                    seam_sign = -seam_sign
                while dst_theta >= n_theta:
                    dst_theta -= n_theta
                    seam_sign = -seam_sign

                out_idx = pair_cursors[src_theta, dst_theta]
                pair_cursors[src_theta, dst_theta] = out_idx + 1

                expanded_segment_ids[out_idx] = seg_id
                expanded_delta_bins[out_idx] = delta_bin
                expanded_seam_signs[out_idx] = seam_sign

    return target_offsets, expanded_segment_ids, expanded_delta_bins, expanded_seam_signs, lengths, tolerance_bins


# @profile
@njit(parallel=True)
def _compute_quadratic_area_sweep_pass(
    theta_offsets: np.ndarray,
    rho_bins: np.ndarray,
    t0: np.ndarray,
    t1: np.ndarray,
    quality: np.ndarray,
    expanded_theta_offsets: np.ndarray,
    expanded_segment_ids: np.ndarray,
    expanded_delta_bins: np.ndarray,
    expanded_seam_signs: np.ndarray,
    lengths: np.ndarray,
    tolerance_bins: np.ndarray,
    theta_bin_size: float,
    rho_bin_size: float,
    band_half_width_px: float,
    min_length: float,
    max_length: float,
    alpha: float,
    rho_subdiv: int,
    t_sample_bin_size: float,
    zero_eps: float,
    same_x_eps: float,
    rho_base_offsets: np.ndarray,
    run_base_offsets: np.ndarray,
    value_base_offsets: np.ndarray,
    out_rhos: np.ndarray,
    out_rho_offsets: np.ndarray,
    out_offsets: np.ndarray,
    out_run_rhos: np.ndarray,
    out_t0: np.ndarray,
    out_t1: np.ndarray,
    out_dirs: np.ndarray,
    out_values: np.ndarray,
    fill_outputs: bool,
):
    """Full scratch pipeline with per-theta packed run/value counts."""
    n_theta = theta_offsets.shape[0] - 1

    if rho_subdiv < 1:
        rho_subdiv = 1

    max_angle_bins = 0
    for idx in range(expanded_delta_bins.shape[0]):
        delta = int(expanded_delta_bins[idx])
        if delta < 0:
            delta = -delta
        if delta > max_angle_bins:
            max_angle_bins = delta
    for idx in range(tolerance_bins.shape[0]):
        tol_bin = int(tolerance_bins[idx])
        if tol_bin > max_angle_bins:
            max_angle_bins = tol_bin

    delta_lut_size = 2 * max_angle_bins + 1
    delta_cos_lut = np.empty(delta_lut_size, dtype=np.float32)
    delta_sin_lut = np.empty(delta_lut_size, dtype=np.float32)
    for i in range(delta_lut_size):
        delta = (i - max_angle_bins) * theta_bin_size
        delta_cos_lut[i] = np.cos(delta)
        delta_sin_lut[i] = np.sin(delta)

    delta_angle_weight_lut = np.zeros(
        (max_angle_bins + 1, max_angle_bins + 1), dtype=np.float32)
    for tol_bin in range(max_angle_bins + 1):
        delta_angle_weight_lut[tol_bin, 0] = 1.0
        if tol_bin > 0:
            denom = float(tol_bin) + 1.0
            for delta_bin in range(1, tol_bin + 1):
                x = float(delta_bin) / denom
                delta_angle_weight_lut[tol_bin, delta_bin] = 1.0 - x * x

    max_half_sub = int(np.ceil((band_half_width_px / rho_bin_size) * rho_subdiv)) + (
        (rho_subdiv + 1) // 2
    )
    if max_half_sub < 0:
        max_half_sub = 0
    rho_weight_lut = build_rho_weight_lut(max_half_sub)

    max_records_per_theta = 1
    for theta_bin in range(n_theta):
        c = expanded_theta_offsets[theta_bin + 1] - expanded_theta_offsets[theta_bin]
        if c > max_records_per_theta:
            max_records_per_theta = c

    thread_count = get_num_threads()
    max_t_or_rho_events = 2 * max_records_per_theta
    h_piece_capacity = max_t_or_rho_events + 2

    max_abs_t = 0.0
    max_abs_rho = 0.0
    for seg_idx in range(t0.shape[0]):
        v = t0[seg_idx]
        if v < 0.0:
            v = -v
        if v > max_abs_t:
            max_abs_t = v
        v = t1[seg_idx]
        if v < 0.0:
            v = -v
        if v > max_abs_t:
            max_abs_t = v
        rho_px = float(rho_bins[seg_idx]) * rho_bin_size
        if rho_px < 0.0:
            rho_px = -rho_px
        if rho_px > max_abs_rho:
            max_abs_rho = rho_px

    if t_sample_bin_size <= 0.0:
        t_sample_bin_size = 1.0
    t_sample_bound = max_abs_t + max_abs_rho + max_length + 2.0
    sample_value_capacity = max_sample_bin_capacity(
        -t_sample_bound, t_sample_bound, t_sample_bin_size
    )
    if sample_value_capacity < 1:
        sample_value_capacity = 1

    # This is the mathematically safe O(n^2) area-event capacity.
    area_event_capacity = max_area_event_capacity_no_flat(h_piece_capacity)

    interval_rho_center_sub_scratch = np.empty(
        (thread_count, max_records_per_theta), dtype=np.int32)
    interval_rho_half_sub_scratch = np.empty(
        (thread_count, max_records_per_theta), dtype=np.int32)
    interval_t0_scratch = np.empty(
        (thread_count, max_records_per_theta), dtype=np.float32)
    interval_t1_scratch = np.empty(
        (thread_count, max_records_per_theta), dtype=np.float32)
    interval_quality_scratch = np.empty(
        (thread_count, max_records_per_theta), dtype=np.float32)
    active_start_interval_id_scratch = np.empty(
        (thread_count, max_records_per_theta), dtype=np.int32)
    active_end_interval_id_scratch = np.empty(
        (thread_count, max_records_per_theta), dtype=np.int32)
    active_start_interval_pos_scratch = np.empty(
        (thread_count, max_records_per_theta), dtype=np.int32)
    active_end_interval_pos_scratch = np.empty(
        (thread_count, max_records_per_theta), dtype=np.int32)

    rho_event_bin_scratch = np.empty(
        (thread_count, max_t_or_rho_events), dtype=np.int32)
    rho_event_type_scratch = np.empty(
        (thread_count, max_t_or_rho_events), dtype=np.int8)
    rho_event_interval_scratch = np.empty(
        (thread_count, max_t_or_rho_events), dtype=np.int32)

    h_start_scratch = np.empty(
        (thread_count, h_piece_capacity), dtype=np.float64)
    h_end_scratch = np.empty(
        (thread_count, h_piece_capacity), dtype=np.float64)
    h_h_start_scratch = np.empty(
        (thread_count, h_piece_capacity), dtype=np.float64)
    h_slope_scratch = np.empty(
        (thread_count, h_piece_capacity), dtype=np.float64)

    area_event_x_scratch = np.empty(
        (thread_count, area_event_capacity), dtype=np.float64)
    area_event_c0_scratch = np.empty(
        (thread_count, area_event_capacity), dtype=np.float64)
    area_event_c1_scratch = np.empty(
        (thread_count, area_event_capacity), dtype=np.float64)
    area_event_c2_scratch = np.empty(
        (thread_count, area_event_capacity), dtype=np.float64)
    minus_area_event_x_scratch = np.empty(
        (thread_count, area_event_capacity), dtype=np.float64)
    minus_area_event_c0_scratch = np.empty(
        (thread_count, area_event_capacity), dtype=np.float64)
    minus_area_event_c1_scratch = np.empty(
        (thread_count, area_event_capacity), dtype=np.float64)
    minus_area_event_c2_scratch = np.empty(
        (thread_count, area_event_capacity), dtype=np.float64)

    plus_run_rho_scratch = np.empty(
        (thread_count, sample_value_capacity), dtype=np.float64)
    plus_run_t_offsets_scratch = np.empty(
        (thread_count, sample_value_capacity), dtype=np.int64)
    plus_run_t_starts_scratch = np.empty(
        (thread_count, sample_value_capacity), dtype=np.float64)
    plus_run_t_ends_scratch = np.empty(
        (thread_count, sample_value_capacity), dtype=np.float64)
    plus_run_t_values_scratch = np.empty(
        (thread_count, sample_value_capacity), dtype=np.float64)
    minus_run_rho_scratch = np.empty(
        (thread_count, sample_value_capacity), dtype=np.float64)
    minus_run_t_offsets_scratch = np.empty(
        (thread_count, sample_value_capacity), dtype=np.int64)
    minus_run_t_starts_scratch = np.empty(
        (thread_count, sample_value_capacity), dtype=np.float64)
    minus_run_t_ends_scratch = np.empty(
        (thread_count, sample_value_capacity), dtype=np.float64)
    minus_run_t_values_scratch = np.empty(
        (thread_count, sample_value_capacity), dtype=np.float64)

    total_runs = np.zeros(n_theta, dtype=np.int32)
    total_rhos = np.zeros(n_theta, dtype=np.int32)
    total_values = np.zeros(n_theta, dtype=np.int32)

    slope_floor = max(1.0e-4, 0.02 / max_length)
    flat_eps = 0.25 * slope_floor

    for theta_bin in prange(n_theta):
        tid = get_thread_id()

        interval_rho_center_sub = interval_rho_center_sub_scratch[tid]
        interval_rho_half_sub = interval_rho_half_sub_scratch[tid]
        interval_t0 = interval_t0_scratch[tid]
        interval_t1 = interval_t1_scratch[tid]
        interval_quality = interval_quality_scratch[tid]
        active_start_interval_ids = active_start_interval_id_scratch[tid]
        active_end_interval_ids = active_end_interval_id_scratch[tid]
        active_start_interval_pos = active_start_interval_pos_scratch[tid]
        active_end_interval_pos = active_end_interval_pos_scratch[tid]

        rho_event_bin = rho_event_bin_scratch[tid]
        rho_event_type = rho_event_type_scratch[tid]
        rho_event_interval = rho_event_interval_scratch[tid]

        h_start = h_start_scratch[tid]
        h_end = h_end_scratch[tid]
        h_h_start = h_h_start_scratch[tid]
        h_slope = h_slope_scratch[tid]

        record_start = expanded_theta_offsets[theta_bin]
        record_end = expanded_theta_offsets[theta_bin + 1]

        valid_count = 0
        rho_event_count = 0
        have_rho_range = False
        min_rho_bin = 0
        max_rho_bin_exclusive = 0

        for rec_idx in range(record_start, record_end):
            seg_id = expanded_segment_ids[rec_idx]
            delta_bin = expanded_delta_bins[rec_idx]
            seam_sign = expanded_seam_signs[rec_idx]
            lut_idx = delta_bin + max_angle_bins

            c = delta_cos_lut[lut_idx]
            s = delta_sin_lut[lut_idx]

            src_t0 = t0[seg_id]
            src_t1 = t1[seg_id]
            length = lengths[seg_id]
            if length <= 0.0:
                continue

            half_length = 0.5 * length
            t_mid = 0.5 * (src_t0 + src_t1)
            src_rho_px = rho_bins[seg_id] * rho_bin_size

            rho_center_px = src_rho_px * c + t_mid * s
            proj_t0 = -src_rho_px * s + src_t0 * c
            proj_t1 = -src_rho_px * s + src_t1 * c
            if seam_sign < 0:
                rho_center_px = -rho_center_px
                new_proj_t0 = -proj_t1
                proj_t1 = -proj_t0
                proj_t0 = new_proj_t0

            rho_half_px = band_half_width_px - abs(s) * half_length
            if rho_half_px < 0.0:
                continue

            projected_center_sub = _round_to_int(
                (rho_center_px / rho_bin_size) * rho_subdiv)
            center_rho_bin = _round_to_int(rho_center_px / rho_bin_size)
            center_sub = center_rho_bin * rho_subdiv
            half_sub = int(np.floor((rho_half_px / rho_bin_size) * rho_subdiv))
            if half_sub < 0:
                continue
            center_delta_sub = center_sub - projected_center_sub
            if center_delta_sub < 0:
                center_delta_sub = -center_delta_sub
            half_sub += center_delta_sub
            if half_sub > max_half_sub:
                half_sub = max_half_sub

            rho_bin0 = _ceil_div_int(center_sub - half_sub, rho_subdiv)
            rho_bin1 = ((center_sub + half_sub) // rho_subdiv) + 1
            if rho_bin1 <= rho_bin0:
                continue

            if proj_t1 < proj_t0:
                tmp = proj_t0
                proj_t0 = proj_t1
                proj_t1 = tmp
            if proj_t1 <= proj_t0:
                continue

            local_id = valid_count
            valid_count += 1

            abs_delta_bin = delta_bin
            if abs_delta_bin < 0:
                abs_delta_bin = -abs_delta_bin
            tol_bin = tolerance_bins[seg_id]
            angle_weight = delta_angle_weight_lut[tol_bin, abs_delta_bin]

            active_start_interval_pos[local_id] = -1
            active_end_interval_pos[local_id] = -1
            interval_rho_center_sub[local_id] = center_sub
            interval_rho_half_sub[local_id] = half_sub
            interval_t0[local_id] = proj_t0
            interval_t1[local_id] = proj_t1
            interval_quality[local_id] = quality[seg_id] * angle_weight

            rho_event_bin[rho_event_count] = rho_bin0
            rho_event_type[rho_event_count] = 1
            rho_event_interval[rho_event_count] = local_id
            rho_event_count += 1
            rho_event_bin[rho_event_count] = rho_bin1
            rho_event_type[rho_event_count] = -1
            rho_event_interval[rho_event_count] = local_id
            rho_event_count += 1

            if not have_rho_range:
                min_rho_bin = rho_bin0
                max_rho_bin_exclusive = rho_bin1
                have_rho_range = True
            else:
                if rho_bin0 < min_rho_bin:
                    min_rho_bin = rho_bin0
                if rho_bin1 > max_rho_bin_exclusive:
                    max_rho_bin_exclusive = rho_bin1

        theta_run_count = 0
        theta_rho_count = 0
        theta_value_count = 0

        if valid_count > 0 and rho_event_count > 0:
            _sort_rho_events_by_bin(
                rho_event_bin, rho_event_type, rho_event_interval, rho_event_count)

            for i in range(valid_count):
                active_start_interval_pos[i] = -1
                active_end_interval_pos[i] = -1

            rho_ptr = 0
            active_interval_count = 0
            for rho_bin in range(min_rho_bin, max_rho_bin_exclusive):
                while rho_ptr < rho_event_count and rho_event_bin[rho_ptr] == rho_bin:
                    interval_id = rho_event_interval[rho_ptr]
                    if rho_event_type[rho_ptr] > 0:
                        if active_start_interval_pos[interval_id] < 0:
                            active_interval_count = _insert_active_interval_sorted_scratch(
                                interval_id,
                                active_start_interval_ids,
                                active_start_interval_pos,
                                active_interval_count,
                                interval_t0,
                            )
                            _insert_active_interval_sorted_scratch(
                                interval_id,
                                active_end_interval_ids,
                                active_end_interval_pos,
                                active_interval_count - 1,
                                interval_t1,
                            )
                    else:
                        if active_start_interval_pos[interval_id] >= 0:
                            active_interval_count = _remove_active_interval_sorted_scratch(
                                interval_id,
                                active_start_interval_ids,
                                active_start_interval_pos,
                                active_interval_count,
                            )
                            _remove_active_interval_sorted_scratch(
                                interval_id,
                                active_end_interval_ids,
                                active_end_interval_pos,
                                active_interval_count + 1,
                            )
                    rho_ptr += 1

                rho_sub = rho_bin * rho_subdiv
                h_piece_count = build_potential_scratch(
                    active_start_interval_ids,
                    active_end_interval_ids,
                    active_interval_count,
                    interval_rho_center_sub,
                    interval_rho_half_sub,
                    interval_t0,
                    interval_t1,
                    interval_quality,
                    rho_sub,
                    rho_weight_lut,
                    alpha,
                    h_start,
                    h_end,
                    h_h_start,
                    h_slope,
                    slope_floor,
                    flat_eps,
                    same_x_eps,
                )

                plus_run_count = 0
                plus_value_count = 0
                minus_run_count = 0
                minus_value_count = 0

                if h_piece_count > 0:
                    t_min = h_start[0] - max_length
                    t_max = h_end[h_piece_count - 1] + max_length
                    rho_value = float(rho_bin) * rho_bin_size

                    results = compute_area_plus_minus(
                        h_start,
                        h_end,
                        h_h_start,
                        h_slope,
                        h_piece_count,
                        rho_value,
                        min_length,
                        max_length,
                        t_min,
                        t_max,
                        t_sample_bin_size,
                        area_event_x_scratch[tid],
                        area_event_c0_scratch[tid],
                        area_event_c1_scratch[tid],
                        area_event_c2_scratch[tid],
                        minus_area_event_x_scratch[tid],
                        minus_area_event_c0_scratch[tid],
                        minus_area_event_c1_scratch[tid],
                        minus_area_event_c2_scratch[tid],
                        plus_run_rho_scratch[tid],
                        plus_run_t_offsets_scratch[tid],
                        plus_run_t_starts_scratch[tid],
                        plus_run_t_ends_scratch[tid],
                        plus_run_t_values_scratch[tid],
                        minus_run_rho_scratch[tid],
                        minus_run_t_offsets_scratch[tid],
                        minus_run_t_starts_scratch[tid],
                        minus_run_t_ends_scratch[tid],
                        minus_run_t_values_scratch[tid],
                        zero_eps,
                        zero_eps,
                        same_x_eps,
                    )

                    plus_run_count = results[1]
                    plus_value_count = results[2]
                    minus_run_count = results[4]
                    minus_value_count = results[5]

                rho_value = float(rho_bin) * rho_bin_size

                if fill_outputs:
                    if plus_run_count > 0 or minus_run_count > 0:
                        rho_idx = rho_base_offsets[theta_bin] + theta_rho_count
                        out_rhos[rho_idx] = rho_value
                        out_rho_offsets[rho_idx] = (
                            run_base_offsets[theta_bin] + theta_run_count
                        )

                    _append_combined_packed_runs(
                        rho_value,
                        plus_run_t_offsets_scratch[tid],
                        plus_run_t_starts_scratch[tid],
                        plus_run_t_ends_scratch[tid],
                        plus_run_t_values_scratch[tid],
                        plus_run_count,
                        plus_value_count,
                        minus_run_t_offsets_scratch[tid],
                        minus_run_t_starts_scratch[tid],
                        minus_run_t_ends_scratch[tid],
                        minus_run_t_values_scratch[tid],
                        minus_run_count,
                        minus_value_count,
                        run_base_offsets[theta_bin] + theta_run_count,
                        value_base_offsets[theta_bin] + theta_value_count,
                        out_offsets,
                        out_run_rhos,
                        out_t0,
                        out_t1,
                        out_dirs,
                        out_values,
                    )

                if plus_run_count > 0 or minus_run_count > 0:
                    theta_rho_count += 1
                theta_run_count += plus_run_count + minus_run_count
                theta_value_count += plus_value_count + minus_value_count

        total_runs[theta_bin] = theta_run_count
        total_rhos[theta_bin] = theta_rho_count
        total_values[theta_bin] = theta_value_count

    return (
        total_runs,
        total_rhos,
        total_values,
    )


@njit
def compute_quadratic_area_sweep_counts(
    theta_offsets: np.ndarray,
    rho_bins: np.ndarray,
    t0: np.ndarray,
    t1: np.ndarray,
    quality: np.ndarray,
    expanded_theta_offsets: np.ndarray,
    expanded_segment_ids: np.ndarray,
    expanded_delta_bins: np.ndarray,
    expanded_seam_signs: np.ndarray,
    lengths: np.ndarray,
    tolerance_bins: np.ndarray,
    theta_bin_size: float,
    rho_bin_size: float,
    band_half_width_px: float,
    min_length: float,
    max_length: float,
    alpha: float,
    rho_subdiv: int,
    t_sample_bin_size: float,
    zero_eps: float,
    same_x_eps: float,
):
    """Run exact count/fill passes over pre-expanded records.

    Return:
        theta_offsets, rhos, rho_offsets, offsets, run_rhos, t0, t1, dirs, values

    theta_offsets slice rho groups; rho_offsets slice runs; offsets slice values;
    dirs is +1 for plus direction and -1 for minus direction. Runs are sorted
    by rho then t0 within each theta bin. Values are raw area samples.
    """
    n_theta = theta_offsets.shape[0] - 1
    empty_theta_offsets = np.zeros(n_theta + 1, dtype=np.int64)
    empty_rhos = np.empty(0, dtype=np.float64)
    empty_offsets = np.empty(0, dtype=np.int64)
    empty_dirs = np.empty(0, dtype=np.int8)
    empty_values = np.empty(0, dtype=np.float64)

    (
        total_runs,
        total_rhos,
        total_values,
    ) = _compute_quadratic_area_sweep_pass(
        theta_offsets,
        rho_bins,
        t0,
        t1,
        quality,
        expanded_theta_offsets,
        expanded_segment_ids,
        expanded_delta_bins,
        expanded_seam_signs,
        lengths,
        tolerance_bins,
        theta_bin_size,
        rho_bin_size,
        band_half_width_px,
        min_length,
        max_length,
        alpha,
        rho_subdiv,
        t_sample_bin_size,
        zero_eps,
        same_x_eps,
        empty_theta_offsets,
        empty_theta_offsets,
        empty_theta_offsets,
        empty_rhos,
        empty_offsets,
        empty_offsets,
        empty_rhos,
        empty_rhos,
        empty_rhos,
        empty_dirs,
        empty_values,
        False,
    )

    rho_base_offsets = np.empty(n_theta + 1, dtype=np.int64)
    run_base_offsets = np.empty(n_theta + 1, dtype=np.int64)
    value_base_offsets = np.empty(n_theta + 1, dtype=np.int64)
    rho_base_offsets[0] = 0
    run_base_offsets[0] = 0
    value_base_offsets[0] = 0
    for theta_idx in range(n_theta):
        rho_base_offsets[theta_idx + 1] = (
            rho_base_offsets[theta_idx] + total_rhos[theta_idx]
        )
        run_base_offsets[theta_idx + 1] = (
            run_base_offsets[theta_idx] + total_runs[theta_idx]
        )
        value_base_offsets[theta_idx + 1] = (
            value_base_offsets[theta_idx] + total_values[theta_idx]
        )

    rhos = np.empty(rho_base_offsets[n_theta], dtype=np.float64)
    rho_offsets = np.empty(rho_base_offsets[n_theta] + 1, dtype=np.int64)
    rho_offsets[rho_base_offsets[n_theta]] = run_base_offsets[n_theta]
    offsets = np.empty(run_base_offsets[n_theta], dtype=np.int64)
    run_rhos = np.empty(run_base_offsets[n_theta], dtype=np.float64)
    run_t0 = np.empty(run_base_offsets[n_theta], dtype=np.float64)
    run_t1 = np.empty(run_base_offsets[n_theta], dtype=np.float64)
    dirs = np.empty(run_base_offsets[n_theta], dtype=np.int8)
    values = np.empty(value_base_offsets[n_theta], dtype=np.float64)

    _compute_quadratic_area_sweep_pass(
        theta_offsets,
        rho_bins,
        t0,
        t1,
        quality,
        expanded_theta_offsets,
        expanded_segment_ids,
        expanded_delta_bins,
        expanded_seam_signs,
        lengths,
        tolerance_bins,
        theta_bin_size,
        rho_bin_size,
        band_half_width_px,
        min_length,
        max_length,
        alpha,
        rho_subdiv,
        t_sample_bin_size,
        zero_eps,
        same_x_eps,
        rho_base_offsets,
        run_base_offsets,
        value_base_offsets,
        rhos,
        rho_offsets,
        offsets,
        run_rhos,
        run_t0,
        run_t1,
        dirs,
        values,
        True,
    )

    return (
        rho_base_offsets,
        rhos,
        rho_offsets,
        offsets,
        run_rhos,
        run_t0,
        run_t1,
        dirs,
        values,
    )

_ceil_div_int.compile((int64, int64))

_round_to_int.compile((float64,))

_piece_sample_count.compile((float64, float64))

_fill_piece_samples.compile(
    (
        int64,
        int64,
        F64_1D,
        F64_1D,
        F64_1D,
        F64_1D,
        F64_1D,
        int64,
        int64,
        F32_2D,
    )
)

_fill_interval_rows.compile(
    (
        int64,
        float64,
        float64,
        F64_1D,
        F64_1D,
        int64,
        int64,
        F64_2D,
    )
)

_copy_run_values.compile(
    (
        I64_1D,
        F64_1D,
        int64,
        int64,
        int64,
        int64,
        F64_1D,
    )
)

_append_combined_packed_runs.compile(
    (
        float64,
        I64_1D,
        F64_1D,
        F64_1D,
        F64_1D,
        int64,
        int64,
        I64_1D,
        F64_1D,
        F64_1D,
        F64_1D,
        int64,
        int64,
        int64,
        int64,
        I64_1D,
        F64_1D,
        F64_1D,
        F64_1D,
        I8_1D,
        F64_1D,
    )
)

build_rho_weight_lut.compile((int64,))

_sort_rho_events_by_bin.compile((I32_1D, I8_1D, I32_1D, int64))

_insert_active_interval_sorted_scratch.compile((int64, I32_1D, I32_1D, int64, F32_1D))

_remove_active_interval_sorted_scratch.compile((int64, I32_1D, I32_1D, int64))

build_expanded_theta_records.compile(
    (
        I64_1D,
        F32_1D,
        F32_1D,
        float64,
        int64,
        float64,
        float64,
    )
)

compute_quadratic_area_sweep_counts.compile(
    (
        I64_1D,
        I32_1D,
        F32_1D,
        F32_1D,
        F32_1D,
        I32_1D,
        I32_1D,
        I16_1D,
        I8_1D,
        F32_1D,
        I32_1D,
        float64,
        float64,
        float64,
        float64,
        float64,
        float64,
        int64,
        float64,
        float64,
        float64,
    )
)
