from __future__ import annotations

import numpy as np
from numba import njit, prange

from .potential_function import build_potential_scratch
from .quadratic_interval_expansion_sweep import build_rho_weight_lut


@njit(cache=True, inline="always")
def _round_to_int(x: float) -> int:
    return int(np.floor(x + 0.5))


@njit(cache=True, inline="always")
def _ceil_div_int(a: int, b: int) -> int:
    return -((-a) // b)


@njit(cache=True)
def _sort_ids_by_values(ids: np.ndarray, count: int, values: np.ndarray) -> None:
    for i in range(1, count):
        item = ids[i]
        value = values[item]
        j = i - 1
        while j >= 0 and values[ids[j]] > value:
            ids[j + 1] = ids[j]
            j -= 1
        ids[j + 1] = item


@njit(cache=True)
def _count_positive_potential_pieces(
    h_start: np.ndarray,
    h_end: np.ndarray,
    h_h_start: np.ndarray,
    h_slope: np.ndarray,
    h_piece_count: int,
    zero_eps: float,
) -> int:
    count = 0
    for piece_idx in range(h_piece_count):
        start = float(h_start[piece_idx])
        end = float(h_end[piece_idx])
        if end <= start:
            continue

        h0 = float(h_h_start[piece_idx])
        slope = float(h_slope[piece_idx])
        out_start = start
        out_end = end

        if slope > zero_eps:
            root = start - h0 / slope
            if root >= end:
                continue
            if root > out_start:
                out_start = root
        elif slope < -zero_eps:
            root = start - h0 / slope
            if root <= start:
                continue
            if root < out_end:
                out_end = root
        elif h0 <= zero_eps:
            continue

        if out_end > out_start:
            count += 1
    return count


@njit(cache=True)
def _fill_positive_potential_pieces(
    h_start: np.ndarray,
    h_end: np.ndarray,
    h_h_start: np.ndarray,
    h_slope: np.ndarray,
    h_piece_count: int,
    zero_eps: float,
    write_idx: int,
    out_t0: np.ndarray,
    out_t1: np.ndarray,
) -> int:
    for piece_idx in range(h_piece_count):
        start = float(h_start[piece_idx])
        end = float(h_end[piece_idx])
        if end <= start:
            continue

        h0 = float(h_h_start[piece_idx])
        slope = float(h_slope[piece_idx])
        out_start = start
        out_end = end

        if slope > zero_eps:
            root = start - h0 / slope
            if root >= end:
                continue
            if root > out_start:
                out_start = root
        elif slope < -zero_eps:
            root = start - h0 / slope
            if root <= start:
                continue
            if root < out_end:
                out_end = root
        elif h0 <= zero_eps:
            continue

        if out_end > out_start:
            out_t0[write_idx] = out_start
            out_t1[write_idx] = out_end
            write_idx += 1
    return write_idx


@njit(cache=True)
def _count_potential_pieces(
    h_start: np.ndarray,
    h_end: np.ndarray,
    h_piece_count: int,
) -> int:
    count = 0
    for piece_idx in range(h_piece_count):
        if float(h_end[piece_idx]) > float(h_start[piece_idx]):
            count += 1
    return count


@njit(cache=True)
def _fill_potential_pieces(
    h_start: np.ndarray,
    h_end: np.ndarray,
    h_h_start: np.ndarray,
    h_slope: np.ndarray,
    h_piece_count: int,
    write_idx: int,
    out_t0: np.ndarray,
    out_t1: np.ndarray,
    out_h0: np.ndarray,
    out_slope: np.ndarray,
) -> int:
    for piece_idx in range(h_piece_count):
        if float(h_end[piece_idx]) <= float(h_start[piece_idx]):
            continue
        out_t0[write_idx] = float(h_start[piece_idx])
        out_t1[write_idx] = float(h_end[piece_idx])
        out_h0[write_idx] = float(h_h_start[piece_idx])
        out_slope[write_idx] = float(h_slope[piece_idx])
        write_idx += 1
    return write_idx


@njit(cache=True, inline="always")
def _piece_value_at(
    start: float,
    h0: float,
    slope: float,
    t: float,
) -> float:
    return h0 + slope * (t - start)


@njit(cache=True)
def _query_value_at_t(
    query_idx: int,
    t: float,
    query_offsets: np.ndarray,
    query_piece_t0: np.ndarray,
    query_piece_t1: np.ndarray,
    query_piece_h0: np.ndarray,
    query_piece_slope: np.ndarray,
    same_x_eps: float,
) -> float:
    start = int(query_offsets[query_idx])
    end = int(query_offsets[query_idx + 1])
    for piece_idx in range(start, end):
        piece_t0 = float(query_piece_t0[piece_idx])
        piece_t1 = float(query_piece_t1[piece_idx])
        if t + same_x_eps < piece_t0 or t - same_x_eps > piece_t1:
            continue
        return _piece_value_at(
            piece_t0,
            float(query_piece_h0[piece_idx]),
            float(query_piece_slope[piece_idx]),
            t,
        )
    return 0.0


@njit(cache=True, inline="always")
def _clip_piece_against_threshold(
    piece_t0: float,
    piece_t1: float,
    h0: float,
    slope: float,
    threshold: float,
    direction: int,
    zero_eps: float,
) -> tuple[float, float, bool]:
    out_t0 = piece_t0
    out_t1 = piece_t1
    if direction >= 0:
        limit = threshold + zero_eps
        if slope > zero_eps:
            root = piece_t0 + (limit - h0) / slope
            if root >= piece_t1:
                return out_t0, out_t1, False
            if root > out_t0:
                out_t0 = root
        elif slope < -zero_eps:
            root = piece_t0 + (limit - h0) / slope
            if root <= piece_t0:
                return out_t0, out_t1, False
            if root < out_t1:
                out_t1 = root
        elif h0 <= limit:
            return out_t0, out_t1, False
    else:
        limit = threshold - zero_eps
        if slope > zero_eps:
            root = piece_t0 + (limit - h0) / slope
            if root <= piece_t0:
                return out_t0, out_t1, False
            if root < out_t1:
                out_t1 = root
        elif slope < -zero_eps:
            root = piece_t0 + (limit - h0) / slope
            if root >= piece_t1:
                return out_t0, out_t1, False
            if root > out_t0:
                out_t0 = root
        elif h0 >= limit:
            return out_t0, out_t1, False

    return out_t0, out_t1, out_t1 > out_t0


@njit(cache=True)
def _build_query_potential(
    theta_idx: int,
    rho_bin: int,
    expanded_theta_offsets: np.ndarray,
    expanded_segment_ids: np.ndarray,
    expanded_delta_bins: np.ndarray,
    expanded_seam_signs: np.ndarray,
    lengths: np.ndarray,
    tolerance_bins: np.ndarray,
    source_rho_bins: np.ndarray,
    source_t0: np.ndarray,
    source_t1: np.ndarray,
    source_quality: np.ndarray,
    theta_bin_size: float,
    rho_bin_size: float,
    band_half_width_px: float,
    alpha: float,
    rho_subdiv: int,
    rho_weight_lut: np.ndarray,
    slope_floor: float,
    flat_eps: float,
    same_x_eps: float,
    interval_rho_center_sub: np.ndarray,
    interval_rho_half_sub: np.ndarray,
    interval_t0: np.ndarray,
    interval_t1: np.ndarray,
    interval_quality: np.ndarray,
    active_start_ids: np.ndarray,
    active_end_ids: np.ndarray,
    h_start: np.ndarray,
    h_end: np.ndarray,
    h_h_start: np.ndarray,
    h_slope: np.ndarray,
) -> int:
    if rho_subdiv < 1:
        rho_subdiv = 1

    target_start = int(expanded_theta_offsets[theta_idx])
    target_end = int(expanded_theta_offsets[theta_idx + 1])
    rho_sub = int(rho_bin) * int(rho_subdiv)
    valid_count = 0

    for rec_idx in range(target_start, target_end):
        seg_id = int(expanded_segment_ids[rec_idx])
        length = float(lengths[seg_id])
        if length <= 0.0:
            continue

        delta_bin = int(expanded_delta_bins[rec_idx])
        seam_sign = int(expanded_seam_signs[rec_idx])
        delta = float(delta_bin) * theta_bin_size
        c = np.cos(delta)
        s = np.sin(delta)

        src_t0_value = float(source_t0[seg_id])
        src_t1_value = float(source_t1[seg_id])
        half_length = 0.5 * length
        t_mid = 0.5 * (src_t0_value + src_t1_value)
        src_rho_px = float(source_rho_bins[seg_id]) * rho_bin_size

        rho_center_px = src_rho_px * c + t_mid * s
        proj_t0 = -src_rho_px * s + src_t0_value * c
        proj_t1 = -src_rho_px * s + src_t1_value * c
        if seam_sign < 0:
            rho_center_px = -rho_center_px
            new_proj_t0 = -proj_t1
            proj_t1 = -proj_t0
            proj_t0 = new_proj_t0

        rho_half_px = band_half_width_px - abs(s) * half_length
        if rho_half_px < 0.0:
            continue

        projected_center_sub = _round_to_int(
            (rho_center_px / rho_bin_size) * float(rho_subdiv)
        )
        center_rho_bin = _round_to_int(rho_center_px / rho_bin_size)
        center_sub = center_rho_bin * rho_subdiv
        half_sub = int(np.floor((rho_half_px / rho_bin_size) * float(rho_subdiv)))
        if half_sub < 0:
            continue

        center_delta_sub = center_sub - projected_center_sub
        if center_delta_sub < 0:
            center_delta_sub = -center_delta_sub
        half_sub += center_delta_sub
        if half_sub >= rho_weight_lut.shape[0]:
            half_sub = rho_weight_lut.shape[0] - 1

        rho_bin0 = _ceil_div_int(center_sub - half_sub, rho_subdiv)
        rho_bin1 = ((center_sub + half_sub) // rho_subdiv) + 1
        if rho_bin < rho_bin0 or rho_bin >= rho_bin1:
            continue

        if proj_t1 < proj_t0:
            tmp = proj_t0
            proj_t0 = proj_t1
            proj_t1 = tmp
        if proj_t1 <= proj_t0:
            continue

        abs_delta_bin = delta_bin
        if abs_delta_bin < 0:
            abs_delta_bin = -abs_delta_bin
        tol_bin = int(tolerance_bins[seg_id])
        angle_weight = 1.0
        if tol_bin > 0:
            x = float(abs_delta_bin) / (float(tol_bin) + 1.0)
            angle_weight = 1.0 - x * x

        interval_rho_center_sub[valid_count] = center_sub
        interval_rho_half_sub[valid_count] = half_sub
        interval_t0[valid_count] = proj_t0
        interval_t1[valid_count] = proj_t1
        interval_quality[valid_count] = float(source_quality[seg_id]) * angle_weight
        active_start_ids[valid_count] = valid_count
        active_end_ids[valid_count] = valid_count
        valid_count += 1

    if valid_count <= 0:
        return 0

    _sort_ids_by_values(active_start_ids, valid_count, interval_t0)
    _sort_ids_by_values(active_end_ids, valid_count, interval_t1)

    return build_potential_scratch(
        active_start_ids,
        active_end_ids,
        valid_count,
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


@njit(cache=True, parallel=True)
def _count_query_potential_pieces(
    query_theta: np.ndarray,
    query_rho_bin: np.ndarray,
    expanded_theta_offsets: np.ndarray,
    expanded_segment_ids: np.ndarray,
    expanded_delta_bins: np.ndarray,
    expanded_seam_signs: np.ndarray,
    lengths: np.ndarray,
    tolerance_bins: np.ndarray,
    source_rho_bins: np.ndarray,
    source_t0: np.ndarray,
    source_t1: np.ndarray,
    source_quality: np.ndarray,
    theta_bin_size: float,
    rho_bin_size: float,
    band_half_width_px: float,
    alpha: float,
    rho_subdiv: int,
    rho_weight_lut: np.ndarray,
    slope_floor: float,
    flat_eps: float,
    zero_eps: float,
    same_x_eps: float,
    max_records_per_theta: int,
    out_counts: np.ndarray,
) -> None:
    h_capacity = 2 * max_records_per_theta + 2
    for query_idx in prange(query_theta.shape[0]):
        interval_rho_center_sub = np.empty(max_records_per_theta, dtype=np.int32)
        interval_rho_half_sub = np.empty(max_records_per_theta, dtype=np.int32)
        interval_t0 = np.empty(max_records_per_theta, dtype=np.float32)
        interval_t1 = np.empty(max_records_per_theta, dtype=np.float32)
        interval_quality = np.empty(max_records_per_theta, dtype=np.float32)
        active_start_ids = np.empty(max_records_per_theta, dtype=np.int32)
        active_end_ids = np.empty(max_records_per_theta, dtype=np.int32)
        h_start = np.empty(h_capacity, dtype=np.float64)
        h_end = np.empty(h_capacity, dtype=np.float64)
        h_h_start = np.empty(h_capacity, dtype=np.float64)
        h_slope = np.empty(h_capacity, dtype=np.float64)

        h_piece_count = _build_query_potential(
            int(query_theta[query_idx]),
            int(query_rho_bin[query_idx]),
            expanded_theta_offsets,
            expanded_segment_ids,
            expanded_delta_bins,
            expanded_seam_signs,
            lengths,
            tolerance_bins,
            source_rho_bins,
            source_t0,
            source_t1,
            source_quality,
            theta_bin_size,
            rho_bin_size,
            band_half_width_px,
            alpha,
            rho_subdiv,
            rho_weight_lut,
            slope_floor,
            flat_eps,
            same_x_eps,
            interval_rho_center_sub,
            interval_rho_half_sub,
            interval_t0,
            interval_t1,
            interval_quality,
            active_start_ids,
            active_end_ids,
            h_start,
            h_end,
            h_h_start,
            h_slope,
        )
        out_counts[query_idx] = _count_potential_pieces(
            h_start,
            h_end,
            h_piece_count,
        )


@njit(cache=True, parallel=True)
def _fill_query_potential_pieces(
    query_theta: np.ndarray,
    query_rho_bin: np.ndarray,
    query_offsets: np.ndarray,
    expanded_theta_offsets: np.ndarray,
    expanded_segment_ids: np.ndarray,
    expanded_delta_bins: np.ndarray,
    expanded_seam_signs: np.ndarray,
    lengths: np.ndarray,
    tolerance_bins: np.ndarray,
    source_rho_bins: np.ndarray,
    source_t0: np.ndarray,
    source_t1: np.ndarray,
    source_quality: np.ndarray,
    theta_bin_size: float,
    rho_bin_size: float,
    band_half_width_px: float,
    alpha: float,
    rho_subdiv: int,
    rho_weight_lut: np.ndarray,
    slope_floor: float,
    flat_eps: float,
    zero_eps: float,
    same_x_eps: float,
    max_records_per_theta: int,
    out_t0: np.ndarray,
    out_t1: np.ndarray,
    out_h0: np.ndarray,
    out_slope: np.ndarray,
) -> None:
    h_capacity = 2 * max_records_per_theta + 2
    for query_idx in prange(query_theta.shape[0]):
        interval_rho_center_sub = np.empty(max_records_per_theta, dtype=np.int32)
        interval_rho_half_sub = np.empty(max_records_per_theta, dtype=np.int32)
        interval_t0 = np.empty(max_records_per_theta, dtype=np.float32)
        interval_t1 = np.empty(max_records_per_theta, dtype=np.float32)
        interval_quality = np.empty(max_records_per_theta, dtype=np.float32)
        active_start_ids = np.empty(max_records_per_theta, dtype=np.int32)
        active_end_ids = np.empty(max_records_per_theta, dtype=np.int32)
        h_start = np.empty(h_capacity, dtype=np.float64)
        h_end = np.empty(h_capacity, dtype=np.float64)
        h_h_start = np.empty(h_capacity, dtype=np.float64)
        h_slope = np.empty(h_capacity, dtype=np.float64)

        h_piece_count = _build_query_potential(
            int(query_theta[query_idx]),
            int(query_rho_bin[query_idx]),
            expanded_theta_offsets,
            expanded_segment_ids,
            expanded_delta_bins,
            expanded_seam_signs,
            lengths,
            tolerance_bins,
            source_rho_bins,
            source_t0,
            source_t1,
            source_quality,
            theta_bin_size,
            rho_bin_size,
            band_half_width_px,
            alpha,
            rho_subdiv,
            rho_weight_lut,
            slope_floor,
            flat_eps,
            same_x_eps,
            interval_rho_center_sub,
            interval_rho_half_sub,
            interval_t0,
            interval_t1,
            interval_quality,
            active_start_ids,
            active_end_ids,
            h_start,
            h_end,
            h_h_start,
            h_slope,
        )
        _fill_potential_pieces(
            h_start,
            h_end,
            h_h_start,
            h_slope,
            h_piece_count,
            int(query_offsets[query_idx]),
            out_t0,
            out_t1,
            out_h0,
            out_slope,
        )


@njit(cache=True)
def _count_clipped_side_intervals(
    side_query_idx: np.ndarray,
    side_corner_idx: np.ndarray,
    side_t: np.ndarray,
    side_dir: np.ndarray,
    query_offsets: np.ndarray,
    query_piece_t0: np.ndarray,
    query_piece_t1: np.ndarray,
    query_piece_h0: np.ndarray,
    query_piece_slope: np.ndarray,
    min_side_length: float,
    max_side_length: float,
    zero_eps: float,
    same_x_eps: float,
    out_counts: np.ndarray,
) -> None:
    for side_idx in range(side_query_idx.shape[0]):
        corner_t = float(side_t[side_idx])
        direction = int(side_dir[side_idx])
        if direction >= 0:
            clip_start = corner_t + min_side_length
            clip_end = corner_t + max_side_length
        else:
            clip_start = corner_t - max_side_length
            clip_end = corner_t - min_side_length

        query_idx = int(side_query_idx[side_idx])
        threshold = _query_value_at_t(
            query_idx,
            corner_t,
            query_offsets,
            query_piece_t0,
            query_piece_t1,
            query_piece_h0,
            query_piece_slope,
            same_x_eps,
        )
        count = 0
        start = int(query_offsets[query_idx])
        end = int(query_offsets[query_idx + 1])
        for interval_idx in range(start, end):
            t0, t1, valid = _clip_piece_against_threshold(
                float(query_piece_t0[interval_idx]),
                float(query_piece_t1[interval_idx]),
                float(query_piece_h0[interval_idx]),
                float(query_piece_slope[interval_idx]),
                threshold,
                direction,
                zero_eps,
            )
            if not valid:
                continue
            if t0 < clip_start:
                t0 = clip_start
            if t1 > clip_end:
                t1 = clip_end
            if t1 > t0:
                count += 1
        out_counts[side_idx] = count


@njit(cache=True)
def _fill_clipped_side_intervals(
    side_query_idx: np.ndarray,
    side_corner_idx: np.ndarray,
    side_side_idx: np.ndarray,
    side_theta: np.ndarray,
    side_rho: np.ndarray,
    side_t: np.ndarray,
    side_dir: np.ndarray,
    side_offsets: np.ndarray,
    query_offsets: np.ndarray,
    query_piece_t0: np.ndarray,
    query_piece_t1: np.ndarray,
    query_piece_h0: np.ndarray,
    query_piece_slope: np.ndarray,
    min_side_length: float,
    max_side_length: float,
    zero_eps: float,
    same_x_eps: float,
    out_corner_idx: np.ndarray,
    out_side_idx: np.ndarray,
    out_theta: np.ndarray,
    out_rho: np.ndarray,
    out_dir: np.ndarray,
    out_t0: np.ndarray,
    out_t1: np.ndarray,
) -> None:
    for side_idx in range(side_query_idx.shape[0]):
        corner_t = float(side_t[side_idx])
        direction = int(side_dir[side_idx])
        if direction >= 0:
            clip_start = corner_t + min_side_length
            clip_end = corner_t + max_side_length
        else:
            clip_start = corner_t - max_side_length
            clip_end = corner_t - min_side_length

        query_idx = int(side_query_idx[side_idx])
        threshold = _query_value_at_t(
            query_idx,
            corner_t,
            query_offsets,
            query_piece_t0,
            query_piece_t1,
            query_piece_h0,
            query_piece_slope,
            same_x_eps,
        )
        write_idx = int(side_offsets[side_idx])
        start = int(query_offsets[query_idx])
        end = int(query_offsets[query_idx + 1])
        for interval_idx in range(start, end):
            t0, t1, valid = _clip_piece_against_threshold(
                float(query_piece_t0[interval_idx]),
                float(query_piece_t1[interval_idx]),
                float(query_piece_h0[interval_idx]),
                float(query_piece_slope[interval_idx]),
                threshold,
                direction,
                zero_eps,
            )
            if not valid:
                continue
            if t0 < clip_start:
                t0 = clip_start
            if t1 > clip_end:
                t1 = clip_end
            if t1 <= t0:
                continue

            out_corner_idx[write_idx] = int(side_corner_idx[side_idx])
            out_side_idx[write_idx] = int(side_side_idx[side_idx])
            out_theta[write_idx] = int(side_theta[side_idx])
            out_rho[write_idx] = float(side_rho[side_idx])
            out_dir[write_idx] = direction
            out_t0[write_idx] = t0
            out_t1[write_idx] = t1
            write_idx += 1


def _prefix_sum(counts: np.ndarray) -> np.ndarray:
    offsets = np.empty(counts.shape[0] + 1, dtype=np.int64)
    offsets[0] = 0
    for idx in range(counts.shape[0]):
        offsets[idx + 1] = offsets[idx] + int(counts[idx])
    return offsets


def build_corner_side_potential_intervals(
    corner_theta_a: np.ndarray,
    corner_theta_b: np.ndarray,
    corner_dir_a: np.ndarray,
    corner_dir_b: np.ndarray,
    corner_run_a: np.ndarray,
    corner_run_b: np.ndarray,
    corner_t_a: np.ndarray,
    corner_t_b: np.ndarray,
    score_run_rhos: np.ndarray,
    expanded_theta_offsets: np.ndarray,
    expanded_segment_ids: np.ndarray,
    expanded_delta_bins: np.ndarray,
    expanded_seam_signs: np.ndarray,
    lengths: np.ndarray,
    tolerance_bins: np.ndarray,
    source_rho_bins: np.ndarray,
    source_t0: np.ndarray,
    source_t1: np.ndarray,
    source_quality: np.ndarray,
    theta_bin_size: float,
    rho_bin_size: float,
    band_half_width_px: float,
    min_side_length: float,
    max_side_length: float,
    alpha: float,
    rho_subdiv: int = 4,
    zero_eps: float = 1.0e-6,
    same_x_eps: float = 1.0e-6,
):
    """Build thresholded side-support intervals for each corner side.

    Return:
        query_theta,
        query_rho,
        query_piece_offsets,
        query_piece_t0,
        query_piece_t1,
        query_piece_h0,
        query_piece_slope,
        side_interval_offsets,
        side_interval_corner_idx,
        side_interval_side_idx,
        side_interval_theta,
        side_interval_rho,
        side_interval_dir,
        side_interval_t0,
        side_interval_t1
    """
    corner_count = int(corner_theta_a.shape[0])
    side_count = 2 * corner_count

    side_corner_idx = np.empty(side_count, dtype=np.int64)
    side_side_idx = np.empty(side_count, dtype=np.int8)
    side_theta = np.empty(side_count, dtype=np.int64)
    side_rho = np.empty(side_count, dtype=np.float64)
    side_rho_bin = np.empty(side_count, dtype=np.int64)
    side_t = np.empty(side_count, dtype=np.float64)
    side_dir = np.empty(side_count, dtype=np.int8)

    for corner_idx in range(corner_count):
        a_idx = corner_idx
        b_idx = corner_count + corner_idx

        side_corner_idx[a_idx] = corner_idx
        side_side_idx[a_idx] = 0
        side_theta[a_idx] = int(corner_theta_a[corner_idx])
        side_rho[a_idx] = float(score_run_rhos[int(corner_run_a[corner_idx])])
        side_rho_bin[a_idx] = _round_to_int(side_rho[a_idx] / float(rho_bin_size))
        side_t[a_idx] = float(corner_t_a[corner_idx])
        side_dir[a_idx] = int(corner_dir_a[corner_idx])

        side_corner_idx[b_idx] = corner_idx
        side_side_idx[b_idx] = 1
        side_theta[b_idx] = int(corner_theta_b[corner_idx])
        side_rho[b_idx] = float(score_run_rhos[int(corner_run_b[corner_idx])])
        side_rho_bin[b_idx] = _round_to_int(side_rho[b_idx] / float(rho_bin_size))
        side_t[b_idx] = float(corner_t_b[corner_idx])
        side_dir[b_idx] = int(corner_dir_b[corner_idx])

    if side_count == 0:
        empty_i64 = np.empty(0, dtype=np.int64)
        empty_i8 = np.empty(0, dtype=np.int8)
        empty_f64 = np.empty(0, dtype=np.float64)
        return (
            empty_i64,
            empty_f64,
            np.zeros(1, dtype=np.int64),
            empty_f64,
            empty_f64,
            empty_f64,
            empty_f64,
            np.zeros(1, dtype=np.int64),
            empty_i64,
            empty_i8,
            empty_i64,
            empty_f64,
            empty_i8,
            empty_f64,
            empty_f64,
        )

    query_keys = np.column_stack((side_theta, side_rho_bin))
    unique_keys, side_query_idx = np.unique(
        query_keys,
        axis=0,
        return_inverse=True,
    )
    side_query_idx = side_query_idx.astype(np.int64, copy=False)
    query_theta = unique_keys[:, 0].astype(np.int64, copy=False)
    query_rho_bin = unique_keys[:, 1].astype(np.int64, copy=False)
    query_rho = query_rho_bin.astype(np.float64) * float(rho_bin_size)

    max_records_per_theta = 1
    for theta_idx in range(expanded_theta_offsets.shape[0] - 1):
        count = int(expanded_theta_offsets[theta_idx + 1] - expanded_theta_offsets[theta_idx])
        if count > max_records_per_theta:
            max_records_per_theta = count

    max_half_sub = int(np.ceil((float(band_half_width_px) / float(rho_bin_size)) * float(rho_subdiv))) + (
        (int(rho_subdiv) + 1) // 2
    )
    if max_half_sub < 0:
        max_half_sub = 0
    rho_weight_lut = build_rho_weight_lut(max_half_sub)

    slope_floor = max(1.0e-4, 0.02 / float(max_side_length))
    flat_eps = 0.25 * slope_floor

    query_counts = np.empty(query_theta.shape[0], dtype=np.int64)
    _count_query_potential_pieces(
        query_theta,
        query_rho_bin,
        expanded_theta_offsets,
        expanded_segment_ids,
        expanded_delta_bins,
        expanded_seam_signs,
        lengths,
        tolerance_bins,
        source_rho_bins,
        source_t0,
        source_t1,
        source_quality,
        float(theta_bin_size),
        float(rho_bin_size),
        float(band_half_width_px),
        float(alpha),
        int(rho_subdiv),
        rho_weight_lut,
        float(slope_floor),
        float(flat_eps),
        float(zero_eps),
        float(same_x_eps),
        int(max_records_per_theta),
        query_counts,
    )
    query_piece_offsets = _prefix_sum(query_counts)
    query_piece_t0 = np.empty(query_piece_offsets[-1], dtype=np.float64)
    query_piece_t1 = np.empty(query_piece_offsets[-1], dtype=np.float64)
    query_piece_h0 = np.empty(query_piece_offsets[-1], dtype=np.float64)
    query_piece_slope = np.empty(query_piece_offsets[-1], dtype=np.float64)
    _fill_query_potential_pieces(
        query_theta,
        query_rho_bin,
        query_piece_offsets,
        expanded_theta_offsets,
        expanded_segment_ids,
        expanded_delta_bins,
        expanded_seam_signs,
        lengths,
        tolerance_bins,
        source_rho_bins,
        source_t0,
        source_t1,
        source_quality,
        float(theta_bin_size),
        float(rho_bin_size),
        float(band_half_width_px),
        float(alpha),
        int(rho_subdiv),
        rho_weight_lut,
        float(slope_floor),
        float(flat_eps),
        float(zero_eps),
        float(same_x_eps),
        int(max_records_per_theta),
        query_piece_t0,
        query_piece_t1,
        query_piece_h0,
        query_piece_slope,
    )

    side_counts = np.empty(side_count, dtype=np.int64)
    _count_clipped_side_intervals(
        side_query_idx,
        side_corner_idx,
        side_t,
        side_dir,
        query_piece_offsets,
        query_piece_t0,
        query_piece_t1,
        query_piece_h0,
        query_piece_slope,
        float(min_side_length),
        float(max_side_length),
        float(zero_eps),
        float(same_x_eps),
        side_counts,
    )
    side_interval_offsets = _prefix_sum(side_counts)
    side_total = int(side_interval_offsets[-1])
    side_interval_corner_idx = np.empty(side_total, dtype=np.int64)
    side_interval_side_idx = np.empty(side_total, dtype=np.int8)
    side_interval_theta = np.empty(side_total, dtype=np.int64)
    side_interval_rho = np.empty(side_total, dtype=np.float64)
    side_interval_dir = np.empty(side_total, dtype=np.int8)
    side_interval_t0 = np.empty(side_total, dtype=np.float64)
    side_interval_t1 = np.empty(side_total, dtype=np.float64)
    _fill_clipped_side_intervals(
        side_query_idx,
        side_corner_idx,
        side_side_idx,
        side_theta,
        side_rho,
        side_t,
        side_dir,
        side_interval_offsets,
        query_piece_offsets,
        query_piece_t0,
        query_piece_t1,
        query_piece_h0,
        query_piece_slope,
        float(min_side_length),
        float(max_side_length),
        float(zero_eps),
        float(same_x_eps),
        side_interval_corner_idx,
        side_interval_side_idx,
        side_interval_theta,
        side_interval_rho,
        side_interval_dir,
        side_interval_t0,
        side_interval_t1,
    )

    return (
        query_theta,
        query_rho,
        query_piece_offsets,
        query_piece_t0,
        query_piece_t1,
        query_piece_h0,
        query_piece_slope,
        side_interval_offsets,
        side_interval_corner_idx,
        side_interval_side_idx,
        side_interval_theta,
        side_interval_rho,
        side_interval_dir,
        side_interval_t0,
        side_interval_t1,
    )
