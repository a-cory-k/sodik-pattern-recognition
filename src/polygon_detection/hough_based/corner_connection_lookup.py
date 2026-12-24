from __future__ import annotations

import math

import numpy as np
from numba import float32, float64, int32, int64, int8, njit, prange

from .corner_side_potential_intervals import _build_query_potential
from .quadratic_interval_expansion_sweep import build_rho_weight_lut

F32_1D = float32[::1]
F32_2D = float32[:, ::1]
F64_1D = float64[::1]
I8_1D = int8[::1]
I32_1D = int32[::1]
I64_1D = int64[::1]
I64_2D = int64[:, ::1]


@njit(cache=True, inline="always")
def _round_to_int_numba(x: float) -> int:
    return int(math.floor(float(x) + 0.5))


@njit(cache=True, inline="always")
def _mapped_theta_dir_numba(
    theta_idx: int,
    direction: int,
    delta: int,
    theta_count: int,
) -> tuple[int, int]:
    mapped_theta, mapped_dir, _seam_sign = _mapped_theta_dir_seam_numba(
        theta_idx,
        direction,
        delta,
        theta_count,
    )
    return mapped_theta, mapped_dir


@njit(cache=True, inline="always")
def _mapped_theta_dir_seam_numba(
    theta_idx: int,
    direction: int,
    delta: int,
    theta_count: int,
) -> tuple[int, int, int]:
    mapped_theta = int(theta_idx) + int(delta)
    mapped_dir = int(direction)
    seam_sign = 1
    while mapped_theta < 0:
        mapped_theta += int(theta_count)
        mapped_dir = -mapped_dir
        seam_sign = -seam_sign
    while mapped_theta >= int(theta_count):
        mapped_theta -= int(theta_count)
        mapped_dir = -mapped_dir
        seam_sign = -seam_sign
    return mapped_theta, mapped_dir, seam_sign


@njit(cache=True, inline="always")
def _rho_at_theta_numba(
    x: float,
    y: float,
    theta_idx: int,
    theta_bin_size: float,
) -> float:
    theta = float(theta_idx) * float(theta_bin_size)
    return float(x) * math.cos(theta) + float(y) * math.sin(theta)


@njit(cache=True, inline="always")
def _t_at_theta_numba(
    x: float,
    y: float,
    theta_idx: int,
    theta_bin_size: float,
) -> float:
    theta = float(theta_idx) * float(theta_bin_size)
    return -float(x) * math.sin(theta) + float(y) * math.cos(theta)


@njit(cache=True, inline="always")
def _project_side_rho_t_numba(
    base_rho: float,
    base_t: float,
    theta_delta: int,
    theta_bin_size: float,
    seam_sign: int,
) -> tuple[float, float]:
    delta = float(theta_delta) * float(theta_bin_size)
    c = math.cos(delta)
    s = math.sin(delta)
    rho = float(base_rho) * c + float(base_t) * s
    t = -float(base_rho) * s + float(base_t) * c
    if seam_sign < 0:
        rho = -rho
        t = -t
    return rho, t


@njit(cache=True, inline="always")
def _side_direction_xy_numba(
    theta_idx: int,
    direction: int,
    theta_bin_size: float,
) -> tuple[float, float]:
    theta = float(theta_idx) * float(theta_bin_size)
    direction_value = float(direction)
    return -math.sin(theta) * direction_value, math.cos(theta) * direction_value


@njit(cache=True, inline="always")
def _corner_turn_sign_numba(
    incoming_side_theta: int,
    incoming_side_dir: int,
    outgoing_side_theta: int,
    outgoing_side_dir: int,
    theta_bin_size: float,
    eps: float = 1.0e-9,
) -> int:
    incoming_x, incoming_y = _side_direction_xy_numba(
        incoming_side_theta,
        incoming_side_dir,
        theta_bin_size,
    )
    outgoing_x, outgoing_y = _side_direction_xy_numba(
        outgoing_side_theta,
        outgoing_side_dir,
        theta_bin_size,
    )
    cross = (-incoming_x) * outgoing_y - (-incoming_y) * outgoing_x
    if cross > eps:
        return 1
    if cross < -eps:
        return -1
    return 0


@njit(cache=True, parallel=True)
def _expanded_corner_rho_range(
    corner_theta_a: np.ndarray,
    corner_theta_b: np.ndarray,
    corner_dir_a: np.ndarray,
    corner_dir_b: np.ndarray,
    corner_run_a: np.ndarray,
    corner_run_b: np.ndarray,
    corner_t_a: np.ndarray,
    corner_t_b: np.ndarray,
    score_run_rhos: np.ndarray,
    theta_count: int,
    theta_radius_bins: int,
    rho_radius_bins: int,
    theta_bin_size: float,
    rho_bin_size: float,
    out_min: np.ndarray,
    out_max: np.ndarray,
) -> None:
    for corner_idx in prange(corner_theta_a.shape[0]):
        min_bin = 9223372036854775807
        max_bin = -9223372036854775807
        for side_idx in range(2):
            if side_idx == 0:
                base_theta = int(corner_theta_a[corner_idx])
                base_dir = int(corner_dir_a[corner_idx])
                base_rho = float(score_run_rhos[int(corner_run_a[corner_idx])])
                base_t = float(corner_t_a[corner_idx])
            else:
                base_theta = int(corner_theta_b[corner_idx])
                base_dir = int(corner_dir_b[corner_idx])
                base_rho = float(score_run_rhos[int(corner_run_b[corner_idx])])
                base_t = float(corner_t_b[corner_idx])

            for theta_delta in range(-theta_radius_bins, theta_radius_bins + 1):
                mapped_theta, _mapped_dir, seam_sign = _mapped_theta_dir_seam_numba(
                    base_theta,
                    base_dir,
                    theta_delta,
                    theta_count,
                )
                rho, _t = _project_side_rho_t_numba(
                    base_rho,
                    base_t,
                    theta_delta,
                    theta_bin_size,
                    seam_sign,
                )
                center_rho_bin = _round_to_int_numba(rho / rho_bin_size)
                lo = center_rho_bin - rho_radius_bins
                hi = center_rho_bin + rho_radius_bins
                if lo < min_bin:
                    min_bin = lo
                if hi > max_bin:
                    max_bin = hi

        out_min[corner_idx] = min_bin
        out_max[corner_idx] = max_bin


@njit(cache=True)
def _count_expanded_corner_groups(
    corner_theta_a: np.ndarray,
    corner_theta_b: np.ndarray,
    corner_dir_a: np.ndarray,
    corner_dir_b: np.ndarray,
    corner_run_a: np.ndarray,
    corner_run_b: np.ndarray,
    corner_t_a: np.ndarray,
    corner_t_b: np.ndarray,
    score_run_rhos: np.ndarray,
    theta_count: int,
    theta_radius_bins: int,
    rho_radius_bins: int,
    theta_bin_size: float,
    rho_bin_size: float,
    rho_min_bin: int,
    group_counts: np.ndarray,
) -> None:
    for corner_idx in range(corner_theta_a.shape[0]):
        for side_idx in range(2):
            if side_idx == 0:
                base_theta = int(corner_theta_a[corner_idx])
                base_dir = int(corner_dir_a[corner_idx])
                base_rho = float(score_run_rhos[int(corner_run_a[corner_idx])])
                base_t = float(corner_t_a[corner_idx])
            else:
                base_theta = int(corner_theta_b[corner_idx])
                base_dir = int(corner_dir_b[corner_idx])
                base_rho = float(score_run_rhos[int(corner_run_b[corner_idx])])
                base_t = float(corner_t_b[corner_idx])

            for theta_delta in range(-theta_radius_bins, theta_radius_bins + 1):
                mapped_theta, _mapped_dir, seam_sign = _mapped_theta_dir_seam_numba(
                    base_theta,
                    base_dir,
                    theta_delta,
                    theta_count,
                )
                rho, _t = _project_side_rho_t_numba(
                    base_rho,
                    base_t,
                    theta_delta,
                    theta_bin_size,
                    seam_sign,
                )
                center_rho_bin = _round_to_int_numba(rho / rho_bin_size)
                for rho_delta in range(-rho_radius_bins, rho_radius_bins + 1):
                    local_rho = center_rho_bin + rho_delta - rho_min_bin
                    group_counts[mapped_theta, local_rho] += 1


@njit(cache=True)
def _count_nonempty_expanded_corner_groups(group_counts: np.ndarray) -> int:
    group_count = 0
    for theta_idx in range(group_counts.shape[0]):
        for local_rho in range(group_counts.shape[1]):
            if int(group_counts[theta_idx, local_rho]) > 0:
                group_count += 1
    return group_count


@njit(cache=True)
def _prefix_expanded_corner_groups(
    group_counts: np.ndarray,
    lookup: np.ndarray,
    group_offsets: np.ndarray,
    group_theta: np.ndarray,
    group_rho_bin: np.ndarray,
    rho_min_bin: int,
) -> None:
    write_group = 0
    write_record = 0
    group_offsets[0] = 0
    for theta_idx in range(group_counts.shape[0]):
        for local_rho in range(group_counts.shape[1]):
            count = int(group_counts[theta_idx, local_rho])
            if count <= 0:
                lookup[theta_idx, local_rho] = -1
                continue
            lookup[theta_idx, local_rho] = write_group
            group_theta[write_group] = theta_idx
            group_rho_bin[write_group] = rho_min_bin + local_rho
            write_record += count
            write_group += 1
            group_offsets[write_group] = write_record


@njit(cache=True)
def _fill_expanded_corner_lookup_records(
    corner_theta_a: np.ndarray,
    corner_theta_b: np.ndarray,
    corner_dir_a: np.ndarray,
    corner_dir_b: np.ndarray,
    corner_run_a: np.ndarray,
    corner_run_b: np.ndarray,
    corner_t_a: np.ndarray,
    corner_t_b: np.ndarray,
    score_run_rhos: np.ndarray,
    theta_count: int,
    theta_radius_bins: int,
    rho_radius_bins: int,
    theta_bin_size: float,
    rho_bin_size: float,
    rho_min_bin: int,
    lookup: np.ndarray,
    group_offsets: np.ndarray,
    group_write_offsets: np.ndarray,
    record_corner_idx: np.ndarray,
    record_side_idx: np.ndarray,
    record_dir: np.ndarray,
    record_turn_sign: np.ndarray,
    record_rho: np.ndarray,
    record_t: np.ndarray,
) -> None:
    for corner_idx in range(corner_theta_a.shape[0]):
        for side_idx in range(2):
            if side_idx == 0:
                base_theta = int(corner_theta_a[corner_idx])
                base_dir = int(corner_dir_a[corner_idx])
                other_theta = int(corner_theta_b[corner_idx])
                other_dir = int(corner_dir_b[corner_idx])
                base_rho = float(score_run_rhos[int(corner_run_a[corner_idx])])
                base_t = float(corner_t_a[corner_idx])
            else:
                base_theta = int(corner_theta_b[corner_idx])
                base_dir = int(corner_dir_b[corner_idx])
                other_theta = int(corner_theta_a[corner_idx])
                other_dir = int(corner_dir_a[corner_idx])
                base_rho = float(score_run_rhos[int(corner_run_b[corner_idx])])
                base_t = float(corner_t_b[corner_idx])

            for theta_delta in range(-theta_radius_bins, theta_radius_bins + 1):
                mapped_theta, mapped_dir, seam_sign = _mapped_theta_dir_seam_numba(
                    base_theta,
                    base_dir,
                    theta_delta,
                    theta_count,
                )
                rho, t = _project_side_rho_t_numba(
                    base_rho,
                    base_t,
                    theta_delta,
                    theta_bin_size,
                    seam_sign,
                )
                center_rho_bin = _round_to_int_numba(rho / rho_bin_size)

                for rho_delta in range(-rho_radius_bins, rho_radius_bins + 1):
                    local_rho = center_rho_bin + rho_delta - rho_min_bin
                    group_idx = int(lookup[mapped_theta, local_rho])
                    write_idx = int(group_offsets[group_idx] + group_write_offsets[group_idx])
                    group_write_offsets[group_idx] += 1

                    record_corner_idx[write_idx] = corner_idx
                    record_side_idx[write_idx] = side_idx
                    record_dir[write_idx] = mapped_dir
                    record_turn_sign[write_idx] = _corner_turn_sign_numba(
                        mapped_theta,
                        mapped_dir,
                        other_theta,
                        other_dir,
                        theta_bin_size,
                    )
                    record_rho[write_idx] = rho
                    record_t[write_idx] = t


@njit(cache=True, inline="always")
def _corner_side_has_candidate(
    source_corner_idx: int,
    source_theta: int,
    source_dir: int,
    source_turn_sign: int,
    source_rho_bin: int,
    rho_min_bin: int,
    theta_rho_group_lookup: np.ndarray,
    group_offsets: np.ndarray,
    record_corner_idx: np.ndarray,
    record_dir: np.ndarray,
    record_turn_sign: np.ndarray,
) -> tuple[bool, int]:
    if source_turn_sign == 0:
        return False, 0
    local_rho = source_rho_bin - rho_min_bin
    if (
        source_theta < 0
        or source_theta >= theta_rho_group_lookup.shape[0]
        or local_rho < 0
        or local_rho >= theta_rho_group_lookup.shape[1]
    ):
        return False, 0

    group_idx = int(theta_rho_group_lookup[source_theta, local_rho])
    if group_idx < 0:
        return False, 0

    candidate_count = 0
    start = int(group_offsets[group_idx])
    end = int(group_offsets[group_idx + 1])
    for record_idx in range(start, end):
        if int(record_corner_idx[record_idx]) == source_corner_idx:
            continue
        if int(record_dir[record_idx]) != -source_dir:
            continue
        if int(record_turn_sign[record_idx]) != source_turn_sign:
            continue
        candidate_count += 1

    return candidate_count > 0, candidate_count


@njit(cache=True, inline="always")
def _potential_value_at_t(
    h_start: np.ndarray,
    h_end: np.ndarray,
    h_h_start: np.ndarray,
    h_slope: np.ndarray,
    h_piece_count: int,
    t: float,
    same_x_eps: float,
) -> float:
    if h_piece_count <= 0:
        return 0.0
    first_t = float(h_start[0])
    if t < first_t - same_x_eps:
        return float(h_h_start[0]) + float(h_slope[0]) * (t - first_t)
    last_idx = h_piece_count - 1
    last_t = float(h_start[last_idx])
    if t > last_t + same_x_eps:
        return float(h_h_start[last_idx]) + float(h_slope[last_idx]) * (t - last_t)

    for piece_idx in range(h_piece_count):
        piece_t0 = float(h_start[piece_idx])
        piece_t1 = float(h_end[piece_idx])
        if t + same_x_eps < piece_t0 or t - same_x_eps > piece_t1:
            continue
        return float(h_h_start[piece_idx]) + float(h_slope[piece_idx]) * (
            t - piece_t0
        )
    return 0.0


@njit(cache=True, inline="always")
def _candidate_seen_before(
    start: int,
    record_idx: int,
    candidate_corner_idx: int,
    candidate_side_idx: int,
    record_corner_idx: np.ndarray,
    record_side_idx: np.ndarray,
) -> bool:
    for prev_idx in range(start, record_idx):
        if (
            int(record_corner_idx[prev_idx]) == candidate_corner_idx
            and int(record_side_idx[prev_idx]) == candidate_side_idx
        ):
            return True
    return False


@njit(cache=True, inline="always")
def _corner_side_distance_candidate_count(
    source_corner_idx: int,
    source_theta: int,
    source_dir: int,
    source_turn_sign: int,
    source_rho_bin: int,
    source_t: float,
    rho_min_bin: int,
    min_side_length: float,
    max_side_length: float,
    theta_rho_group_lookup: np.ndarray,
    group_offsets: np.ndarray,
    record_corner_idx: np.ndarray,
    record_side_idx: np.ndarray,
    record_dir: np.ndarray,
    record_turn_sign: np.ndarray,
    record_t: np.ndarray,
) -> int:
    if source_turn_sign == 0:
        return 0
    local_rho = source_rho_bin - rho_min_bin
    if (
        source_theta < 0
        or source_theta >= theta_rho_group_lookup.shape[0]
        or local_rho < 0
        or local_rho >= theta_rho_group_lookup.shape[1]
    ):
        return 0

    group_idx = int(theta_rho_group_lookup[source_theta, local_rho])
    if group_idx < 0:
        return 0

    candidate_count = 0
    start = int(group_offsets[group_idx])
    end = int(group_offsets[group_idx + 1])
    for record_idx in range(start, end):
        candidate_corner_idx = int(record_corner_idx[record_idx])
        if candidate_corner_idx == source_corner_idx:
            continue
        candidate_side_idx = int(record_side_idx[record_idx])
        if _candidate_seen_before(
            start,
            record_idx,
            candidate_corner_idx,
            candidate_side_idx,
            record_corner_idx,
            record_side_idx,
        ):
            continue
        if int(record_dir[record_idx]) != -source_dir:
            continue
        if int(record_turn_sign[record_idx]) != source_turn_sign:
            continue
        distance = (float(record_t[record_idx]) - source_t) * float(source_dir)
        if distance < min_side_length or distance > max_side_length:
            continue
        candidate_count += 1

    return candidate_count


@njit(cache=True, inline="always")
def _fill_corner_side_distance_candidate_edges(
    source_corner_idx: int,
    source_side_idx: int,
    source_theta: int,
    source_dir: int,
    source_turn_sign: int,
    source_rho_bin: int,
    source_t: float,
    rho_min_bin: int,
    min_side_length: float,
    max_side_length: float,
    write_idx: int,
    theta_rho_group_lookup: np.ndarray,
    group_offsets: np.ndarray,
    record_corner_idx: np.ndarray,
    record_side_idx: np.ndarray,
    record_dir: np.ndarray,
    record_turn_sign: np.ndarray,
    record_t: np.ndarray,
    out_from_corner: np.ndarray,
    out_from_side: np.ndarray,
    out_to_corner: np.ndarray,
    out_to_side: np.ndarray,
    out_distance: np.ndarray,
) -> int:
    if source_turn_sign == 0:
        return write_idx
    local_rho = source_rho_bin - rho_min_bin
    if (
        source_theta < 0
        or source_theta >= theta_rho_group_lookup.shape[0]
        or local_rho < 0
        or local_rho >= theta_rho_group_lookup.shape[1]
    ):
        return write_idx

    group_idx = int(theta_rho_group_lookup[source_theta, local_rho])
    if group_idx < 0:
        return write_idx

    start = int(group_offsets[group_idx])
    end = int(group_offsets[group_idx + 1])
    for record_idx in range(start, end):
        candidate_corner_idx = int(record_corner_idx[record_idx])
        if candidate_corner_idx == source_corner_idx:
            continue
        candidate_side_idx = int(record_side_idx[record_idx])
        if _candidate_seen_before(
            start,
            record_idx,
            candidate_corner_idx,
            candidate_side_idx,
            record_corner_idx,
            record_side_idx,
        ):
            continue
        if int(record_dir[record_idx]) != -source_dir:
            continue
        if int(record_turn_sign[record_idx]) != source_turn_sign:
            continue
        candidate_t = float(record_t[record_idx])
        distance = (candidate_t - source_t) * float(source_dir)
        if distance < min_side_length or distance > max_side_length:
            continue

        out_from_corner[write_idx] = source_corner_idx
        out_from_side[write_idx] = source_side_idx
        out_to_corner[write_idx] = candidate_corner_idx
        out_to_side[write_idx] = candidate_side_idx
        out_distance[write_idx] = distance
        write_idx += 1

    return write_idx


@njit(cache=True)
def _count_corner_distance_candidate_edges(
    corner_theta_a: np.ndarray,
    corner_theta_b: np.ndarray,
    corner_dir_a: np.ndarray,
    corner_dir_b: np.ndarray,
    corner_run_a: np.ndarray,
    corner_run_b: np.ndarray,
    corner_t_a: np.ndarray,
    corner_t_b: np.ndarray,
    score_run_rhos: np.ndarray,
    theta_bin_size: float,
    rho_bin_size: float,
    rho_min_bin: int,
    min_side_length: float,
    max_side_length: float,
    theta_rho_group_lookup: np.ndarray,
    group_offsets: np.ndarray,
    record_corner_idx: np.ndarray,
    record_side_idx: np.ndarray,
    record_dir: np.ndarray,
    record_turn_sign: np.ndarray,
    record_t: np.ndarray,
    out_side_a_counts: np.ndarray,
    out_side_b_counts: np.ndarray,
) -> None:
    for corner_idx in range(corner_theta_a.shape[0]):
        theta_a = int(corner_theta_a[corner_idx])
        theta_b = int(corner_theta_b[corner_idx])
        dir_a = int(corner_dir_a[corner_idx])
        dir_b = int(corner_dir_b[corner_idx])
        t_a = float(corner_t_a[corner_idx])
        t_b = float(corner_t_b[corner_idx])
        rho_a = float(score_run_rhos[int(corner_run_a[corner_idx])])
        rho_b = float(score_run_rhos[int(corner_run_b[corner_idx])])
        rho_a_bin = _round_to_int_numba(rho_a / rho_bin_size)
        rho_b_bin = _round_to_int_numba(rho_b / rho_bin_size)
        turn_a = _corner_turn_sign_numba(
            theta_b,
            dir_b,
            theta_a,
            dir_a,
            theta_bin_size,
        )
        turn_b = _corner_turn_sign_numba(
            theta_a,
            dir_a,
            theta_b,
            dir_b,
            theta_bin_size,
        )

        out_side_a_counts[corner_idx] = _corner_side_distance_candidate_count(
            corner_idx,
            theta_a,
            dir_a,
            turn_a,
            rho_a_bin,
            t_a,
            rho_min_bin,
            min_side_length,
            max_side_length,
            theta_rho_group_lookup,
            group_offsets,
            record_corner_idx,
            record_side_idx,
            record_dir,
            record_turn_sign,
            record_t,
        )
        out_side_b_counts[corner_idx] = _corner_side_distance_candidate_count(
            corner_idx,
            theta_b,
            dir_b,
            turn_b,
            rho_b_bin,
            t_b,
            rho_min_bin,
            min_side_length,
            max_side_length,
            theta_rho_group_lookup,
            group_offsets,
            record_corner_idx,
            record_side_idx,
            record_dir,
            record_turn_sign,
            record_t,
        )


@njit(cache=True)
def _fill_corner_distance_candidate_edges(
    corner_theta_a: np.ndarray,
    corner_theta_b: np.ndarray,
    corner_dir_a: np.ndarray,
    corner_dir_b: np.ndarray,
    corner_run_a: np.ndarray,
    corner_run_b: np.ndarray,
    corner_t_a: np.ndarray,
    corner_t_b: np.ndarray,
    score_run_rhos: np.ndarray,
    theta_bin_size: float,
    rho_bin_size: float,
    rho_min_bin: int,
    min_side_length: float,
    max_side_length: float,
    side_a_offsets: np.ndarray,
    side_b_offsets: np.ndarray,
    theta_rho_group_lookup: np.ndarray,
    group_offsets: np.ndarray,
    record_corner_idx: np.ndarray,
    record_side_idx: np.ndarray,
    record_dir: np.ndarray,
    record_turn_sign: np.ndarray,
    record_t: np.ndarray,
    out_from_corner: np.ndarray,
    out_from_side: np.ndarray,
    out_to_corner: np.ndarray,
    out_to_side: np.ndarray,
    out_distance: np.ndarray,
) -> None:
    for corner_idx in range(corner_theta_a.shape[0]):
        theta_a = int(corner_theta_a[corner_idx])
        theta_b = int(corner_theta_b[corner_idx])
        dir_a = int(corner_dir_a[corner_idx])
        dir_b = int(corner_dir_b[corner_idx])
        t_a = float(corner_t_a[corner_idx])
        t_b = float(corner_t_b[corner_idx])
        rho_a = float(score_run_rhos[int(corner_run_a[corner_idx])])
        rho_b = float(score_run_rhos[int(corner_run_b[corner_idx])])
        rho_a_bin = _round_to_int_numba(rho_a / rho_bin_size)
        rho_b_bin = _round_to_int_numba(rho_b / rho_bin_size)
        turn_a = _corner_turn_sign_numba(
            theta_b,
            dir_b,
            theta_a,
            dir_a,
            theta_bin_size,
        )
        turn_b = _corner_turn_sign_numba(
            theta_a,
            dir_a,
            theta_b,
            dir_b,
            theta_bin_size,
        )

        if int(side_a_offsets[corner_idx + 1]) > int(side_a_offsets[corner_idx]):
            _fill_corner_side_distance_candidate_edges(
                corner_idx,
                0,
                theta_a,
                dir_a,
                turn_a,
                rho_a_bin,
                t_a,
                rho_min_bin,
                min_side_length,
                max_side_length,
                int(side_a_offsets[corner_idx]),
                theta_rho_group_lookup,
                group_offsets,
                record_corner_idx,
                record_side_idx,
                record_dir,
                record_turn_sign,
                record_t,
                out_from_corner,
                out_from_side,
                out_to_corner,
                out_to_side,
                out_distance,
            )
        if int(side_b_offsets[corner_idx + 1]) > int(side_b_offsets[corner_idx]):
            _fill_corner_side_distance_candidate_edges(
                corner_idx,
                1,
                theta_b,
                dir_b,
                turn_b,
                rho_b_bin,
                t_b,
                rho_min_bin,
                min_side_length,
                max_side_length,
                int(side_b_offsets[corner_idx]),
                theta_rho_group_lookup,
                group_offsets,
                record_corner_idx,
                record_side_idx,
                record_dir,
                record_turn_sign,
                record_t,
                out_from_corner,
                out_from_side,
                out_to_corner,
                out_to_side,
                out_distance,
            )


@njit(cache=True)
def _count_corner_side_potential_edges(
    source_corner_idx: int,
    source_side_idx: int,
    source_theta: int,
    source_dir: int,
    source_turn_sign: int,
    source_rho_bin: int,
    source_t: float,
    rho_min_bin: int,
    min_side_length: float,
    max_side_length: float,
    theta_rho_group_lookup: np.ndarray,
    group_offsets: np.ndarray,
    record_corner_idx: np.ndarray,
    record_side_idx: np.ndarray,
    record_dir: np.ndarray,
    record_turn_sign: np.ndarray,
    record_t: np.ndarray,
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
    if source_turn_sign == 0:
        return 0
    local_rho = source_rho_bin - rho_min_bin
    if (
        source_theta < 0
        or source_theta >= theta_rho_group_lookup.shape[0]
        or local_rho < 0
        or local_rho >= theta_rho_group_lookup.shape[1]
    ):
        return 0

    group_idx = int(theta_rho_group_lookup[source_theta, local_rho])
    if group_idx < 0:
        return 0

    h_piece_count = _build_query_potential(
        source_theta,
        source_rho_bin,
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
    source_value = _potential_value_at_t(
        h_start,
        h_end,
        h_h_start,
        h_slope,
        h_piece_count,
        source_t,
        same_x_eps,
    )

    edge_count = 0
    start = int(group_offsets[group_idx])
    end = int(group_offsets[group_idx + 1])
    for record_idx in range(start, end):
        candidate_corner_idx = int(record_corner_idx[record_idx])
        if candidate_corner_idx == source_corner_idx:
            continue
        candidate_side_idx = int(record_side_idx[record_idx])
        if _candidate_seen_before(
            start,
            record_idx,
            candidate_corner_idx,
            candidate_side_idx,
            record_corner_idx,
            record_side_idx,
        ):
            continue
        if int(record_dir[record_idx]) != -source_dir:
            continue
        if int(record_turn_sign[record_idx]) != source_turn_sign:
            continue
        candidate_t = float(record_t[record_idx])
        distance = (candidate_t - source_t) * float(source_dir)
        if distance <= same_x_eps:
            continue
        if distance < min_side_length or distance > max_side_length:
            continue

        candidate_value = _potential_value_at_t(
            h_start,
            h_end,
            h_h_start,
            h_slope,
            h_piece_count,
            candidate_t,
            same_x_eps,
        )
        if source_dir >= 0:
            potential_delta = candidate_value - source_value
        else:
            potential_delta = source_value - candidate_value
        if potential_delta <= zero_eps:
            continue
        edge_count += 1

    return edge_count


@njit(cache=True)
def _fill_corner_side_potential_edges(
    source_corner_idx: int,
    source_side_idx: int,
    source_theta: int,
    source_dir: int,
    source_turn_sign: int,
    source_rho_bin: int,
    source_t: float,
    rho_min_bin: int,
    min_side_length: float,
    max_side_length: float,
    write_idx: int,
    theta_rho_group_lookup: np.ndarray,
    group_offsets: np.ndarray,
    record_corner_idx: np.ndarray,
    record_side_idx: np.ndarray,
    record_dir: np.ndarray,
    record_turn_sign: np.ndarray,
    record_t: np.ndarray,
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
    out_from_corner: np.ndarray,
    out_from_side: np.ndarray,
    out_to_corner: np.ndarray,
    out_to_side: np.ndarray,
    out_distance: np.ndarray,
    out_side_fill: np.ndarray,
) -> int:
    if source_turn_sign == 0:
        return write_idx
    local_rho = source_rho_bin - rho_min_bin
    if (
        source_theta < 0
        or source_theta >= theta_rho_group_lookup.shape[0]
        or local_rho < 0
        or local_rho >= theta_rho_group_lookup.shape[1]
    ):
        return write_idx

    group_idx = int(theta_rho_group_lookup[source_theta, local_rho])
    if group_idx < 0:
        return write_idx

    h_piece_count = _build_query_potential(
        source_theta,
        source_rho_bin,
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
    source_value = _potential_value_at_t(
        h_start,
        h_end,
        h_h_start,
        h_slope,
        h_piece_count,
        source_t,
        same_x_eps,
    )

    start = int(group_offsets[group_idx])
    end = int(group_offsets[group_idx + 1])
    for record_idx in range(start, end):
        candidate_corner_idx = int(record_corner_idx[record_idx])
        if candidate_corner_idx == source_corner_idx:
            continue
        candidate_side_idx = int(record_side_idx[record_idx])
        if _candidate_seen_before(
            start,
            record_idx,
            candidate_corner_idx,
            candidate_side_idx,
            record_corner_idx,
            record_side_idx,
        ):
            continue
        if int(record_dir[record_idx]) != -source_dir:
            continue
        if int(record_turn_sign[record_idx]) != source_turn_sign:
            continue
        candidate_t = float(record_t[record_idx])
        distance = (candidate_t - source_t) * float(source_dir)
        if distance <= same_x_eps:
            continue
        if distance < min_side_length or distance > max_side_length:
            continue

        candidate_value = _potential_value_at_t(
            h_start,
            h_end,
            h_h_start,
            h_slope,
            h_piece_count,
            candidate_t,
            same_x_eps,
        )
        if source_dir >= 0:
            potential_delta = candidate_value - source_value
        else:
            potential_delta = source_value - candidate_value
        if potential_delta <= zero_eps:
            continue
        side_fill = float(alpha) + potential_delta / distance

        out_from_corner[write_idx] = source_corner_idx
        out_from_side[write_idx] = source_side_idx
        out_to_corner[write_idx] = candidate_corner_idx
        out_to_side[write_idx] = candidate_side_idx
        out_distance[write_idx] = distance
        out_side_fill[write_idx] = side_fill
        write_idx += 1

    return write_idx


@njit(cache=True)
def _count_corner_connection_edges_with_potential(
    corner_theta_a: np.ndarray,
    corner_theta_b: np.ndarray,
    corner_dir_a: np.ndarray,
    corner_dir_b: np.ndarray,
    corner_run_a: np.ndarray,
    corner_run_b: np.ndarray,
    corner_t_a: np.ndarray,
    corner_t_b: np.ndarray,
    score_run_rhos: np.ndarray,
    rho_bin_size: float,
    rho_min_bin: int,
    min_side_length: float,
    max_side_length: float,
    theta_rho_group_lookup: np.ndarray,
    group_offsets: np.ndarray,
    record_corner_idx: np.ndarray,
    record_side_idx: np.ndarray,
    record_dir: np.ndarray,
    record_turn_sign: np.ndarray,
    record_t: np.ndarray,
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
    band_half_width_px: float,
    alpha: float,
    rho_subdiv: int,
    rho_weight_lut: np.ndarray,
    slope_floor: float,
    flat_eps: float,
    zero_eps: float,
    same_x_eps: float,
    max_records_per_theta: int,
    out_side_a_counts: np.ndarray,
    out_side_b_counts: np.ndarray,
    out_side_a_distance_candidate_counts: np.ndarray,
    out_side_b_distance_candidate_counts: np.ndarray,
) -> None:
    h_capacity = 2 * max_records_per_theta + 2
    for corner_idx in range(corner_theta_a.shape[0]):
        theta_a = int(corner_theta_a[corner_idx])
        theta_b = int(corner_theta_b[corner_idx])
        dir_a = int(corner_dir_a[corner_idx])
        dir_b = int(corner_dir_b[corner_idx])
        t_a = float(corner_t_a[corner_idx])
        t_b = float(corner_t_b[corner_idx])
        rho_a = float(score_run_rhos[int(corner_run_a[corner_idx])])
        rho_b = float(score_run_rhos[int(corner_run_b[corner_idx])])
        rho_a_bin = _round_to_int_numba(rho_a / rho_bin_size)
        rho_b_bin = _round_to_int_numba(rho_b / rho_bin_size)
        turn_a = _corner_turn_sign_numba(
            theta_b,
            dir_b,
            theta_a,
            dir_a,
            theta_bin_size,
        )
        turn_b = _corner_turn_sign_numba(
            theta_a,
            dir_a,
            theta_b,
            dir_b,
            theta_bin_size,
        )

        base_count_a = _corner_side_distance_candidate_count(
            corner_idx,
            theta_a,
            dir_a,
            turn_a,
            rho_a_bin,
            t_a,
            rho_min_bin,
            min_side_length,
            max_side_length,
            theta_rho_group_lookup,
            group_offsets,
            record_corner_idx,
            record_side_idx,
            record_dir,
            record_turn_sign,
            record_t,
        )
        base_count_b = _corner_side_distance_candidate_count(
            corner_idx,
            theta_b,
            dir_b,
            turn_b,
            rho_b_bin,
            t_b,
            rho_min_bin,
            min_side_length,
            max_side_length,
            theta_rho_group_lookup,
            group_offsets,
            record_corner_idx,
            record_side_idx,
            record_dir,
            record_turn_sign,
            record_t,
        )
        out_side_a_distance_candidate_counts[corner_idx] = base_count_a
        out_side_b_distance_candidate_counts[corner_idx] = base_count_b
        if base_count_a <= 0 or base_count_b <= 0:
            out_side_a_counts[corner_idx] = 0
            out_side_b_counts[corner_idx] = 0
            continue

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

        out_side_a_counts[corner_idx] = _count_corner_side_potential_edges(
            corner_idx,
            0,
            theta_a,
            dir_a,
            turn_a,
            rho_a_bin,
            t_a,
            rho_min_bin,
            min_side_length,
            max_side_length,
            theta_rho_group_lookup,
            group_offsets,
            record_corner_idx,
            record_side_idx,
            record_dir,
            record_turn_sign,
            record_t,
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
            zero_eps,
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
        out_side_b_counts[corner_idx] = _count_corner_side_potential_edges(
            corner_idx,
            1,
            theta_b,
            dir_b,
            turn_b,
            rho_b_bin,
            t_b,
            rho_min_bin,
            min_side_length,
            max_side_length,
            theta_rho_group_lookup,
            group_offsets,
            record_corner_idx,
            record_side_idx,
            record_dir,
            record_turn_sign,
            record_t,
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
            zero_eps,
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


@njit(cache=True)
def _fill_corner_connection_edges_with_potential(
    corner_theta_a: np.ndarray,
    corner_theta_b: np.ndarray,
    corner_dir_a: np.ndarray,
    corner_dir_b: np.ndarray,
    corner_run_a: np.ndarray,
    corner_run_b: np.ndarray,
    corner_t_a: np.ndarray,
    corner_t_b: np.ndarray,
    score_run_rhos: np.ndarray,
    rho_bin_size: float,
    rho_min_bin: int,
    min_side_length: float,
    max_side_length: float,
    side_a_offsets: np.ndarray,
    side_b_offsets: np.ndarray,
    theta_rho_group_lookup: np.ndarray,
    group_offsets: np.ndarray,
    record_corner_idx: np.ndarray,
    record_side_idx: np.ndarray,
    record_dir: np.ndarray,
    record_turn_sign: np.ndarray,
    record_t: np.ndarray,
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
    band_half_width_px: float,
    alpha: float,
    rho_subdiv: int,
    rho_weight_lut: np.ndarray,
    slope_floor: float,
    flat_eps: float,
    zero_eps: float,
    same_x_eps: float,
    max_records_per_theta: int,
    out_from_corner: np.ndarray,
    out_from_side: np.ndarray,
    out_to_corner: np.ndarray,
    out_to_side: np.ndarray,
    out_distance: np.ndarray,
    out_side_fill: np.ndarray,
) -> None:
    h_capacity = 2 * max_records_per_theta + 2
    for corner_idx in range(corner_theta_a.shape[0]):
        theta_a = int(corner_theta_a[corner_idx])
        theta_b = int(corner_theta_b[corner_idx])
        dir_a = int(corner_dir_a[corner_idx])
        dir_b = int(corner_dir_b[corner_idx])
        t_a = float(corner_t_a[corner_idx])
        t_b = float(corner_t_b[corner_idx])
        rho_a = float(score_run_rhos[int(corner_run_a[corner_idx])])
        rho_b = float(score_run_rhos[int(corner_run_b[corner_idx])])
        rho_a_bin = _round_to_int_numba(rho_a / rho_bin_size)
        rho_b_bin = _round_to_int_numba(rho_b / rho_bin_size)
        turn_a = _corner_turn_sign_numba(
            theta_b,
            dir_b,
            theta_a,
            dir_a,
            theta_bin_size,
        )
        turn_b = _corner_turn_sign_numba(
            theta_a,
            dir_a,
            theta_b,
            dir_b,
            theta_bin_size,
        )

        if int(side_a_offsets[corner_idx + 1]) == int(side_a_offsets[corner_idx]) and int(
            side_b_offsets[corner_idx + 1]
        ) == int(side_b_offsets[corner_idx]):
            continue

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

        if int(side_a_offsets[corner_idx + 1]) > int(side_a_offsets[corner_idx]):
            _fill_corner_side_potential_edges(
                corner_idx,
                0,
                theta_a,
                dir_a,
                turn_a,
                rho_a_bin,
                t_a,
                rho_min_bin,
                min_side_length,
                max_side_length,
                int(side_a_offsets[corner_idx]),
                theta_rho_group_lookup,
                group_offsets,
                record_corner_idx,
                record_side_idx,
                record_dir,
                record_turn_sign,
                record_t,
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
                zero_eps,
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
                out_from_corner,
                out_from_side,
                out_to_corner,
                out_to_side,
                out_distance,
                out_side_fill,
            )
        if int(side_b_offsets[corner_idx + 1]) > int(side_b_offsets[corner_idx]):
            _fill_corner_side_potential_edges(
                corner_idx,
                1,
                theta_b,
                dir_b,
                turn_b,
                rho_b_bin,
                t_b,
                rho_min_bin,
                min_side_length,
                max_side_length,
                int(side_b_offsets[corner_idx]),
                theta_rho_group_lookup,
                group_offsets,
                record_corner_idx,
                record_side_idx,
                record_dir,
                record_turn_sign,
                record_t,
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
                zero_eps,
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
                out_from_corner,
                out_from_side,
                out_to_corner,
                out_to_side,
                out_distance,
                out_side_fill,
            )


@njit(cache=True, parallel=True)
def _count_two_sided_corner_candidate_connections(
    corner_theta_a: np.ndarray,
    corner_theta_b: np.ndarray,
    corner_dir_a: np.ndarray,
    corner_dir_b: np.ndarray,
    corner_run_a: np.ndarray,
    corner_run_b: np.ndarray,
    score_run_rhos: np.ndarray,
    theta_bin_size: float,
    rho_bin_size: float,
    rho_min_bin: int,
    theta_rho_group_lookup: np.ndarray,
    group_offsets: np.ndarray,
    record_corner_idx: np.ndarray,
    record_dir: np.ndarray,
    record_turn_sign: np.ndarray,
    side_a_has_candidate: np.ndarray,
    side_b_has_candidate: np.ndarray,
    side_a_candidate_counts: np.ndarray,
    side_b_candidate_counts: np.ndarray,
) -> None:
    for corner_idx in prange(corner_theta_a.shape[0]):
        theta_a = int(corner_theta_a[corner_idx])
        theta_b = int(corner_theta_b[corner_idx])
        dir_a = int(corner_dir_a[corner_idx])
        dir_b = int(corner_dir_b[corner_idx])

        rho_a = float(score_run_rhos[int(corner_run_a[corner_idx])])
        rho_b = float(score_run_rhos[int(corner_run_b[corner_idx])])
        rho_a_bin = _round_to_int_numba(rho_a / float(rho_bin_size))
        rho_b_bin = _round_to_int_numba(rho_b / float(rho_bin_size))
        turn_a = _corner_turn_sign_numba(
            theta_b,
            dir_b,
            theta_a,
            dir_a,
            theta_bin_size,
        )
        turn_b = _corner_turn_sign_numba(
            theta_a,
            dir_a,
            theta_b,
            dir_b,
            theta_bin_size,
        )

        has_a, count_a = _corner_side_has_candidate(
            corner_idx,
            theta_a,
            dir_a,
            turn_a,
            rho_a_bin,
            rho_min_bin,
            theta_rho_group_lookup,
            group_offsets,
            record_corner_idx,
            record_dir,
            record_turn_sign,
        )
        has_b, count_b = _corner_side_has_candidate(
            corner_idx,
            theta_b,
            dir_b,
            turn_b,
            rho_b_bin,
            rho_min_bin,
            theta_rho_group_lookup,
            group_offsets,
            record_corner_idx,
            record_dir,
            record_turn_sign,
        )

        side_a_has_candidate[corner_idx] = 1 if has_a else 0
        side_b_has_candidate[corner_idx] = 1 if has_b else 0
        side_a_candidate_counts[corner_idx] = count_a
        side_b_candidate_counts[corner_idx] = count_b


def build_expanded_corner_lookup(
    corner_theta_a: np.ndarray,
    corner_theta_b: np.ndarray,
    corner_dir_a: np.ndarray,
    corner_dir_b: np.ndarray,
    corner_run_a: np.ndarray,
    corner_run_b: np.ndarray,
    corner_t_a: np.ndarray,
    corner_t_b: np.ndarray,
    score_run_rhos: np.ndarray,
    theta_bin_size: float,
    rho_bin_size: float,
    *,
    theta_radius_deg: float = 3.0,
    rho_radius_bins: int = 1,
) -> tuple[
    int,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Build dense theta/rho lookup for corner side records.

    Each corner contributes both sides.  For each side, neighboring theta bins
    within ``theta_radius_deg`` are projected from the side run's ``rho`` and the
    corner's side ``t`` coordinate, then the projected rho bin is expanded by
    ``rho_radius_bins`` for lookup tolerance.  The dense lookup maps
    ``(theta, rho_bin - rho_min_bin)`` to a group id, or -1 for empty bins.
    ``group_offsets[group]:group_offsets[group + 1]`` slices the expanded
    record arrays.
    """
    theta_a = np.ascontiguousarray(corner_theta_a, dtype=np.int64)
    theta_b = np.ascontiguousarray(corner_theta_b, dtype=np.int64)
    dir_a = np.ascontiguousarray(corner_dir_a, dtype=np.int8)
    dir_b = np.ascontiguousarray(corner_dir_b, dtype=np.int8)
    run_a = np.ascontiguousarray(corner_run_a, dtype=np.int64)
    run_b = np.ascontiguousarray(corner_run_b, dtype=np.int64)
    t_a = np.ascontiguousarray(corner_t_a, dtype=np.float64)
    t_b = np.ascontiguousarray(corner_t_b, dtype=np.float64)
    run_rhos = np.ascontiguousarray(score_run_rhos, dtype=np.float64)

    corner_count = int(theta_a.shape[0])
    if (
        theta_b.shape[0] != corner_count
        or dir_a.shape[0] != corner_count
        or dir_b.shape[0] != corner_count
        or run_a.shape[0] != corner_count
        or run_b.shape[0] != corner_count
        or t_a.shape[0] != corner_count
        or t_b.shape[0] != corner_count
    ):
        raise ValueError("corner arrays must have equal length")
    if theta_bin_size <= 0.0:
        raise ValueError("theta_bin_size must be positive")
    if rho_bin_size <= 0.0:
        raise ValueError("rho_bin_size must be positive")
    if rho_radius_bins < 0:
        raise ValueError("rho_radius_bins must be non-negative")
    if corner_count > 0:
        min_run = min(int(np.min(run_a)), int(np.min(run_b)))
        max_run = max(int(np.max(run_a)), int(np.max(run_b)))
        if min_run < 0 or max_run >= run_rhos.shape[0]:
            raise ValueError("corner run indices are out of score_run_rhos bounds")

    theta_count = int(round(math.pi / float(theta_bin_size)))
    if theta_count <= 0:
        theta_count = 1
    theta_radius_bins = int(math.ceil(math.radians(float(theta_radius_deg)) / float(theta_bin_size)))
    if theta_radius_bins < 0:
        theta_radius_bins = 0

    theta_steps = 2 * theta_radius_bins + 1
    rho_steps = 2 * int(rho_radius_bins) + 1
    record_count = corner_count * 2 * theta_steps * rho_steps
    if record_count == 0:
        return (
            0,
            np.full((theta_count, 0), -1, dtype=np.int64),
            np.zeros(1, dtype=np.int64),
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.int8),
            np.empty(0, dtype=np.int8),
            np.empty(0, dtype=np.int8),
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.float64),
        )

    corner_rho_min = np.empty(corner_count, dtype=np.int64)
    corner_rho_max = np.empty(corner_count, dtype=np.int64)
    _expanded_corner_rho_range(
        theta_a,
        theta_b,
        dir_a,
        dir_b,
        run_a,
        run_b,
        t_a,
        t_b,
        run_rhos,
        theta_count,
        int(theta_radius_bins),
        int(rho_radius_bins),
        float(theta_bin_size),
        float(rho_bin_size),
        corner_rho_min,
        corner_rho_max,
    )
    rho_min_bin = int(np.min(corner_rho_min))
    rho_max_bin = int(np.max(corner_rho_max))
    rho_span = rho_max_bin - rho_min_bin + 1

    group_counts = np.zeros((theta_count, rho_span), dtype=np.int64)
    _count_expanded_corner_groups(
        theta_a,
        theta_b,
        dir_a,
        dir_b,
        run_a,
        run_b,
        t_a,
        t_b,
        run_rhos,
        theta_count,
        int(theta_radius_bins),
        int(rho_radius_bins),
        float(theta_bin_size),
        float(rho_bin_size),
        int(rho_min_bin),
        group_counts,
    )

    group_count = _count_nonempty_expanded_corner_groups(group_counts)
    theta_rho_group_lookup = np.full((theta_count, rho_span), -1, dtype=np.int64)
    group_offsets = np.empty(group_count + 1, dtype=np.int64)
    group_theta = np.empty(group_count, dtype=np.int64)
    group_rho_bin = np.empty(group_count, dtype=np.int64)
    _prefix_expanded_corner_groups(
        group_counts,
        theta_rho_group_lookup,
        group_offsets,
        group_theta,
        group_rho_bin,
        int(rho_min_bin),
    )

    record_corner_idx = np.empty(record_count, dtype=np.int64)
    record_side_idx = np.empty(record_count, dtype=np.int8)
    record_dir = np.empty(record_count, dtype=np.int8)
    record_turn_sign = np.empty(record_count, dtype=np.int8)
    record_rho = np.empty(record_count, dtype=np.float64)
    record_t = np.empty(record_count, dtype=np.float64)
    group_write_offsets = np.zeros(group_count, dtype=np.int64)
    _fill_expanded_corner_lookup_records(
        theta_a,
        theta_b,
        dir_a,
        dir_b,
        run_a,
        run_b,
        t_a,
        t_b,
        run_rhos,
        theta_count,
        int(theta_radius_bins),
        int(rho_radius_bins),
        float(theta_bin_size),
        float(rho_bin_size),
        int(rho_min_bin),
        theta_rho_group_lookup,
        group_offsets,
        group_write_offsets,
        record_corner_idx,
        record_side_idx,
        record_dir,
        record_turn_sign,
        record_rho,
        record_t,
    )

    return (
        rho_min_bin,
        theta_rho_group_lookup,
        group_offsets,
        group_theta,
        group_rho_bin,
        record_corner_idx,
        record_side_idx,
        record_dir,
        record_turn_sign,
        record_rho,
        record_t,
    )


def count_two_sided_corner_candidate_connections(
    corner_theta_a: np.ndarray,
    corner_theta_b: np.ndarray,
    corner_dir_a: np.ndarray,
    corner_dir_b: np.ndarray,
    corner_run_a: np.ndarray,
    corner_run_b: np.ndarray,
    score_run_rhos: np.ndarray,
    theta_bin_size: float,
    rho_bin_size: float,
    rho_min_bin: int,
    theta_rho_group_lookup: np.ndarray,
    group_offsets: np.ndarray,
    record_corner_idx: np.ndarray,
    record_dir: np.ndarray,
    record_turn_sign: np.ndarray,
) -> tuple[int, int, int, int, np.ndarray, np.ndarray]:
    """Count corners whose two sides each have at least one candidate corner."""
    theta_a = np.ascontiguousarray(corner_theta_a, dtype=np.int64)
    theta_b = np.ascontiguousarray(corner_theta_b, dtype=np.int64)
    dir_a = np.ascontiguousarray(corner_dir_a, dtype=np.int8)
    dir_b = np.ascontiguousarray(corner_dir_b, dtype=np.int8)
    run_a = np.ascontiguousarray(corner_run_a, dtype=np.int64)
    run_b = np.ascontiguousarray(corner_run_b, dtype=np.int64)
    run_rhos = np.ascontiguousarray(score_run_rhos, dtype=np.float64)
    lookup = np.ascontiguousarray(theta_rho_group_lookup, dtype=np.int64)
    offsets = np.ascontiguousarray(group_offsets, dtype=np.int64)
    rec_corner = np.ascontiguousarray(record_corner_idx, dtype=np.int64)
    rec_dir = np.ascontiguousarray(record_dir, dtype=np.int8)
    rec_turn_sign = np.ascontiguousarray(record_turn_sign, dtype=np.int8)

    corner_count = int(theta_a.shape[0])
    if (
        theta_b.shape[0] != corner_count
        or dir_a.shape[0] != corner_count
        or dir_b.shape[0] != corner_count
        or run_a.shape[0] != corner_count
        or run_b.shape[0] != corner_count
    ):
        raise ValueError("corner arrays must have equal length")
    if rho_bin_size <= 0.0:
        raise ValueError("rho_bin_size must be positive")
    if theta_bin_size <= 0.0:
        raise ValueError("theta_bin_size must be positive")

    side_a_has_candidate = np.empty(corner_count, dtype=np.int8)
    side_b_has_candidate = np.empty(corner_count, dtype=np.int8)
    side_a_candidate_counts = np.empty(corner_count, dtype=np.int64)
    side_b_candidate_counts = np.empty(corner_count, dtype=np.int64)
    _count_two_sided_corner_candidate_connections(
        theta_a,
        theta_b,
        dir_a,
        dir_b,
        run_a,
        run_b,
        run_rhos,
        float(theta_bin_size),
        float(rho_bin_size),
        int(rho_min_bin),
        lookup,
        offsets,
        rec_corner,
        rec_dir,
        rec_turn_sign,
        side_a_has_candidate,
        side_b_has_candidate,
        side_a_candidate_counts,
        side_b_candidate_counts,
    )

    side_a_survivors = int(np.sum(side_a_has_candidate))
    side_b_survivors = int(np.sum(side_b_has_candidate))
    two_sided_survivors = int(np.sum(side_a_has_candidate & side_b_has_candidate))
    candidate_links = int(np.sum(side_a_candidate_counts) + np.sum(side_b_candidate_counts))
    return (
        two_sided_survivors,
        side_a_survivors,
        side_b_survivors,
        candidate_links,
        side_a_candidate_counts,
        side_b_candidate_counts,
    )


def _prefix_counts(counts: np.ndarray, start_offset: int = 0) -> np.ndarray:
    offsets = np.empty(counts.shape[0] + 1, dtype=np.int64)
    offsets[0] = int(start_offset)
    for idx in range(counts.shape[0]):
        offsets[idx + 1] = offsets[idx] + int(counts[idx])
    return offsets


def build_corner_distance_candidate_edges(
    corner_theta_a: np.ndarray,
    corner_theta_b: np.ndarray,
    corner_dir_a: np.ndarray,
    corner_dir_b: np.ndarray,
    corner_run_a: np.ndarray,
    corner_run_b: np.ndarray,
    corner_t_a: np.ndarray,
    corner_t_b: np.ndarray,
    score_run_rhos: np.ndarray,
    theta_bin_size: float,
    rho_bin_size: float,
    rho_min_bin: int,
    min_side_length: float,
    max_side_length: float,
    theta_rho_group_lookup: np.ndarray,
    group_offsets: np.ndarray,
    record_corner_idx: np.ndarray,
    record_side_idx: np.ndarray,
    record_dir: np.ndarray,
    record_turn_sign: np.ndarray,
    record_t: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Emit directed corner-side edges that pass lookup, orientation, and distance."""
    theta_a = np.ascontiguousarray(corner_theta_a, dtype=np.int64)
    theta_b = np.ascontiguousarray(corner_theta_b, dtype=np.int64)
    dir_a = np.ascontiguousarray(corner_dir_a, dtype=np.int8)
    dir_b = np.ascontiguousarray(corner_dir_b, dtype=np.int8)
    run_a = np.ascontiguousarray(corner_run_a, dtype=np.int64)
    run_b = np.ascontiguousarray(corner_run_b, dtype=np.int64)
    t_a = np.ascontiguousarray(corner_t_a, dtype=np.float64)
    t_b = np.ascontiguousarray(corner_t_b, dtype=np.float64)
    run_rhos = np.ascontiguousarray(score_run_rhos, dtype=np.float64)
    lookup = np.ascontiguousarray(theta_rho_group_lookup, dtype=np.int64)
    offsets = np.ascontiguousarray(group_offsets, dtype=np.int64)
    rec_corner = np.ascontiguousarray(record_corner_idx, dtype=np.int64)
    rec_side = np.ascontiguousarray(record_side_idx, dtype=np.int8)
    rec_dir = np.ascontiguousarray(record_dir, dtype=np.int8)
    rec_turn_sign = np.ascontiguousarray(record_turn_sign, dtype=np.int8)
    rec_t = np.ascontiguousarray(record_t, dtype=np.float64)

    corner_count = int(theta_a.shape[0])
    if (
        theta_b.shape[0] != corner_count
        or dir_a.shape[0] != corner_count
        or dir_b.shape[0] != corner_count
        or run_a.shape[0] != corner_count
        or run_b.shape[0] != corner_count
        or t_a.shape[0] != corner_count
        or t_b.shape[0] != corner_count
    ):
        raise ValueError("corner arrays must have equal length")
    if rho_bin_size <= 0.0:
        raise ValueError("rho_bin_size must be positive")
    if theta_bin_size <= 0.0:
        raise ValueError("theta_bin_size must be positive")
    if min_side_length < 0.0 or max_side_length < min_side_length:
        raise ValueError("invalid side length range")

    side_a_counts = np.empty(corner_count, dtype=np.int64)
    side_b_counts = np.empty(corner_count, dtype=np.int64)
    _count_corner_distance_candidate_edges(
        theta_a,
        theta_b,
        dir_a,
        dir_b,
        run_a,
        run_b,
        t_a,
        t_b,
        run_rhos,
        float(theta_bin_size),
        float(rho_bin_size),
        int(rho_min_bin),
        float(min_side_length),
        float(max_side_length),
        lookup,
        offsets,
        rec_corner,
        rec_side,
        rec_dir,
        rec_turn_sign,
        rec_t,
        side_a_counts,
        side_b_counts,
    )
    side_a_offsets = _prefix_counts(side_a_counts)
    side_b_offsets = _prefix_counts(side_b_counts, int(side_a_offsets[-1]))
    edge_count = int(side_b_offsets[-1])
    edge_from_corner = np.empty(edge_count, dtype=np.int64)
    edge_from_side = np.empty(edge_count, dtype=np.int8)
    edge_to_corner = np.empty(edge_count, dtype=np.int64)
    edge_to_side = np.empty(edge_count, dtype=np.int8)
    edge_distance = np.empty(edge_count, dtype=np.float64)
    _fill_corner_distance_candidate_edges(
        theta_a,
        theta_b,
        dir_a,
        dir_b,
        run_a,
        run_b,
        t_a,
        t_b,
        run_rhos,
        float(theta_bin_size),
        float(rho_bin_size),
        int(rho_min_bin),
        float(min_side_length),
        float(max_side_length),
        side_a_offsets,
        side_b_offsets,
        lookup,
        offsets,
        rec_corner,
        rec_side,
        rec_dir,
        rec_turn_sign,
        rec_t,
        edge_from_corner,
        edge_from_side,
        edge_to_corner,
        edge_to_side,
        edge_distance,
    )
    return (
        edge_from_corner,
        edge_from_side,
        edge_to_corner,
        edge_to_side,
        edge_distance,
        side_a_counts,
        side_b_counts,
    )


def build_corner_connection_edges_with_potential(
    corner_theta_a: np.ndarray,
    corner_theta_b: np.ndarray,
    corner_dir_a: np.ndarray,
    corner_dir_b: np.ndarray,
    corner_run_a: np.ndarray,
    corner_run_b: np.ndarray,
    corner_t_a: np.ndarray,
    corner_t_b: np.ndarray,
    score_run_rhos: np.ndarray,
    rho_bin_size: float,
    rho_min_bin: int,
    min_side_length: float,
    max_side_length: float,
    theta_rho_group_lookup: np.ndarray,
    group_offsets: np.ndarray,
    record_corner_idx: np.ndarray,
    record_side_idx: np.ndarray,
    record_dir: np.ndarray,
    record_turn_sign: np.ndarray,
    record_t: np.ndarray,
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
    band_half_width_px: float,
    alpha: float,
    *,
    rho_subdiv: int = 4,
    zero_eps: float = 1.0e-6,
    same_x_eps: float = 1.0e-6,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Emit directed corner-side edges that pass distance and potential checks."""
    theta_a = np.ascontiguousarray(corner_theta_a, dtype=np.int64)
    theta_b = np.ascontiguousarray(corner_theta_b, dtype=np.int64)
    dir_a = np.ascontiguousarray(corner_dir_a, dtype=np.int8)
    dir_b = np.ascontiguousarray(corner_dir_b, dtype=np.int8)
    run_a = np.ascontiguousarray(corner_run_a, dtype=np.int64)
    run_b = np.ascontiguousarray(corner_run_b, dtype=np.int64)
    t_a = np.ascontiguousarray(corner_t_a, dtype=np.float64)
    t_b = np.ascontiguousarray(corner_t_b, dtype=np.float64)
    run_rhos = np.ascontiguousarray(score_run_rhos, dtype=np.float64)
    lookup = np.ascontiguousarray(theta_rho_group_lookup, dtype=np.int64)
    offsets = np.ascontiguousarray(group_offsets, dtype=np.int64)
    rec_corner = np.ascontiguousarray(record_corner_idx, dtype=np.int64)
    rec_side = np.ascontiguousarray(record_side_idx, dtype=np.int8)
    rec_dir = np.ascontiguousarray(record_dir, dtype=np.int8)
    rec_turn_sign = np.ascontiguousarray(record_turn_sign, dtype=np.int8)
    rec_t = np.ascontiguousarray(record_t, dtype=np.float64)

    exp_theta_offsets = np.ascontiguousarray(expanded_theta_offsets, dtype=np.int64)
    exp_segment_ids = np.ascontiguousarray(expanded_segment_ids, dtype=np.int64)
    exp_delta_bins = np.ascontiguousarray(expanded_delta_bins, dtype=np.int64)
    exp_seam_signs = np.ascontiguousarray(expanded_seam_signs, dtype=np.int8)
    exp_lengths = np.ascontiguousarray(lengths, dtype=np.float64)
    exp_tolerance_bins = np.ascontiguousarray(tolerance_bins, dtype=np.int64)
    src_rho_bins = np.ascontiguousarray(source_rho_bins, dtype=np.int64)
    src_t0 = np.ascontiguousarray(source_t0, dtype=np.float64)
    src_t1 = np.ascontiguousarray(source_t1, dtype=np.float64)
    src_quality = np.ascontiguousarray(source_quality, dtype=np.float64)

    corner_count = int(theta_a.shape[0])
    if (
        theta_b.shape[0] != corner_count
        or dir_a.shape[0] != corner_count
        or dir_b.shape[0] != corner_count
        or run_a.shape[0] != corner_count
        or run_b.shape[0] != corner_count
        or t_a.shape[0] != corner_count
        or t_b.shape[0] != corner_count
    ):
        raise ValueError("corner arrays must have equal length")
    if rho_bin_size <= 0.0:
        raise ValueError("rho_bin_size must be positive")
    if theta_bin_size <= 0.0:
        raise ValueError("theta_bin_size must be positive")
    if min_side_length < 0.0 or max_side_length < min_side_length:
        raise ValueError("invalid side length range")
    if rho_subdiv < 1:
        rho_subdiv = 1

    max_records_per_theta = 1
    for theta_idx in range(exp_theta_offsets.shape[0] - 1):
        count = int(exp_theta_offsets[theta_idx + 1] - exp_theta_offsets[theta_idx])
        if count > max_records_per_theta:
            max_records_per_theta = count

    max_half_sub = int(
        math.ceil((float(band_half_width_px) / float(rho_bin_size)) * float(rho_subdiv))
    ) + ((int(rho_subdiv) + 1) // 2)
    if max_half_sub < 0:
        max_half_sub = 0
    rho_weight_lut = np.ascontiguousarray(build_rho_weight_lut(max_half_sub), dtype=np.float32)

    slope_floor = max(1.0e-4, 0.02 / float(max_side_length))
    flat_eps = 0.25 * slope_floor

    side_a_counts = np.empty(corner_count, dtype=np.int64)
    side_b_counts = np.empty(corner_count, dtype=np.int64)
    side_a_distance_candidate_counts = np.empty(corner_count, dtype=np.int64)
    side_b_distance_candidate_counts = np.empty(corner_count, dtype=np.int64)
    _count_corner_connection_edges_with_potential(
        theta_a,
        theta_b,
        dir_a,
        dir_b,
        run_a,
        run_b,
        t_a,
        t_b,
        run_rhos,
        float(rho_bin_size),
        int(rho_min_bin),
        float(min_side_length),
        float(max_side_length),
        lookup,
        offsets,
        rec_corner,
        rec_side,
        rec_dir,
        rec_turn_sign,
        rec_t,
        exp_theta_offsets,
        exp_segment_ids,
        exp_delta_bins,
        exp_seam_signs,
        exp_lengths,
        exp_tolerance_bins,
        src_rho_bins,
        src_t0,
        src_t1,
        src_quality,
        float(theta_bin_size),
        float(band_half_width_px),
        float(alpha),
        int(rho_subdiv),
        rho_weight_lut,
        float(slope_floor),
        float(flat_eps),
        float(zero_eps),
        float(same_x_eps),
        int(max_records_per_theta),
        side_a_counts,
        side_b_counts,
        side_a_distance_candidate_counts,
        side_b_distance_candidate_counts,
    )

    side_a_offsets = _prefix_counts(side_a_counts)
    side_b_offsets = _prefix_counts(side_b_counts, int(side_a_offsets[-1]))
    edge_count = int(side_b_offsets[-1])
    edge_from_corner = np.empty(edge_count, dtype=np.int64)
    edge_from_side = np.empty(edge_count, dtype=np.int8)
    edge_to_corner = np.empty(edge_count, dtype=np.int64)
    edge_to_side = np.empty(edge_count, dtype=np.int8)
    edge_distance = np.empty(edge_count, dtype=np.float64)
    edge_side_fill = np.empty(edge_count, dtype=np.float64)

    _fill_corner_connection_edges_with_potential(
        theta_a,
        theta_b,
        dir_a,
        dir_b,
        run_a,
        run_b,
        t_a,
        t_b,
        run_rhos,
        float(rho_bin_size),
        int(rho_min_bin),
        float(min_side_length),
        float(max_side_length),
        side_a_offsets,
        side_b_offsets,
        lookup,
        offsets,
        rec_corner,
        rec_side,
        rec_dir,
        rec_turn_sign,
        rec_t,
        exp_theta_offsets,
        exp_segment_ids,
        exp_delta_bins,
        exp_seam_signs,
        exp_lengths,
        exp_tolerance_bins,
        src_rho_bins,
        src_t0,
        src_t1,
        src_quality,
        float(theta_bin_size),
        float(band_half_width_px),
        float(alpha),
        int(rho_subdiv),
        rho_weight_lut,
        float(slope_floor),
        float(flat_eps),
        float(zero_eps),
        float(same_x_eps),
        int(max_records_per_theta),
        edge_from_corner,
        edge_from_side,
        edge_to_corner,
        edge_to_side,
        edge_distance,
        edge_side_fill,
    )

    return (
        edge_from_corner,
        edge_from_side,
        edge_to_corner,
        edge_to_side,
        edge_distance,
        edge_side_fill,
        side_a_counts,
        side_b_counts,
        side_a_distance_candidate_counts,
        side_b_distance_candidate_counts,
    )


_round_to_int_numba.compile((float64,))

_mapped_theta_dir_numba.compile((int64, int64, int64, int64))
_mapped_theta_dir_seam_numba.compile((int64, int64, int64, int64))
_project_side_rho_t_numba.compile((float64, float64, int64, float64, int64))

_rho_at_theta_numba.compile((float64, float64, int64, float64))

_t_at_theta_numba.compile((float64, float64, int64, float64))

_build_query_potential.compile(
    (
        int64,
        int64,
        I64_1D,
        I64_1D,
        I64_1D,
        I8_1D,
        F64_1D,
        I64_1D,
        I64_1D,
        F64_1D,
        F64_1D,
        F64_1D,
        float64,
        float64,
        float64,
        float64,
        int64,
        F32_2D,
        float64,
        float64,
        float64,
        I32_1D,
        I32_1D,
        F32_1D,
        F32_1D,
        F32_1D,
        I32_1D,
        I32_1D,
        F64_1D,
        F64_1D,
        F64_1D,
        F64_1D,
    )
)

_potential_value_at_t.compile(
    (
        F64_1D,
        F64_1D,
        F64_1D,
        F64_1D,
        int64,
        float64,
        float64,
    )
)

_candidate_seen_before.compile((int64, int64, int64, int64, I64_1D, I8_1D))

_corner_side_distance_candidate_count.compile(
    (
        int64,
        int64,
        int64,
        int64,
        int64,
        float64,
        int64,
        float64,
        float64,
        I64_2D,
        I64_1D,
        I64_1D,
        I8_1D,
        I8_1D,
        I8_1D,
        F64_1D,
    )
)

_fill_corner_side_distance_candidate_edges.compile(
    (
        int64,
        int64,
        int64,
        int64,
        int64,
        int64,
        float64,
        int64,
        float64,
        float64,
        int64,
        I64_2D,
        I64_1D,
        I64_1D,
        I8_1D,
        I8_1D,
        I8_1D,
        F64_1D,
        I64_1D,
        I8_1D,
        I64_1D,
        I8_1D,
        F64_1D,
    )
)

_count_corner_distance_candidate_edges.compile(
    (
        I64_1D,
        I64_1D,
        I8_1D,
        I8_1D,
        I64_1D,
        I64_1D,
        F64_1D,
        F64_1D,
        F64_1D,
        float64,
        float64,
        int64,
        float64,
        float64,
        I64_2D,
        I64_1D,
        I64_1D,
        I8_1D,
        I8_1D,
        I8_1D,
        F64_1D,
        I64_1D,
        I64_1D,
    )
)

_fill_corner_distance_candidate_edges.compile(
    (
        I64_1D,
        I64_1D,
        I8_1D,
        I8_1D,
        I64_1D,
        I64_1D,
        F64_1D,
        F64_1D,
        F64_1D,
        float64,
        float64,
        int64,
        float64,
        float64,
        I64_1D,
        I64_1D,
        I64_2D,
        I64_1D,
        I64_1D,
        I8_1D,
        I8_1D,
        I8_1D,
        F64_1D,
        I64_1D,
        I8_1D,
        I64_1D,
        I8_1D,
        F64_1D,
    )
)

_count_corner_side_potential_edges.compile(
    (
        int64,
        int64,
        int64,
        int64,
        int64,
        int64,
        float64,
        int64,
        float64,
        float64,
        I64_2D,
        I64_1D,
        I64_1D,
        I8_1D,
        I8_1D,
        I8_1D,
        F64_1D,
        I64_1D,
        I64_1D,
        I64_1D,
        I8_1D,
        F64_1D,
        I64_1D,
        I64_1D,
        F64_1D,
        F64_1D,
        F64_1D,
        float64,
        float64,
        float64,
        float64,
        int64,
        F32_2D,
        float64,
        float64,
        float64,
        float64,
        I32_1D,
        I32_1D,
        F32_1D,
        F32_1D,
        F32_1D,
        I32_1D,
        I32_1D,
        F64_1D,
        F64_1D,
        F64_1D,
        F64_1D,
    )
)

_fill_corner_side_potential_edges.compile(
    (
        int64,
        int64,
        int64,
        int64,
        int64,
        int64,
        float64,
        int64,
        float64,
        float64,
        int64,
        I64_2D,
        I64_1D,
        I64_1D,
        I8_1D,
        I8_1D,
        I8_1D,
        F64_1D,
        I64_1D,
        I64_1D,
        I64_1D,
        I8_1D,
        F64_1D,
        I64_1D,
        I64_1D,
        F64_1D,
        F64_1D,
        F64_1D,
        float64,
        float64,
        float64,
        float64,
        int64,
        F32_2D,
        float64,
        float64,
        float64,
        float64,
        I32_1D,
        I32_1D,
        F32_1D,
        F32_1D,
        F32_1D,
        I32_1D,
        I32_1D,
        F64_1D,
        F64_1D,
        F64_1D,
        F64_1D,
        I64_1D,
        I8_1D,
        I64_1D,
        I8_1D,
        F64_1D,
        F64_1D,
    )
)

_count_corner_connection_edges_with_potential.compile(
    (
        I64_1D,
        I64_1D,
        I8_1D,
        I8_1D,
        I64_1D,
        I64_1D,
        F64_1D,
        F64_1D,
        F64_1D,
        float64,
        int64,
        float64,
        float64,
        I64_2D,
        I64_1D,
        I64_1D,
        I8_1D,
        I8_1D,
        I8_1D,
        F64_1D,
        I64_1D,
        I64_1D,
        I64_1D,
        I8_1D,
        F64_1D,
        I64_1D,
        I64_1D,
        F64_1D,
        F64_1D,
        F64_1D,
        float64,
        float64,
        float64,
        int64,
        F32_2D,
        float64,
        float64,
        float64,
        float64,
        int64,
        I64_1D,
        I64_1D,
        I64_1D,
        I64_1D,
    )
)

_fill_corner_connection_edges_with_potential.compile(
    (
        I64_1D,
        I64_1D,
        I8_1D,
        I8_1D,
        I64_1D,
        I64_1D,
        F64_1D,
        F64_1D,
        F64_1D,
        float64,
        int64,
        float64,
        float64,
        I64_1D,
        I64_1D,
        I64_2D,
        I64_1D,
        I64_1D,
        I8_1D,
        I8_1D,
        I8_1D,
        F64_1D,
        I64_1D,
        I64_1D,
        I64_1D,
        I8_1D,
        F64_1D,
        I64_1D,
        I64_1D,
        F64_1D,
        F64_1D,
        F64_1D,
        float64,
        float64,
        float64,
        int64,
        F32_2D,
        float64,
        float64,
        float64,
        float64,
        int64,
        I64_1D,
        I8_1D,
        I64_1D,
        I8_1D,
        F64_1D,
        F64_1D,
    )
)

_expanded_corner_rho_range.compile(
    (
        I64_1D,
        I64_1D,
        I8_1D,
        I8_1D,
        I64_1D,
        I64_1D,
        F64_1D,
        F64_1D,
        F64_1D,
        int64,
        int64,
        int64,
        float64,
        float64,
        I64_1D,
        I64_1D,
    )
)

_count_expanded_corner_groups.compile(
    (
        I64_1D,
        I64_1D,
        I8_1D,
        I8_1D,
        I64_1D,
        I64_1D,
        F64_1D,
        F64_1D,
        F64_1D,
        int64,
        int64,
        int64,
        float64,
        float64,
        int64,
        I64_2D,
    )
)

_count_nonempty_expanded_corner_groups.compile((I64_2D,))

_prefix_expanded_corner_groups.compile(
    (
        I64_2D,
        I64_2D,
        I64_1D,
        I64_1D,
        I64_1D,
        int64,
    )
)

_fill_expanded_corner_lookup_records.compile(
    (
        I64_1D,
        I64_1D,
        I8_1D,
        I8_1D,
        I64_1D,
        I64_1D,
        F64_1D,
        F64_1D,
        F64_1D,
        int64,
        int64,
        int64,
        float64,
        float64,
        int64,
        I64_2D,
        I64_1D,
        I64_1D,
        I64_1D,
        I8_1D,
        I8_1D,
        I8_1D,
        F64_1D,
        F64_1D,
    )
)

_corner_side_has_candidate.compile(
    (
        int64,
        int64,
        int64,
        int64,
        int64,
        int64,
        I64_2D,
        I64_1D,
        I64_1D,
        I8_1D,
        I8_1D,
    )
)

_count_two_sided_corner_candidate_connections.compile(
    (
        I64_1D,
        I64_1D,
        I8_1D,
        I8_1D,
        I64_1D,
        I64_1D,
        F64_1D,
        float64,
        float64,
        int64,
        I64_2D,
        I64_1D,
        I64_1D,
        I8_1D,
        I8_1D,
        I8_1D,
        I8_1D,
        I64_1D,
        I64_1D,
    )
)
