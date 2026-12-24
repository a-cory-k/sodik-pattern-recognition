from __future__ import annotations

import math

import numpy as np
from numba import (
    boolean,
    float64,
    get_thread_id,
    get_num_threads,
    int8,
    int64,
    njit,
    prange,
    types,
)

F64_1D = float64[::1]
F64_2D = float64[:, :]
I64_1D = int64[::1]
I64_2D = int64[:, ::1]
I8_1D = int8[::1]
B1_1D = boolean[::1]


@njit(
    types.Tuple((I64_1D, B1_1D, B1_1D, F64_1D, F64_1D))(
        int64, float64, float64, float64
    ),
    cache=True,
)
def build_corner_delta_jobs(
    theta_count: int,
    theta_bin_size: float,
    min_angle: float,
    max_angle: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    half_delta = theta_count // 2
    delta_count = 0
    for k in range(half_delta, 0, -1):
        delta = float(k) * theta_bin_size
        same_allowed = min_angle <= delta <= max_angle
        opp_allowed = min_angle <= math.pi - delta <= max_angle
        if same_allowed or opp_allowed:
            delta_count += 1

    delta_ks = np.empty(delta_count, dtype=np.int64)
    same_allowed_values = np.empty(delta_count, dtype=np.bool_)
    opp_allowed_values = np.empty(delta_count, dtype=np.bool_)
    delta_cos_values = np.empty(delta_count, dtype=np.float64)
    delta_sin_values = np.empty(delta_count, dtype=np.float64)
    write_idx = 0
    for k in range(half_delta, 0, -1):
        delta = float(k) * theta_bin_size
        same_allowed = min_angle <= delta <= max_angle
        opp_allowed = min_angle <= math.pi - delta <= max_angle
        if same_allowed or opp_allowed:
            delta_ks[write_idx] = k
            same_allowed_values[write_idx] = same_allowed
            opp_allowed_values[write_idx] = opp_allowed
            delta_cos_values[write_idx] = math.cos(delta)
            delta_sin_values[write_idx] = math.sin(delta)
            write_idx += 1

    return (
        delta_ks,
        same_allowed_values,
        opp_allowed_values,
        delta_cos_values,
        delta_sin_values,
    )


@njit(cache=True)
def _repair_projected_order_by_start(
    keys: np.ndarray,
    ends: np.ndarray,
    ids: np.ndarray,
    count: int,
) -> int:
    moves = 0
    for i in range(1, count):
        key = keys[i]
        end = ends[i]
        interval_id = ids[i]
        j = i - 1
        while j >= 0 and keys[j] > key:
            keys[j + 1] = keys[j]
            ends[j + 1] = ends[j]
            ids[j + 1] = ids[j]
            moves += 1
            j -= 1
        keys[j + 1] = key
        ends[j + 1] = end
        ids[j + 1] = interval_id
    return moves


@njit(cache=True)
def _project_a_interval_keys(
    a_start: int,
    count: int,
    wrapped: bool,
    c: float,
    s: float,
    rhos: np.ndarray,
    t0: np.ndarray,
    t1: np.ndarray,
    keys: np.ndarray,
    ends: np.ndarray,
    ids: np.ndarray,
) -> None:
    sign = 1.0
    if wrapped:
        sign = -1.0

    for order_idx in range(count):
        interval_idx = a_start + ids[order_idx]
        p0 = sign * (rhos[interval_idx] * c + t0[interval_idx] * s)
        p1 = sign * (rhos[interval_idx] * c + t1[interval_idx] * s)
        if p0 <= p1:
            keys[order_idx] = p0
            ends[order_idx] = p1
        else:
            keys[order_idx] = p1
            ends[order_idx] = p0


@njit(cache=True)
def _initialize_projected_order_by_start(
    a_start: int,
    count: int,
    wrapped: bool,
    right_angle: bool,
    c: float,
    s: float,
    rhos: np.ndarray,
    t0: np.ndarray,
    t1: np.ndarray,
    keys: np.ndarray,
    ends: np.ndarray,
    ids: np.ndarray,
) -> int:
    sign = 1.0
    if wrapped:
        sign = -1.0

    for local_idx in range(count):
        ids[local_idx] = local_idx
        interval_idx = a_start + local_idx
        if right_angle:
            p0 = sign * t0[interval_idx]
            p1 = sign * t1[interval_idx]
        else:
            p0 = sign * (rhos[interval_idx] * c + t0[interval_idx] * s)
            p1 = sign * (rhos[interval_idx] * c + t1[interval_idx] * s)
        if p0 <= p1:
            keys[local_idx] = p0
            ends[local_idx] = p1
        else:
            keys[local_idx] = p1
            ends[local_idx] = p0

    return _repair_projected_order_by_start(keys, ends, ids, count)


@njit(cache=True)
def _count_theta_pair_intersections(
    a_start: int,
    a_count: int,
    b_start: int,
    b_count: int,
    wrapped: bool,
    same_allowed: bool,
    opp_allowed: bool,
    c: float,
    s: float,
    rhos: np.ndarray,
    t0: np.ndarray,
    t1: np.ndarray,
    dirs: np.ndarray,
    keys: np.ndarray,
    ends: np.ndarray,
    ids: np.ndarray,
    active_order_ids: np.ndarray,
) -> tuple[int, int, int, int]:
    if a_count <= 0 or b_count <= 0:
        return 0, 0, 0, 0
    if s == 0.0:
        return 0, 0, 0, 0

    active_count = 0
    next_a = 0
    pp_count = 0
    mm_count = 0
    pm_count = 0
    mp_count = 0

    for local_b in range(b_count):
        b_idx = b_start + local_b
        rho_b = rhos[b_idx]

        while next_a < a_count and keys[next_a] <= rho_b:
            if ends[next_a] >= rho_b:
                active_order_ids[active_count] = next_a
                active_count += 1
            next_a += 1

        b_dir = int(dirs[b_idx])
        if wrapped:
            b_dir = -b_dir
        b_t0 = t0[b_idx]
        b_t1 = t1[b_idx]

        active_pos = 0
        while active_pos < active_count:
            order_idx = active_order_ids[active_pos]
            if ends[order_idx] < rho_b:
                active_count -= 1
                active_order_ids[active_pos] = active_order_ids[active_count]
                continue

            a_idx = a_start + ids[order_idx]
            a_dir = int(dirs[a_idx])
            if (a_dir == b_dir and not same_allowed) or (
                a_dir != b_dir and not opp_allowed
            ):
                active_pos += 1
                continue

            rho_a = rhos[a_idx]
            rho_sign = 1.0
            if wrapped:
                rho_sign = -1.0
            t_a = (rho_sign * rho_b - c * rho_a) / s
            if t_a < t0[a_idx] or t_a > t1[a_idx]:
                active_pos += 1
                continue

            t_b = (c * rho_b - rho_sign * rho_a) / s
            if t_b < b_t0 or t_b > b_t1:
                active_pos += 1
                continue

            if a_dir > 0:
                if b_dir > 0:
                    pp_count += 1
                else:
                    pm_count += 1
            else:
                if b_dir > 0:
                    mp_count += 1
                else:
                    mm_count += 1
            active_pos += 1

    return pp_count, mm_count, pm_count, mp_count


@njit(cache=True)
def _fill_theta_pair_intersections(
    theta_a: int,
    theta_b: int,
    a_start: int,
    a_count: int,
    b_start: int,
    b_count: int,
    wrapped: bool,
    same_allowed: bool,
    opp_allowed: bool,
    c: float,
    s: float,
    rhos: np.ndarray,
    t0: np.ndarray,
    t1: np.ndarray,
    dirs: np.ndarray,
    value_offsets: np.ndarray,
    values: np.ndarray,
    t_sample_bin_size: float,
    keys: np.ndarray,
    ends: np.ndarray,
    ids: np.ndarray,
    active_order_ids: np.ndarray,
    write_idx: int,
    out_theta_a: np.ndarray,
    out_theta_b: np.ndarray,
    out_rho_a: np.ndarray,
    out_rho_b: np.ndarray,
    out_t_a: np.ndarray,
    out_t_b: np.ndarray,
    out_dir_a: np.ndarray,
    out_dir_b: np.ndarray,
    out_scores: np.ndarray,
) -> int:
    if a_count <= 0 or b_count <= 0:
        return write_idx
    if s == 0.0:
        return write_idx

    active_count = 0
    next_a = 0
    rho_sign = 1.0
    if wrapped:
        rho_sign = -1.0

    for local_b in range(b_count):
        b_idx = b_start + local_b
        rho_b = rhos[b_idx]

        while next_a < a_count and keys[next_a] <= rho_b:
            if ends[next_a] >= rho_b:
                active_order_ids[active_count] = next_a
                active_count += 1
            next_a += 1

        b_dir = int(dirs[b_idx])
        if wrapped:
            b_dir = -b_dir
        b_t0 = t0[b_idx]
        b_t1 = t1[b_idx]

        active_pos = 0
        while active_pos < active_count:
            order_idx = active_order_ids[active_pos]
            if ends[order_idx] < rho_b:
                active_count -= 1
                active_order_ids[active_pos] = active_order_ids[active_count]
                continue

            a_idx = a_start + ids[order_idx]
            a_dir = int(dirs[a_idx])
            if (a_dir == b_dir and not same_allowed) or (
                a_dir != b_dir and not opp_allowed
            ):
                active_pos += 1
                continue

            rho_a = rhos[a_idx]
            t_a = (rho_sign * rho_b - c * rho_a) / s
            if t_a < t0[a_idx] or t_a > t1[a_idx]:
                active_pos += 1
                continue

            t_b = (c * rho_b - rho_sign * rho_a) / s
            if t_b < b_t0 or t_b > b_t1:
                active_pos += 1
                continue

            out_theta_a[write_idx] = theta_a
            out_theta_b[write_idx] = theta_b
            out_rho_a[write_idx] = rho_a
            out_rho_b[write_idx] = rho_b
            out_t_a[write_idx] = t_a
            out_t_b[write_idx] = t_b
            out_dir_a[write_idx] = a_dir
            out_dir_b[write_idx] = b_dir
            out_scores[write_idx] = _lookup_run_value(
                a_idx, t_a, t0, value_offsets, values, t_sample_bin_size
            ) + _lookup_run_value(
                b_idx, t_b, t0, value_offsets, values, t_sample_bin_size
            )
            write_idx += 1
            active_pos += 1

    return write_idx


@njit(cache=True)
def _lookup_run_value(
    run_idx: int,
    t: float,
    t0: np.ndarray,
    value_offsets: np.ndarray,
    values: np.ndarray,
    t_sample_bin_size: float,
) -> float:
    value_start = int(value_offsets[run_idx])
    if run_idx + 1 < value_offsets.shape[0]:
        value_end = int(value_offsets[run_idx + 1])
    else:
        value_end = int(values.shape[0])
    count = value_end - value_start
    if count <= 0:
        return 0.0
    if t_sample_bin_size <= 0.0:
        return 0.0
    local_idx = int(math.floor((t - t0[run_idx]) / t_sample_bin_size))
    if local_idx < 0:
        local_idx = 0
    elif local_idx >= count:
        local_idx = count - 1
    return float(values[value_start + local_idx])


@njit(
    types.Tuple((
        int64, int64, int64, int64, int64, int64,
        int64, int64, int64, int64,
    ))(
        I64_1D,
        F64_1D,
        F64_1D,
        F64_1D,
        I8_1D,
        I64_1D,
        B1_1D,
        B1_1D,
        F64_1D,
        F64_1D,
        I64_2D,
        F64_2D,
        F64_2D,
        I64_2D,
        I64_2D,
        I64_1D,
    ),
    cache=True,
    parallel=True,
)
def run_corner_angle_generation(
    interval_theta_offsets: np.ndarray,
    rhos: np.ndarray,
    t0: np.ndarray,
    t1: np.ndarray,
    dirs: np.ndarray,
    delta_ks: np.ndarray,
    delta_same_allowed: np.ndarray,
    delta_opp_allowed: np.ndarray,
    delta_cos: np.ndarray,
    delta_sin: np.ndarray,
    scratch_ids: np.ndarray,
    scratch_starts: np.ndarray,
    scratch_ends: np.ndarray,
    scratch_active_order_ids: np.ndarray,
    scratch_counts: np.ndarray,
    theta_corner_counts: np.ndarray,
) -> tuple[int, int, int, int, int, int, int, int, int, int]:
    """Run the outer theta/delta corner loop and keep A intervals sorted.

    Return values are diagnostic counts for the not-yet-filled rhoA/rhoB sweep:
    processed pairs, projected A interval visits, B interval visits, same
    polarity interval-pair count, opposite polarity interval-pair count, and
    insertion repair moves.
    """
    theta_count = interval_theta_offsets.shape[0] - 1
    for thread_idx in range(scratch_counts.shape[0]):
        for count_idx in range(10):
            scratch_counts[thread_idx, count_idx] = 0
    for theta_idx in range(theta_count):
        theta_corner_counts[theta_idx] = 0

    for theta_a in prange(theta_count):
        a_start = interval_theta_offsets[theta_a]
        a_end = interval_theta_offsets[theta_a + 1]
        a_count = a_end - a_start
        if a_count <= 0:
            continue

        thread_id = get_thread_id()
        ids = scratch_ids[thread_id]
        keys = scratch_starts[thread_id]
        ends = scratch_ends[thread_id]
        active_order_ids = scratch_active_order_ids[thread_id]

        a_plus = 0
        a_minus = 0
        for idx in range(a_start, a_end):
            if dirs[idx] > 0:
                a_plus += 1
            else:
                a_minus += 1

        local_pair_count = 0
        local_projected_count = 0
        local_b_count = 0
        local_same_count = 0
        local_opp_count = 0
        local_move_count = 0
        local_pp_count = 0
        local_mm_count = 0
        local_pm_count = 0
        local_mp_count = 0

        first_q = 0
        if (
            delta_ks.shape[0] > 0
            and theta_count % 2 == 0
            and delta_ks[0] == theta_count // 2
            and theta_a >= theta_count // 2
        ):
            first_q = 1
        if first_q >= delta_ks.shape[0]:
            continue

        first_k = delta_ks[first_q]
        first_theta_b = theta_a + first_k
        first_wrapped = False
        if first_theta_b >= theta_count:
            first_theta_b -= theta_count
            first_wrapped = True
        local_move_count += _initialize_projected_order_by_start(
            a_start,
            a_count,
            first_wrapped,
            theta_count % 2 == 0 and first_k == theta_count // 2,
            delta_cos[first_q],
            delta_sin[first_q],
            rhos,
            t0,
            t1,
            keys,
            ends,
            ids,
        )

        for q in range(first_q, delta_ks.shape[0]):
            k = delta_ks[q]
            theta_b = theta_a + k
            wrapped = False
            if theta_b >= theta_count:
                theta_b -= theta_count
                wrapped = True

            if (
                theta_count % 2 == 0
                and k == theta_count // 2
                and theta_a >= theta_count // 2
            ):
                continue

            same_allowed = delta_same_allowed[q]
            opp_allowed = delta_opp_allowed[q]
            if not same_allowed and not opp_allowed:
                continue

            b_start = interval_theta_offsets[theta_b]
            b_end = interval_theta_offsets[theta_b + 1]
            b_count = b_end - b_start
            if b_count <= 0:
                continue

            c = delta_cos[q]
            s = delta_sin[q]
            if q != first_q:
                _project_a_interval_keys(
                    a_start, a_count, wrapped, c, s, rhos, t0, t1, keys, ends, ids
                )
                local_move_count += _repair_projected_order_by_start(
                    keys, ends, ids, a_count
                )

            b_plus = 0
            b_minus = 0
            for idx in range(b_start, b_end):
                if dirs[idx] > 0:
                    b_plus += 1
                else:
                    b_minus += 1
            if wrapped:
                tmp_count = b_plus
                b_plus = b_minus
                b_minus = tmp_count

            local_pair_count += 1
            local_projected_count += a_count
            local_b_count += b_count
            if same_allowed:
                local_same_count += a_plus * b_plus + a_minus * b_minus
            if opp_allowed:
                local_opp_count += a_plus * b_minus + a_minus * b_plus
            pp_count, mm_count, pm_count, mp_count = _count_theta_pair_intersections(
                a_start,
                a_count,
                b_start,
                b_count,
                wrapped,
                same_allowed,
                opp_allowed,
                c,
                s,
                rhos,
                t0,
                t1,
                dirs,
                keys,
                ends,
                ids,
                active_order_ids,
            )
            local_pp_count += pp_count
            local_mm_count += mm_count
            local_pm_count += pm_count
            local_mp_count += mp_count

        scratch_counts[thread_id, 0] += local_pair_count
        scratch_counts[thread_id, 1] += local_projected_count
        scratch_counts[thread_id, 2] += local_b_count
        scratch_counts[thread_id, 3] += local_same_count
        scratch_counts[thread_id, 4] += local_opp_count
        scratch_counts[thread_id, 5] += local_move_count
        scratch_counts[thread_id, 6] += local_pp_count
        scratch_counts[thread_id, 7] += local_mm_count
        scratch_counts[thread_id, 8] += local_pm_count
        scratch_counts[thread_id, 9] += local_mp_count
        theta_corner_counts[theta_a] = (
            local_pp_count + local_mm_count + local_pm_count + local_mp_count
        )

    processed_pairs = 0
    projected_count = 0
    b_interval_count = 0
    same_count = 0
    opp_count = 0
    move_count = 0
    pp_count = 0
    mm_count = 0
    pm_count = 0
    mp_count = 0
    for thread_idx in range(scratch_counts.shape[0]):
        processed_pairs += scratch_counts[thread_idx, 0]
        projected_count += scratch_counts[thread_idx, 1]
        b_interval_count += scratch_counts[thread_idx, 2]
        same_count += scratch_counts[thread_idx, 3]
        opp_count += scratch_counts[thread_idx, 4]
        move_count += scratch_counts[thread_idx, 5]
        pp_count += scratch_counts[thread_idx, 6]
        mm_count += scratch_counts[thread_idx, 7]
        pm_count += scratch_counts[thread_idx, 8]
        mp_count += scratch_counts[thread_idx, 9]

    return (
        processed_pairs,
        projected_count,
        b_interval_count,
        same_count,
        opp_count,
        move_count,
        pp_count,
        mm_count,
        pm_count,
        mp_count,
    )


@njit(cache=True, parallel=True)
def fill_corner_angle_generation(
    interval_theta_offsets: np.ndarray,
    rhos: np.ndarray,
    t0: np.ndarray,
    t1: np.ndarray,
    dirs: np.ndarray,
    value_offsets: np.ndarray,
    values: np.ndarray,
    t_sample_bin_size: float,
    delta_ks: np.ndarray,
    delta_same_allowed: np.ndarray,
    delta_opp_allowed: np.ndarray,
    delta_cos: np.ndarray,
    delta_sin: np.ndarray,
    theta_corner_offsets: np.ndarray,
    scratch_ids: np.ndarray,
    scratch_starts: np.ndarray,
    scratch_ends: np.ndarray,
    scratch_active_order_ids: np.ndarray,
    out_theta_a: np.ndarray,
    out_theta_b: np.ndarray,
    out_rho_a: np.ndarray,
    out_rho_b: np.ndarray,
    out_t_a: np.ndarray,
    out_t_b: np.ndarray,
    out_dir_a: np.ndarray,
    out_dir_b: np.ndarray,
    out_scores: np.ndarray,
) -> None:
    theta_count = interval_theta_offsets.shape[0] - 1

    for theta_a in prange(theta_count):
        a_start = interval_theta_offsets[theta_a]
        a_end = interval_theta_offsets[theta_a + 1]
        a_count = a_end - a_start
        if a_count <= 0:
            continue

        thread_id = get_thread_id()
        ids = scratch_ids[thread_id]
        keys = scratch_starts[thread_id]
        ends = scratch_ends[thread_id]
        active_order_ids = scratch_active_order_ids[thread_id]

        first_q = 0
        if (
            delta_ks.shape[0] > 0
            and theta_count % 2 == 0
            and delta_ks[0] == theta_count // 2
            and theta_a >= theta_count // 2
        ):
            first_q = 1
        if first_q >= delta_ks.shape[0]:
            continue

        first_k = delta_ks[first_q]
        first_theta_b = theta_a + first_k
        first_wrapped = False
        if first_theta_b >= theta_count:
            first_theta_b -= theta_count
            first_wrapped = True
        _initialize_projected_order_by_start(
            a_start,
            a_count,
            first_wrapped,
            theta_count % 2 == 0 and first_k == theta_count // 2,
            delta_cos[first_q],
            delta_sin[first_q],
            rhos,
            t0,
            t1,
            keys,
            ends,
            ids,
        )

        write_idx = theta_corner_offsets[theta_a]
        for q in range(first_q, delta_ks.shape[0]):
            k = delta_ks[q]
            theta_b = theta_a + k
            wrapped = False
            if theta_b >= theta_count:
                theta_b -= theta_count
                wrapped = True

            if (
                theta_count % 2 == 0
                and k == theta_count // 2
                and theta_a >= theta_count // 2
            ):
                continue

            same_allowed = delta_same_allowed[q]
            opp_allowed = delta_opp_allowed[q]
            if not same_allowed and not opp_allowed:
                continue

            b_start = interval_theta_offsets[theta_b]
            b_end = interval_theta_offsets[theta_b + 1]
            b_count = b_end - b_start
            if b_count <= 0:
                continue

            c = delta_cos[q]
            s = delta_sin[q]
            if q != first_q:
                _project_a_interval_keys(
                    a_start, a_count, wrapped, c, s, rhos, t0, t1, keys, ends, ids
                )
                _repair_projected_order_by_start(keys, ends, ids, a_count)

            write_idx = _fill_theta_pair_intersections(
                theta_a,
                theta_b,
                a_start,
                a_count,
                b_start,
                b_count,
                wrapped,
                same_allowed,
                opp_allowed,
                c,
                s,
                rhos,
                t0,
                t1,
                dirs,
                value_offsets,
                values,
                t_sample_bin_size,
                keys,
                ends,
                ids,
                active_order_ids,
                write_idx,
                out_theta_a,
                out_theta_b,
                out_rho_a,
                out_rho_b,
                out_t_a,
                out_t_b,
                out_dir_a,
                out_dir_b,
                out_scores,
            )


def count_corner_angle_generation_work(
    theta_offsets: np.ndarray,
    rho_offsets: np.ndarray,
    run_rhos: np.ndarray,
    run_t0: np.ndarray,
    run_t1: np.ndarray,
    dirs: np.ndarray,
    value_offsets: np.ndarray,
    values: np.ndarray,
    t_sample_bin_size: float,
    theta_bin_size: float,
    min_angle: float,
    max_angle: float,
):
    interval_theta_offsets = np.empty(theta_offsets.shape[0], dtype=np.int64)
    for theta_idx in range(theta_offsets.shape[0] - 1):
        group_idx = int(theta_offsets[theta_idx])
        interval_theta_offsets[theta_idx] = int(rho_offsets[group_idx])
    interval_theta_offsets[theta_offsets.shape[0] - 1] = int(rho_offsets[-1])

    delta_ks, same_allowed, opp_allowed, delta_cos, delta_sin = build_corner_delta_jobs(
        interval_theta_offsets.shape[0] - 1,
        float(theta_bin_size),
        float(min_angle),
        float(max_angle),
    )

    interval_counts = np.diff(interval_theta_offsets)
    max_intervals_per_theta = int(np.max(interval_counts)) if interval_counts.size else 0
    thread_count = get_num_threads()
    scratch_width = max(1, max_intervals_per_theta)
    scratch_ids = np.empty((thread_count, scratch_width), dtype=np.int64)
    scratch_starts = np.empty((thread_count, scratch_width), dtype=np.float64)
    scratch_ends = np.empty((thread_count, scratch_width), dtype=np.float64)
    scratch_active_order_ids = np.empty((thread_count, scratch_width), dtype=np.int64)
    scratch_counts = np.empty((thread_count, 10), dtype=np.int64)
    theta_corner_counts = np.empty(interval_theta_offsets.shape[0] - 1, dtype=np.int64)

    (
        processed_pairs,
        projected_count,
        b_count,
        same_count,
        opp_count,
        move_count,
        pp_count,
        mm_count,
        pm_count,
        mp_count,
    ) = run_corner_angle_generation(
        interval_theta_offsets,
        run_rhos,
        run_t0,
        run_t1,
        dirs,
        delta_ks,
        same_allowed,
        opp_allowed,
        delta_cos,
        delta_sin,
        scratch_ids,
        scratch_starts,
        scratch_ends,
        scratch_active_order_ids,
        scratch_counts,
        theta_corner_counts,
    )

    theta_corner_offsets = np.empty(theta_corner_counts.shape[0] + 1, dtype=np.int64)
    theta_corner_offsets[0] = 0
    for theta_idx in range(theta_corner_counts.shape[0]):
        theta_corner_offsets[theta_idx + 1] = (
            theta_corner_offsets[theta_idx] + theta_corner_counts[theta_idx]
        )
    corner_count = int(theta_corner_offsets[theta_corner_counts.shape[0]])

    corner_theta_a = np.empty(corner_count, dtype=np.int64)
    corner_theta_b = np.empty(corner_count, dtype=np.int64)
    corner_rho_a = np.empty(corner_count, dtype=np.float64)
    corner_rho_b = np.empty(corner_count, dtype=np.float64)
    corner_t_a = np.empty(corner_count, dtype=np.float64)
    corner_t_b = np.empty(corner_count, dtype=np.float64)
    corner_dir_a = np.empty(corner_count, dtype=np.int8)
    corner_dir_b = np.empty(corner_count, dtype=np.int8)
    corner_scores = np.empty(corner_count, dtype=np.float64)

    fill_corner_angle_generation(
        interval_theta_offsets,
        run_rhos,
        run_t0,
        run_t1,
        dirs,
        value_offsets,
        values,
        t_sample_bin_size,
        delta_ks,
        same_allowed,
        opp_allowed,
        delta_cos,
        delta_sin,
        theta_corner_offsets,
        scratch_ids,
        scratch_starts,
        scratch_ends,
        scratch_active_order_ids,
        corner_theta_a,
        corner_theta_b,
        corner_rho_a,
        corner_rho_b,
        corner_t_a,
        corner_t_b,
        corner_dir_a,
        corner_dir_b,
        corner_scores,
    )

    return (
        int(run_rhos.shape[0]),
        int(max_intervals_per_theta),
        int(delta_ks.shape[0]),
        int(processed_pairs),
        int(projected_count),
        int(b_count),
        int(same_count + opp_count),
        int(move_count),
        int(pp_count + mm_count + pm_count + mp_count),
        int(pp_count),
        int(mm_count),
        int(pm_count),
        int(mp_count),
        theta_corner_offsets,
        corner_theta_a,
        corner_theta_b,
        corner_rho_a,
        corner_rho_b,
        corner_t_a,
        corner_t_b,
        corner_dir_a,
        corner_dir_b,
        corner_scores,
    )

_repair_projected_order_by_start.compile((F64_1D, F64_1D, I64_1D, int64))

_project_a_interval_keys.compile(
    (
        int64,
        int64,
        boolean,
        float64,
        float64,
        F64_1D,
        F64_1D,
        F64_1D,
        F64_1D,
        F64_1D,
        I64_1D,
    )
)
