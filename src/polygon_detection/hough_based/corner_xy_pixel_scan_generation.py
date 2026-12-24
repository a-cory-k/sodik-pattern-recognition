from __future__ import annotations

import math

import numpy as np
from numba import get_num_threads, get_thread_id, njit, prange

from .corner_angle_generation import (
    _initialize_projected_order_by_start,
    _project_a_interval_keys,
    _repair_projected_order_by_start,
    build_corner_delta_jobs,
)


@njit(cache=True)
def _xy_bin(value: float, bin_size: float) -> int:
    return int(math.floor(float(value) / bin_size + 0.5))


@njit(cache=True)
def _direction_channel(theta_idx: int, direction: int) -> int:
    sign_idx = 0
    if direction < 0:
        sign_idx = 1
    return int(theta_idx) * 2 + sign_idx


@njit(cache=True)
def _channel_theta(channel: int) -> int:
    return int(channel) // 2


@njit(cache=True)
def _channel_dir(channel: int) -> int:
    if (int(channel) & 1) != 0:
        return -1
    return 1


@njit(cache=True)
def _set_touched_pixel(
    thread_pixel_stamps: np.ndarray,
    thread_touched_pixels: np.ndarray,
    thread_touched_counts: np.ndarray,
    thread_id: int,
    pixel_idx: int,
    stamp: int,
) -> None:
    if int(thread_pixel_stamps[thread_id, pixel_idx]) == stamp:
        return
    thread_pixel_stamps[thread_id, pixel_idx] = stamp
    touched_idx = int(thread_touched_counts[thread_id])
    thread_touched_pixels[thread_id, touched_idx] = pixel_idx
    thread_touched_counts[thread_id] = touched_idx + 1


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
    if count <= 0 or t_sample_bin_size <= 0.0:
        return 0.0
    if count == 1:
        return float(values[value_start])

    sample_pos = (t - float(t0[run_idx])) / t_sample_bin_size
    if sample_pos <= 0.0:
        return float(values[value_start])
    max_sample_pos = float(count - 1)
    if sample_pos >= max_sample_pos:
        return float(values[value_start + count - 1])

    local_idx = int(math.floor(sample_pos))
    fraction = sample_pos - float(local_idx)
    left = float(values[value_start + local_idx])
    right = float(values[value_start + local_idx + 1])
    return left + (right - left) * fraction


@njit(cache=True, parallel=True)
def _generate_xy_touched_pixel_threads(
    interval_theta_offsets: np.ndarray,
    rhos: np.ndarray,
    t0: np.ndarray,
    t1: np.ndarray,
    dirs: np.ndarray,
    theta_bin_size: float,
    xy_bin_size: float,
    grid_width: int,
    grid_height: int,
    delta_ks: np.ndarray,
    delta_same_allowed: np.ndarray,
    delta_opp_allowed: np.ndarray,
    delta_cos: np.ndarray,
    delta_sin: np.ndarray,
    scratch_ids: np.ndarray,
    scratch_starts: np.ndarray,
    scratch_ends: np.ndarray,
    scratch_active_order_ids: np.ndarray,
    thread_pixel_stamps: np.ndarray,
    thread_touched_pixels: np.ndarray,
    thread_touched_counts: np.ndarray,
    stamp: int,
    scratch_counts: np.ndarray,
) -> tuple[int, int, int, int, int, int, int, int, int]:
    theta_count = interval_theta_offsets.shape[0] - 1

    for thread_idx in prange(thread_touched_counts.shape[0]):
        thread_touched_counts[thread_idx] = 0
        for count_idx in range(9):
            scratch_counts[thread_idx, count_idx] = 0

    for theta_a in prange(theta_count):
        a_start = int(interval_theta_offsets[theta_a])
        a_end = int(interval_theta_offsets[theta_a + 1])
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

        first_k = int(delta_ks[first_q])
        first_theta_b = theta_a + first_k
        first_wrapped = False
        if first_theta_b >= theta_count:
            first_theta_b -= theta_count
            first_wrapped = True
        initial_move_count = _initialize_projected_order_by_start(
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

        cos_a = math.cos(float(theta_a) * theta_bin_size)
        sin_a = math.sin(float(theta_a) * theta_bin_size)
        tangent_a_x = -sin_a
        tangent_a_y = cos_a

        local_pair_count = 0
        local_projected_count = 0
        local_b_count = 0
        local_polarity_count = 0
        local_move_count = initial_move_count
        local_intersection_count = 0
        local_in_bounds_count = 0
        local_touched_hits = 0
        local_skipped_outside = 0

        for q in range(first_q, delta_ks.shape[0]):
            k = int(delta_ks[q])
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

            same_allowed = bool(delta_same_allowed[q])
            opp_allowed = bool(delta_opp_allowed[q])
            if not same_allowed and not opp_allowed:
                continue

            b_start = int(interval_theta_offsets[theta_b])
            b_end = int(interval_theta_offsets[theta_b + 1])
            b_count = b_end - b_start
            if b_count <= 0:
                continue

            c = float(delta_cos[q])
            s = float(delta_sin[q])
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
                local_polarity_count += a_plus * b_plus + a_minus * b_minus
            if opp_allowed:
                local_polarity_count += a_plus * b_minus + a_minus * b_plus

            active_count = 0
            next_a = 0
            rho_sign = 1.0
            if wrapped:
                rho_sign = -1.0

            for local_b in range(b_count):
                b_idx = b_start + local_b
                b_rho = float(rhos[b_idx])

                while next_a < a_count and keys[next_a] <= b_rho:
                    if ends[next_a] >= b_rho:
                        active_order_ids[active_count] = next_a
                        active_count += 1
                    next_a += 1

                b_dir = int(dirs[b_idx])
                if wrapped:
                    b_dir = -b_dir
                b_t0 = float(t0[b_idx])
                b_t1 = float(t1[b_idx])

                active_pos = 0
                while active_pos < active_count:
                    order_idx = int(active_order_ids[active_pos])
                    if ends[order_idx] < b_rho:
                        active_count -= 1
                        active_order_ids[active_pos] = active_order_ids[active_count]
                        continue

                    a_idx = a_start + int(ids[order_idx])
                    a_dir = int(dirs[a_idx])
                    if (a_dir == b_dir and not same_allowed) or (
                        a_dir != b_dir and not opp_allowed
                    ):
                        active_pos += 1
                        continue

                    a_rho = float(rhos[a_idx])
                    a_t = (rho_sign * b_rho - c * a_rho) / s
                    if a_t < t0[a_idx] or a_t > t1[a_idx]:
                        active_pos += 1
                        continue

                    b_t = (c * b_rho - rho_sign * a_rho) / s
                    if b_t < b_t0 or b_t > b_t1:
                        active_pos += 1
                        continue

                    local_intersection_count += 1
                    x = a_rho * cos_a + a_t * tangent_a_x
                    y = a_rho * sin_a + a_t * tangent_a_y
                    x_bin = _xy_bin(x, xy_bin_size)
                    y_bin = _xy_bin(y, xy_bin_size)
                    if (
                        x_bin < 0
                        or x_bin >= grid_width
                        or y_bin < 0
                        or y_bin >= grid_height
                    ):
                        local_skipped_outside += 1
                        active_pos += 1
                        continue

                    pixel_idx = y_bin * grid_width + x_bin
                    _set_touched_pixel(
                        thread_pixel_stamps,
                        thread_touched_pixels,
                        thread_touched_counts,
                        thread_id,
                        pixel_idx,
                        stamp,
                    )
                    local_in_bounds_count += 1
                    local_touched_hits += 1
                    active_pos += 1

        scratch_counts[thread_id, 0] += local_pair_count
        scratch_counts[thread_id, 1] += local_projected_count
        scratch_counts[thread_id, 2] += local_b_count
        scratch_counts[thread_id, 3] += local_polarity_count
        scratch_counts[thread_id, 4] += local_move_count
        scratch_counts[thread_id, 5] += local_intersection_count
        scratch_counts[thread_id, 6] += local_in_bounds_count
        scratch_counts[thread_id, 7] += local_touched_hits
        scratch_counts[thread_id, 8] += local_skipped_outside

    totals = np.zeros(9, dtype=np.int64)
    for thread_idx in range(scratch_counts.shape[0]):
        for count_idx in range(9):
            totals[count_idx] += scratch_counts[thread_idx, count_idx]
    return (
        int(totals[0]),
        int(totals[1]),
        int(totals[2]),
        int(totals[3]),
        int(totals[4]),
        int(totals[5]),
        int(totals[6]),
        int(totals[7]),
        int(totals[8]),
    )


@njit(cache=True)
def _reduce_touched_pixel_counts(
    thread_touched_pixels: np.ndarray,
    thread_touched_counts: np.ndarray,
    pixel_counts: np.ndarray,
) -> int:
    for thread_idx in range(thread_touched_pixels.shape[0]):
        touched_count = int(thread_touched_counts[thread_idx])
        for pos in range(touched_count):
            pixel_idx = int(thread_touched_pixels[thread_idx, pos])
            pixel_counts[pixel_idx] = 1

    total = 0
    for pixel_idx in range(pixel_counts.shape[0]):
        total += int(pixel_counts[pixel_idx])
    return total


@njit(cache=True)
def _fill_touched_pixel_list(
    pixel_counts: np.ndarray,
    pixel_offsets: np.ndarray,
    touched_pixels: np.ndarray,
) -> None:
    write_idx = 0
    pixel_offsets[0] = 0
    for pixel_idx in range(pixel_counts.shape[0]):
        if int(pixel_counts[pixel_idx]) != 0:
            touched_pixels[write_idx] = pixel_idx
            write_idx += 1
        pixel_offsets[pixel_idx + 1] = write_idx


@njit(cache=True)
def _fill_sampled_score_rho_lookup(
    score_theta_offsets: np.ndarray,
    score_rhos: np.ndarray,
    rho_bin_size: float,
    rho_min_bin: int,
    lookup: np.ndarray,
) -> None:
    theta_count = score_theta_offsets.shape[0] - 1
    for theta_idx in range(theta_count):
        start = int(score_theta_offsets[theta_idx])
        end = int(score_theta_offsets[theta_idx + 1])
        for rho_idx in range(start, end):
            rho_bin = int(math.floor(float(score_rhos[rho_idx]) / rho_bin_size + 0.5))
            local = rho_bin - rho_min_bin
            if local >= 0 and local < lookup.shape[1]:
                lookup[theta_idx, local] = rho_idx


@njit(cache=True)
def _score_run_wins(
    score_i: float,
    run_i: int,
    pixel_i: int,
    channel_i: int,
    score_other: float,
    run_other: int,
    pixel_other: int,
    channel_other: int,
) -> bool:
    if score_other > score_i:
        return True
    if score_other < score_i:
        return False
    if run_other >= 0 and run_i < 0:
        return True
    if run_other < 0 and run_i >= 0:
        return False
    if run_other < run_i:
        return True
    if run_other > run_i:
        return False
    if pixel_other < pixel_i:
        return True
    if pixel_other > pixel_i:
        return False
    return channel_other < channel_i


@njit(cache=True)
def _matching_channel(
    theta_idx: int,
    direction: int,
    delta: int,
    theta_count: int,
) -> int:
    other_theta = int(theta_idx) + int(delta)
    other_dir = int(direction)
    while other_theta < 0:
        other_theta += int(theta_count)
        other_dir = -other_dir
    while other_theta >= int(theta_count):
        other_theta -= int(theta_count)
        other_dir = -other_dir
    return _direction_channel(other_theta, other_dir)


@njit(cache=True)
def _lookup_sampled_direction_score(
    theta_idx: int,
    direction: int,
    rho: float,
    t: float,
    rho_tolerance: float,
    rho_radius_bins: int,
    rho_bin_size: float,
    rho_min_bin: int,
    rho_lookup: np.ndarray,
    score_rho_offsets: np.ndarray,
    score_offsets: np.ndarray,
    score_run_rhos: np.ndarray,
    score_t0: np.ndarray,
    score_t1: np.ndarray,
    score_dirs: np.ndarray,
    score_values: np.ndarray,
    t_sample_bin_size: float,
) -> tuple[float, int]:
    rho_bin = int(math.floor(rho / rho_bin_size + 0.5))
    best_drho = rho_tolerance + 1.0
    best_score = 0.0
    best_run = -1
    for d in range(-rho_radius_bins, rho_radius_bins + 1):
        local = rho_bin + d - rho_min_bin
        if local < 0 or local >= rho_lookup.shape[1]:
            continue
        rho_group_idx = int(rho_lookup[theta_idx, local])
        if rho_group_idx < 0:
            continue
        run_start = int(score_rho_offsets[rho_group_idx])
        run_end = int(score_rho_offsets[rho_group_idx + 1])
        for run_idx in range(run_start, run_end):
            if int(score_dirs[run_idx]) != int(direction):
                continue
            drho = float(score_run_rhos[run_idx]) - rho
            if drho < 0.0:
                drho = -drho
            if drho > rho_tolerance:
                continue
            if t < score_t0[run_idx] or t > score_t1[run_idx]:
                continue
            score = _lookup_run_value(
                run_idx,
                t,
                score_t0,
                score_offsets,
                score_values,
                t_sample_bin_size,
            )
            if (
                drho < best_drho
                or (drho == best_drho and score > best_score)
                or (
                    drho == best_drho
                    and score == best_score
                    and (best_run < 0 or run_idx < best_run)
                )
            ):
                best_drho = drho
                best_score = score
                best_run = run_idx
    return best_score, best_run


@njit(cache=True, parallel=True)
def _score_touched_pixel_direction_grid(
    touched_pixels: np.ndarray,
    grid_width: int,
    xy_bin_size: float,
    theta_bin_size: float,
    rho_tolerance: float,
    rho_radius_bins: int,
    rho_bin_size: float,
    rho_min_bin: int,
    rho_lookup: np.ndarray,
    score_rho_offsets: np.ndarray,
    score_offsets: np.ndarray,
    score_run_rhos: np.ndarray,
    score_t0: np.ndarray,
    score_t1: np.ndarray,
    score_dirs: np.ndarray,
    score_values: np.ndarray,
    t_sample_bin_size: float,
    out_scores: np.ndarray,
    out_runs: np.ndarray,
    out_t: np.ndarray,
) -> int:
    theta_count = rho_lookup.shape[0]
    positive_count = 0
    for touched_idx in prange(touched_pixels.shape[0]):
        pixel_idx = int(touched_pixels[touched_idx])
        x_bin = pixel_idx % grid_width
        y_bin = pixel_idx // grid_width
        x = float(x_bin) * xy_bin_size
        y = float(y_bin) * xy_bin_size

        local_positive = 0
        for theta_idx in range(theta_count):
            theta = float(theta_idx) * theta_bin_size
            normal_x = math.cos(theta)
            normal_y = math.sin(theta)
            tangent_x = -normal_y
            tangent_y = normal_x
            rho = x * normal_x + y * normal_y
            t = x * tangent_x + y * tangent_y

            plus_score, plus_run = _lookup_sampled_direction_score(
                theta_idx,
                1,
                rho,
                t,
                rho_tolerance,
                rho_radius_bins,
                rho_bin_size,
                rho_min_bin,
                rho_lookup,
                score_rho_offsets,
                score_offsets,
                score_run_rhos,
                score_t0,
                score_t1,
                score_dirs,
                score_values,
                t_sample_bin_size,
            )
            plus_channel = theta_idx * 2
            out_scores[touched_idx, plus_channel] = plus_score
            out_runs[touched_idx, plus_channel] = plus_run
            out_t[touched_idx, plus_channel] = t
            if plus_score > 0.0:
                local_positive += 1

            minus_score, minus_run = _lookup_sampled_direction_score(
                theta_idx,
                -1,
                rho,
                t,
                rho_tolerance,
                rho_radius_bins,
                rho_bin_size,
                rho_min_bin,
                rho_lookup,
                score_rho_offsets,
                score_offsets,
                score_run_rhos,
                score_t0,
                score_t1,
                score_dirs,
                score_values,
                t_sample_bin_size,
            )
            minus_channel = plus_channel + 1
            out_scores[touched_idx, minus_channel] = minus_score
            out_runs[touched_idx, minus_channel] = minus_run
            out_t[touched_idx, minus_channel] = t
            if minus_score > 0.0:
                local_positive += 1
        positive_count += local_positive
    return int(positive_count)


@njit(cache=True, parallel=True)
def _nms_touched_pixel_direction_grid_same_pixel(
    touched_pixels: np.ndarray,
    theta_radius: int,
    scores: np.ndarray,
    runs: np.ndarray,
    keep_final: np.ndarray,
    same_counts: np.ndarray,
) -> None:
    theta_count = scores.shape[1] // 2

    for touched_idx in prange(touched_pixels.shape[0]):
        pixel_idx = int(touched_pixels[touched_idx])
        local_same = 0
        for channel in range(scores.shape[1]):
            score_i = float(scores[touched_idx, channel])
            if score_i <= 0.0:
                keep_final[touched_idx, channel] = 0
                continue
            theta_i = _channel_theta(channel)
            dir_i = _channel_dir(channel)
            run_i = int(runs[touched_idx, channel])
            keep = 1
            for delta in range(-theta_radius, theta_radius + 1):
                other_channel = _matching_channel(theta_i, dir_i, delta, theta_count)
                if other_channel == channel:
                    continue
                other_score = float(scores[touched_idx, other_channel])
                if other_score <= 0.0:
                    continue
                if _score_run_wins(
                    score_i,
                    run_i,
                    pixel_idx,
                    channel,
                    other_score,
                    int(runs[touched_idx, other_channel]),
                    pixel_idx,
                    other_channel,
                ):
                    keep = 0
                    break
            keep_final[touched_idx, channel] = keep
            if keep != 0:
                local_same += 1
        same_counts[touched_idx] = local_same


@njit(cache=True)
def _angle_allowed_between_channels(
    channel_a: int,
    channel_b: int,
    theta_count: int,
    theta_bin_size: float,
    min_angle: float,
    max_angle: float,
) -> bool:
    theta_a = _channel_theta(channel_a)
    theta_b = _channel_theta(channel_b)
    dir_a = _channel_dir(channel_a)
    dir_b = _channel_dir(channel_b)
    angle_a = float(theta_a) * theta_bin_size
    angle_b = float(theta_b) * theta_bin_size
    if dir_a < 0:
        angle_a += math.pi
    if dir_b < 0:
        angle_b += math.pi
    delta = angle_b - angle_a
    while delta < 0.0:
        delta += 2.0 * math.pi
    while delta >= 2.0 * math.pi:
        delta -= 2.0 * math.pi
    if delta > math.pi:
        delta = 2.0 * math.pi - delta
    return min_angle <= delta <= max_angle


@njit(cache=True, parallel=True)
def _count_direction_pairs(
    keep_final: np.ndarray,
    scores: np.ndarray,
    theta_bin_size: float,
    min_angle: float,
    max_angle: float,
    pair_counts: np.ndarray,
) -> None:
    theta_count = scores.shape[1] // 2
    for touched_idx in prange(keep_final.shape[0]):
        local = 0
        for channel_a in range(keep_final.shape[1]):
            if int(keep_final[touched_idx, channel_a]) == 0:
                continue
            for channel_b in range(channel_a + 1, keep_final.shape[1]):
                if int(keep_final[touched_idx, channel_b]) == 0:
                    continue
                if _angle_allowed_between_channels(
                    channel_a,
                    channel_b,
                    theta_count,
                    theta_bin_size,
                    min_angle,
                    max_angle,
                ):
                    local += 1
        pair_counts[touched_idx] = local


@njit(cache=True, parallel=True)
def _fill_direction_pairs(
    touched_pixels: np.ndarray,
    pair_offsets: np.ndarray,
    grid_width: int,
    xy_bin_size: float,
    keep_final: np.ndarray,
    scores: np.ndarray,
    runs: np.ndarray,
    t_values: np.ndarray,
    theta_bin_size: float,
    min_angle: float,
    max_angle: float,
    out_pixel_ids: np.ndarray,
    out_x: np.ndarray,
    out_y: np.ndarray,
    out_theta_a: np.ndarray,
    out_theta_b: np.ndarray,
    out_dir_a: np.ndarray,
    out_dir_b: np.ndarray,
    out_score_a: np.ndarray,
    out_score_b: np.ndarray,
    out_run_a: np.ndarray,
    out_run_b: np.ndarray,
    out_t_a: np.ndarray,
    out_t_b: np.ndarray,
) -> None:
    theta_count = scores.shape[1] // 2
    for touched_idx in prange(touched_pixels.shape[0]):
        pixel_idx = int(touched_pixels[touched_idx])
        x_bin = pixel_idx % grid_width
        y_bin = pixel_idx // grid_width
        x = float(x_bin) * xy_bin_size
        y = float(y_bin) * xy_bin_size
        write_idx = int(pair_offsets[touched_idx])
        for channel_a in range(keep_final.shape[1]):
            if int(keep_final[touched_idx, channel_a]) == 0:
                continue
            for channel_b in range(channel_a + 1, keep_final.shape[1]):
                if int(keep_final[touched_idx, channel_b]) == 0:
                    continue
                if not _angle_allowed_between_channels(
                    channel_a,
                    channel_b,
                    theta_count,
                    theta_bin_size,
                    min_angle,
                    max_angle,
                ):
                    continue
                out_pixel_ids[write_idx] = pixel_idx
                out_x[write_idx] = x
                out_y[write_idx] = y
                out_theta_a[write_idx] = _channel_theta(channel_a)
                out_theta_b[write_idx] = _channel_theta(channel_b)
                out_dir_a[write_idx] = _channel_dir(channel_a)
                out_dir_b[write_idx] = _channel_dir(channel_b)
                out_score_a[write_idx] = scores[touched_idx, channel_a]
                out_score_b[write_idx] = scores[touched_idx, channel_b]
                out_run_a[write_idx] = runs[touched_idx, channel_a]
                out_run_b[write_idx] = runs[touched_idx, channel_b]
                out_t_a[write_idx] = t_values[touched_idx, channel_a]
                out_t_b[write_idx] = t_values[touched_idx, channel_b]
                write_idx += 1


@njit(cache=True, parallel=True)
def _emit_corner_grid_from_direction_maxima(
    touched_pixels: np.ndarray,
    grid_width: int,
    xy_bin_size: float,
    keep_direction: np.ndarray,
    scores: np.ndarray,
    runs: np.ndarray,
    t_values: np.ndarray,
    theta_bin_size: float,
    min_angle: float,
    max_angle: float,
    corner_counts: np.ndarray,
    overflow_counts: np.ndarray,
    corner_theta_a: np.ndarray,
    corner_theta_b: np.ndarray,
    corner_dir_a: np.ndarray,
    corner_dir_b: np.ndarray,
    corner_score_a: np.ndarray,
    corner_score_b: np.ndarray,
    corner_run_a: np.ndarray,
    corner_run_b: np.ndarray,
    corner_t_a: np.ndarray,
    corner_t_b: np.ndarray,
) -> None:
    theta_count = scores.shape[1] // 2
    max_corners = corner_theta_a.shape[1]
    for touched_idx in prange(touched_pixels.shape[0]):
        write_idx = 0
        overflow = 0
        for channel_a in range(keep_direction.shape[1]):
            if int(keep_direction[touched_idx, channel_a]) == 0:
                continue
            for channel_b in range(channel_a + 1, keep_direction.shape[1]):
                if int(keep_direction[touched_idx, channel_b]) == 0:
                    continue
                if not _angle_allowed_between_channels(
                    channel_a,
                    channel_b,
                    theta_count,
                    theta_bin_size,
                    min_angle,
                    max_angle,
                ):
                    continue
                if write_idx >= max_corners:
                    overflow += 1
                    continue
                corner_theta_a[touched_idx, write_idx] = _channel_theta(channel_a)
                corner_theta_b[touched_idx, write_idx] = _channel_theta(channel_b)
                corner_dir_a[touched_idx, write_idx] = _channel_dir(channel_a)
                corner_dir_b[touched_idx, write_idx] = _channel_dir(channel_b)
                corner_score_a[touched_idx, write_idx] = scores[touched_idx, channel_a]
                corner_score_b[touched_idx, write_idx] = scores[touched_idx, channel_b]
                corner_run_a[touched_idx, write_idx] = runs[touched_idx, channel_a]
                corner_run_b[touched_idx, write_idx] = runs[touched_idx, channel_b]
                corner_t_a[touched_idx, write_idx] = t_values[touched_idx, channel_a]
                corner_t_b[touched_idx, write_idx] = t_values[touched_idx, channel_b]
                write_idx += 1
        corner_counts[touched_idx] = write_idx
        overflow_counts[touched_idx] = overflow


@njit(cache=True, parallel=True)
def _count_kept_corner_grid(
    corner_counts: np.ndarray,
    keep_corner: np.ndarray,
    kept_counts: np.ndarray,
) -> None:
    for touched_idx in prange(corner_counts.shape[0]):
        local = 0
        count = int(corner_counts[touched_idx])
        for slot in range(count):
            if int(keep_corner[touched_idx, slot]) != 0:
                local += 1
        kept_counts[touched_idx] = local


@njit(cache=True, parallel=True)
def _flatten_corner_grid(
    touched_pixels: np.ndarray,
    kept_offsets: np.ndarray,
    grid_width: int,
    xy_bin_size: float,
    corner_counts: np.ndarray,
    keep_corner: np.ndarray,
    corner_theta_a: np.ndarray,
    corner_theta_b: np.ndarray,
    corner_dir_a: np.ndarray,
    corner_dir_b: np.ndarray,
    corner_score_a: np.ndarray,
    corner_score_b: np.ndarray,
    corner_run_a: np.ndarray,
    corner_run_b: np.ndarray,
    corner_t_a: np.ndarray,
    corner_t_b: np.ndarray,
    out_pixel_ids: np.ndarray,
    out_x: np.ndarray,
    out_y: np.ndarray,
    out_theta_a: np.ndarray,
    out_theta_b: np.ndarray,
    out_dir_a: np.ndarray,
    out_dir_b: np.ndarray,
    out_score_a: np.ndarray,
    out_score_b: np.ndarray,
    out_run_a: np.ndarray,
    out_run_b: np.ndarray,
    out_t_a: np.ndarray,
    out_t_b: np.ndarray,
) -> None:
    for touched_idx in prange(touched_pixels.shape[0]):
        pixel_idx = int(touched_pixels[touched_idx])
        x_bin = pixel_idx % grid_width
        y_bin = pixel_idx // grid_width
        x = float(x_bin) * xy_bin_size
        y = float(y_bin) * xy_bin_size
        write_idx = int(kept_offsets[touched_idx])
        count = int(corner_counts[touched_idx])
        for slot in range(count):
            if int(keep_corner[touched_idx, slot]) == 0:
                continue
            out_pixel_ids[write_idx] = pixel_idx
            out_x[write_idx] = x
            out_y[write_idx] = y
            out_theta_a[write_idx] = corner_theta_a[touched_idx, slot]
            out_theta_b[write_idx] = corner_theta_b[touched_idx, slot]
            out_dir_a[write_idx] = corner_dir_a[touched_idx, slot]
            out_dir_b[write_idx] = corner_dir_b[touched_idx, slot]
            out_score_a[write_idx] = corner_score_a[touched_idx, slot]
            out_score_b[write_idx] = corner_score_b[touched_idx, slot]
            out_run_a[write_idx] = corner_run_a[touched_idx, slot]
            out_run_b[write_idx] = corner_run_b[touched_idx, slot]
            out_t_a[write_idx] = corner_t_a[touched_idx, slot]
            out_t_b[write_idx] = corner_t_b[touched_idx, slot]
            write_idx += 1


def generate_xy_touched_pixels(
    theta_offsets: np.ndarray,
    rho_offsets: np.ndarray,
    run_rhos: np.ndarray,
    run_t0: np.ndarray,
    run_t1: np.ndarray,
    dirs: np.ndarray,
    theta_bin_size: float,
    xy_bin_size: float,
    image_width: int,
    image_height: int,
    min_angle: float,
    max_angle: float,
):
    interval_theta_offsets = np.empty(theta_offsets.shape[0], dtype=np.int64)
    for theta_idx in range(theta_offsets.shape[0] - 1):
        group_idx = int(theta_offsets[theta_idx])
        interval_theta_offsets[theta_idx] = int(rho_offsets[group_idx])
    interval_theta_offsets[theta_offsets.shape[0] - 1] = int(rho_offsets[-1])

    theta_count = interval_theta_offsets.shape[0] - 1
    delta_ks, same_allowed, opp_allowed, delta_cos, delta_sin = build_corner_delta_jobs(
        theta_count,
        float(theta_bin_size),
        float(min_angle),
        float(max_angle),
    )

    grid_width = int(math.ceil(float(image_width) / float(xy_bin_size)))
    grid_height = int(math.ceil(float(image_height) / float(xy_bin_size)))
    pixel_count = grid_width * grid_height
    interval_counts = np.diff(interval_theta_offsets)
    max_intervals_per_theta = int(np.max(interval_counts)) if interval_counts.size else 0
    thread_count = get_num_threads()
    scratch_width = max(1, max_intervals_per_theta)
    scratch_ids = np.empty((thread_count, scratch_width), dtype=np.int64)
    scratch_starts = np.empty((thread_count, scratch_width), dtype=np.float64)
    scratch_ends = np.empty((thread_count, scratch_width), dtype=np.float64)
    scratch_active_order_ids = np.empty((thread_count, scratch_width), dtype=np.int64)
    thread_pixel_stamps = np.zeros((thread_count, pixel_count), dtype=np.int64)
    thread_touched_pixels = np.empty((thread_count, pixel_count), dtype=np.int64)
    thread_touched_counts = np.empty(thread_count, dtype=np.int64)
    scratch_counts = np.empty((thread_count, 9), dtype=np.int64)
    stamp = 1

    (
        processed_pairs,
        projected_count,
        b_count,
        polarity_pair_count,
        move_count,
        intersection_count,
        in_bounds_count,
        touched_hit_count,
        skipped_outside_count,
    ) = _generate_xy_touched_pixel_threads(
        interval_theta_offsets,
        run_rhos,
        run_t0,
        run_t1,
        dirs,
        float(theta_bin_size),
        float(xy_bin_size),
        grid_width,
        grid_height,
        delta_ks,
        same_allowed,
        opp_allowed,
        delta_cos,
        delta_sin,
        scratch_ids,
        scratch_starts,
        scratch_ends,
        scratch_active_order_ids,
        thread_pixel_stamps,
        thread_touched_pixels,
        thread_touched_counts,
        stamp,
        scratch_counts,
    )

    pixel_counts = np.zeros(pixel_count, dtype=np.int64)
    touched_count = _reduce_touched_pixel_counts(
        thread_touched_pixels,
        thread_touched_counts,
        pixel_counts,
    )
    pixel_offsets = np.empty(pixel_count + 1, dtype=np.int64)
    touched_pixels = np.empty(touched_count, dtype=np.int64)
    _fill_touched_pixel_list(pixel_counts, pixel_offsets, touched_pixels)

    return (
        int(run_rhos.shape[0]),
        int(max_intervals_per_theta),
        int(delta_ks.shape[0]),
        int(processed_pairs),
        int(projected_count),
        int(b_count),
        int(polarity_pair_count),
        int(move_count),
        int(intersection_count),
        int(in_bounds_count),
        int(touched_hit_count),
        int(skipped_outside_count),
        int(theta_count),
        int(grid_width),
        int(grid_height),
        int(pixel_count),
        int(np.sum(thread_touched_counts)),
        pixel_offsets,
        touched_pixels,
    )


def build_sampled_score_rho_lookup(
    score_theta_offsets: np.ndarray,
    score_rhos: np.ndarray,
    rho_bin_size: float,
):
    theta_count = int(score_theta_offsets.shape[0] - 1)
    if score_rhos.shape[0] == 0:
        return 0, np.full((theta_count, 0), -1, dtype=np.int64)
    rho_bins = np.floor(score_rhos / float(rho_bin_size) + 0.5).astype(np.int64)
    rho_min_bin = int(np.min(rho_bins))
    rho_max_bin = int(np.max(rho_bins))
    lookup = np.full((theta_count, rho_max_bin - rho_min_bin + 1), -1, dtype=np.int64)
    _fill_sampled_score_rho_lookup(
        score_theta_offsets,
        score_rhos,
        float(rho_bin_size),
        rho_min_bin,
        lookup,
    )
    return rho_min_bin, lookup


def score_touched_pixel_directions(
    touched_pixels: np.ndarray,
    grid_width: int,
    xy_bin_size: float,
    theta_bin_size: float,
    rho_tolerance: float,
    rho_bin_size: float,
    rho_min_bin: int,
    rho_lookup: np.ndarray,
    score_rho_offsets: np.ndarray,
    score_offsets: np.ndarray,
    score_run_rhos: np.ndarray,
    score_t0: np.ndarray,
    score_t1: np.ndarray,
    score_dirs: np.ndarray,
    score_values: np.ndarray,
    t_sample_bin_size: float,
):
    channel_count = int(rho_lookup.shape[0]) * 2
    scores = np.zeros((touched_pixels.shape[0], channel_count), dtype=np.float64)
    runs = np.full((touched_pixels.shape[0], channel_count), -1, dtype=np.int64)
    t_values = np.zeros((touched_pixels.shape[0], channel_count), dtype=np.float64)
    rho_radius_bins = int(math.ceil(float(rho_tolerance) / float(rho_bin_size)))
    positive_count = _score_touched_pixel_direction_grid(
        touched_pixels,
        int(grid_width),
        float(xy_bin_size),
        float(theta_bin_size),
        float(rho_tolerance),
        int(rho_radius_bins),
        float(rho_bin_size),
        int(rho_min_bin),
        rho_lookup,
        score_rho_offsets,
        score_offsets,
        score_run_rhos,
        score_t0,
        score_t1,
        score_dirs,
        score_values,
        float(t_sample_bin_size),
        scores,
        runs,
        t_values,
    )
    return int(positive_count), scores, runs, t_values


def nms_touched_pixel_directions_same_pixel(
    touched_pixels: np.ndarray,
    theta_radius: int,
    scores: np.ndarray,
    runs: np.ndarray,
):
    keep_final = np.empty(scores.shape, dtype=np.int8)
    same_counts = np.empty(touched_pixels.shape[0], dtype=np.int64)
    _nms_touched_pixel_direction_grid_same_pixel(
        touched_pixels,
        int(theta_radius),
        scores,
        runs,
        keep_final,
        same_counts,
    )
    same_kept = int(np.sum(same_counts))
    return int(same_kept), int(same_kept), keep_final


def emit_touched_pixel_corner_grid(
    touched_pixels: np.ndarray,
    grid_width: int,
    xy_bin_size: float,
    theta_bin_size: float,
    min_angle: float,
    max_angle: float,
    keep_direction: np.ndarray,
    scores: np.ndarray,
    runs: np.ndarray,
    t_values: np.ndarray,
    max_corners_per_pixel: int = 128,
):
    touched_count = int(touched_pixels.shape[0])
    max_corners = int(max_corners_per_pixel)
    corner_counts = np.zeros(touched_count, dtype=np.int64)
    overflow_counts = np.zeros(touched_count, dtype=np.int64)
    corner_theta_a = np.empty((touched_count, max_corners), dtype=np.int64)
    corner_theta_b = np.empty((touched_count, max_corners), dtype=np.int64)
    corner_dir_a = np.empty((touched_count, max_corners), dtype=np.int8)
    corner_dir_b = np.empty((touched_count, max_corners), dtype=np.int8)
    corner_score_a = np.empty((touched_count, max_corners), dtype=np.float64)
    corner_score_b = np.empty((touched_count, max_corners), dtype=np.float64)
    corner_run_a = np.empty((touched_count, max_corners), dtype=np.int64)
    corner_run_b = np.empty((touched_count, max_corners), dtype=np.int64)
    corner_t_a = np.empty((touched_count, max_corners), dtype=np.float64)
    corner_t_b = np.empty((touched_count, max_corners), dtype=np.float64)
    _emit_corner_grid_from_direction_maxima(
        touched_pixels,
        int(grid_width),
        float(xy_bin_size),
        keep_direction,
        scores,
        runs,
        t_values,
        float(theta_bin_size),
        float(min_angle),
        float(max_angle),
        corner_counts,
        overflow_counts,
        corner_theta_a,
        corner_theta_b,
        corner_dir_a,
        corner_dir_b,
        corner_score_a,
        corner_score_b,
        corner_run_a,
        corner_run_b,
        corner_t_a,
        corner_t_b,
    )
    return (
        int(np.sum(corner_counts)),
        int(np.sum(overflow_counts)),
        corner_counts,
        corner_theta_a,
        corner_theta_b,
        corner_dir_a,
        corner_dir_b,
        corner_score_a,
        corner_score_b,
        corner_run_a,
        corner_run_b,
        corner_t_a,
        corner_t_b,
    )


def flatten_touched_pixel_corner_grid(
    touched_pixels: np.ndarray,
    grid_width: int,
    xy_bin_size: float,
    corner_counts: np.ndarray,
    keep_corner: np.ndarray,
    corner_theta_a: np.ndarray,
    corner_theta_b: np.ndarray,
    corner_dir_a: np.ndarray,
    corner_dir_b: np.ndarray,
    corner_score_a: np.ndarray,
    corner_score_b: np.ndarray,
    corner_run_a: np.ndarray,
    corner_run_b: np.ndarray,
    corner_t_a: np.ndarray,
    corner_t_b: np.ndarray,
):
    kept_counts = np.empty(touched_pixels.shape[0], dtype=np.int64)
    _count_kept_corner_grid(corner_counts, keep_corner, kept_counts)
    kept_total = int(np.sum(kept_counts))
    kept_offsets = np.empty(touched_pixels.shape[0] + 1, dtype=np.int64)
    kept_offsets[0] = 0
    for idx in range(touched_pixels.shape[0]):
        kept_offsets[idx + 1] = kept_offsets[idx] + int(kept_counts[idx])

    out_pixel_ids = np.empty(kept_total, dtype=np.int64)
    out_x = np.empty(kept_total, dtype=np.float64)
    out_y = np.empty(kept_total, dtype=np.float64)
    out_theta_a = np.empty(kept_total, dtype=np.int64)
    out_theta_b = np.empty(kept_total, dtype=np.int64)
    out_dir_a = np.empty(kept_total, dtype=np.int8)
    out_dir_b = np.empty(kept_total, dtype=np.int8)
    out_score_a = np.empty(kept_total, dtype=np.float64)
    out_score_b = np.empty(kept_total, dtype=np.float64)
    out_run_a = np.empty(kept_total, dtype=np.int64)
    out_run_b = np.empty(kept_total, dtype=np.int64)
    out_t_a = np.empty(kept_total, dtype=np.float64)
    out_t_b = np.empty(kept_total, dtype=np.float64)
    _flatten_corner_grid(
        touched_pixels,
        kept_offsets,
        int(grid_width),
        float(xy_bin_size),
        corner_counts,
        keep_corner,
        corner_theta_a,
        corner_theta_b,
        corner_dir_a,
        corner_dir_b,
        corner_score_a,
        corner_score_b,
        corner_run_a,
        corner_run_b,
        corner_t_a,
        corner_t_b,
        out_pixel_ids,
        out_x,
        out_y,
        out_theta_a,
        out_theta_b,
        out_dir_a,
        out_dir_b,
        out_score_a,
        out_score_b,
        out_run_a,
        out_run_b,
        out_t_a,
        out_t_b,
    )
    return (
        kept_total,
        kept_offsets,
        out_pixel_ids,
        out_x,
        out_y,
        out_theta_a,
        out_theta_b,
        out_dir_a,
        out_dir_b,
        out_score_a,
        out_score_b,
        out_run_a,
        out_run_b,
        out_t_a,
        out_t_b,
    )


def emit_touched_pixel_direction_pairs(
    touched_pixels: np.ndarray,
    grid_width: int,
    xy_bin_size: float,
    theta_bin_size: float,
    min_angle: float,
    max_angle: float,
    keep_final: np.ndarray,
    scores: np.ndarray,
    runs: np.ndarray,
    t_values: np.ndarray,
):
    pair_counts = np.empty(touched_pixels.shape[0], dtype=np.int64)
    _count_direction_pairs(
        keep_final,
        scores,
        float(theta_bin_size),
        float(min_angle),
        float(max_angle),
        pair_counts,
    )
    pair_count = int(np.sum(pair_counts))
    pair_offsets = np.empty(touched_pixels.shape[0] + 1, dtype=np.int64)
    pair_offsets[0] = 0
    for idx in range(touched_pixels.shape[0]):
        pair_offsets[idx + 1] = pair_offsets[idx] + int(pair_counts[idx])

    out_pixel_ids = np.empty(pair_count, dtype=np.int64)
    out_x = np.empty(pair_count, dtype=np.float64)
    out_y = np.empty(pair_count, dtype=np.float64)
    out_theta_a = np.empty(pair_count, dtype=np.int64)
    out_theta_b = np.empty(pair_count, dtype=np.int64)
    out_dir_a = np.empty(pair_count, dtype=np.int8)
    out_dir_b = np.empty(pair_count, dtype=np.int8)
    out_score_a = np.empty(pair_count, dtype=np.float64)
    out_score_b = np.empty(pair_count, dtype=np.float64)
    out_run_a = np.empty(pair_count, dtype=np.int64)
    out_run_b = np.empty(pair_count, dtype=np.int64)
    out_t_a = np.empty(pair_count, dtype=np.float64)
    out_t_b = np.empty(pair_count, dtype=np.float64)
    _fill_direction_pairs(
        touched_pixels,
        pair_offsets,
        int(grid_width),
        float(xy_bin_size),
        keep_final,
        scores,
        runs,
        t_values,
        float(theta_bin_size),
        float(min_angle),
        float(max_angle),
        out_pixel_ids,
        out_x,
        out_y,
        out_theta_a,
        out_theta_b,
        out_dir_a,
        out_dir_b,
        out_score_a,
        out_score_b,
        out_run_a,
        out_run_b,
        out_t_a,
        out_t_b,
    )
    return (
        int(pair_count),
        pair_offsets,
        out_pixel_ids,
        out_x,
        out_y,
        out_theta_a,
        out_theta_b,
        out_dir_a,
        out_dir_b,
        out_score_a,
        out_score_b,
        out_run_a,
        out_run_b,
        out_t_a,
        out_t_b,
    )
