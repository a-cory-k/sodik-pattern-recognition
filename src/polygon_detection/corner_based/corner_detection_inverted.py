from numba import get_num_threads, get_thread_id, njit, prange
import numpy as np

from .corner_detection import (
    _emit_events,
    apply_event_to_bins,
    extract_top_k_peaks,
    extract_uv_coverage,
)
from .fill_intervals import extract_intervals_and_area
# from loguru import logger

# TODO: add circle clipping to segments during filling of cells


@njit
def _segment_cell_bounds(
    w,
    h,
    quantization_step,
    p1s,
    p2s,
    max_distance,
    seg_idx,
):
    n_x = int(round(w / quantization_step))
    n_y = int(round(h / quantization_step))
    min_x = min(p1s[seg_idx, 0], p2s[seg_idx, 0]) - max_distance
    max_x = max(p1s[seg_idx, 0], p2s[seg_idx, 0]) + max_distance
    min_y = min(p1s[seg_idx, 1], p2s[seg_idx, 1]) - max_distance
    max_y = max(p1s[seg_idx, 1], p2s[seg_idx, 1]) + max_distance

    x0 = max(0, int(np.floor(min_x / quantization_step - 0.5)))
    x1 = min(n_x - 1, int(np.ceil(max_x / quantization_step - 0.5)))
    y0 = max(0, int(np.floor(min_y / quantization_step - 0.5)))
    y1 = min(n_y - 1, int(np.ceil(max_y / quantization_step - 0.5)))

    return x0, x1, y0, y1


@njit
def build_cell_event_csr(
    w,
    h,
    quantization_step,
    p1s,
    p2s,
    centers,
    dirs,
    lens,
    normals,
    band_half_width,
    max_distance,
    angle_tol,
    min_angular_span,
):
    n_x = int(round(w / quantization_step))
    n_y = int(round(h / quantization_step))
    n_cells = n_x * n_y
    n_segments = p1s.shape[0]

    event_counts = np.zeros(n_cells, dtype=np.int32)
    interval_counts = np.zeros(n_cells, dtype=np.int32)
    tan_angle_tol = np.tan(angle_tol)

    for seg_idx in range(n_segments):
        x0, x1, y0, y1 = _segment_cell_bounds(
            w, h, quantization_step, p1s, p2s, max_distance, seg_idx
        )
        p1_x = p1s[seg_idx, 0]
        p1_y = p1s[seg_idx, 1]
        p2_x = p2s[seg_idx, 0]
        p2_y = p2s[seg_idx, 1]
        seg_dx = p2_x - p1_x
        seg_dy = p2_y - p1_y
        seg_len = lens[seg_idx]
        half_len = 0.5 * seg_len
        center_x = centers[seg_idx, 0]
        center_y = centers[seg_idx, 1]
        dir_x = dirs[seg_idx, 0]
        dir_y = dirs[seg_idx, 1]
        normal_x = normals[seg_idx, 0]
        normal_y = normals[seg_idx, 1]
        max_x = max_distance + half_len
        butterfly_derivative = min((band_half_width / half_len),
                                   tan_angle_tol)
        max_y = max(band_half_width,  butterfly_derivative *
                    (max_distance + seg_len))

        for yi in range(y0, y1 + 1):
            cell_y = (yi + 0.5) * quantization_step
            for xi in range(x0, x1 + 1):
                cell_x = (xi + 0.5) * quantization_step

                # most popular checks
                x_proj = (center_x - cell_x) * dir_x + \
                    (center_y - cell_y) * dir_y
                if abs(x_proj) > max_x:
                    continue
                d = abs((center_x - cell_x) * normal_x +
                        (center_y - cell_y) * normal_y)
                if (abs(x_proj) < half_len and d > band_half_width) or d > max_y:
                    continue

                ev_cnt, inv_cnt = count_segment_sweep_events(
                    cell_x, cell_y,
                    p1_x, p1_y,
                    x_proj, d,
                    seg_dx, seg_dy,
                    half_len,
                    max_x,
                    butterfly_derivative,
                    band_half_width,
                    max_distance,
                    min_angular_span,
                )
                if ev_cnt > 0:
                    cell_idx = yi * n_x + xi
                    event_counts[cell_idx] += ev_cnt
                    interval_counts[cell_idx] += inv_cnt

    event_offsets = np.empty(n_cells + 1, dtype=np.int32)
    interval_offsets = np.empty(n_cells + 1, dtype=np.int32)
    event_offsets[0] = 0
    interval_offsets[0] = 0
    for i in range(n_cells):
        event_offsets[i + 1] = event_offsets[i] + event_counts[i]
        interval_offsets[i + 1] = interval_offsets[i] + interval_counts[i]

    event_phi = np.empty(event_offsets[n_cells], dtype=np.float64)
    event_kind = np.empty(event_offsets[n_cells], dtype=np.int8)
    event_inv_idx = np.empty(event_offsets[n_cells], dtype=np.int32)
    inv_smin = np.empty(interval_offsets[n_cells], dtype=np.float64)
    inv_smax = np.empty(interval_offsets[n_cells], dtype=np.float64)

    event_write = event_offsets[:-1].copy()
    interval_write = interval_offsets[:-1].copy()

    for seg_idx in range(n_segments):
        x0, x1, y0, y1 = _segment_cell_bounds(
            w, h, quantization_step, p1s, p2s, max_distance, seg_idx
        )
        p1_x = p1s[seg_idx, 0]
        p1_y = p1s[seg_idx, 1]
        p2_x = p2s[seg_idx, 0]
        p2_y = p2s[seg_idx, 1]
        seg_dx = p2_x - p1_x
        seg_dy = p2_y - p1_y
        seg_len = lens[seg_idx]
        half_len = 0.5 * seg_len
        center_x = centers[seg_idx, 0]
        center_y = centers[seg_idx, 1]
        dir_x = dirs[seg_idx, 0]
        dir_y = dirs[seg_idx, 1]
        normal_x = normals[seg_idx, 0]
        normal_y = normals[seg_idx, 1]
        max_x = max_distance + half_len
        butterfly_derivative = min((band_half_width / half_len),
                                   tan_angle_tol)
        max_y = max(band_half_width, butterfly_derivative *
                    (max_distance + seg_len))

        for yi in range(y0, y1 + 1):
            cell_y = (yi + 0.5) * quantization_step
            for xi in range(x0, x1 + 1):
                cell_x = (xi + 0.5) * quantization_step
                cell_idx = yi * n_x + xi

                # most popular checks
                x_proj = (center_x - cell_x) * dir_x + \
                    (center_y - cell_y) * dir_y
                if abs(x_proj) > max_x:
                    continue
                d = abs((center_x - cell_x) * normal_x +
                        (center_y - cell_y) * normal_y)
                if (abs(x_proj) < half_len and d > band_half_width) or d > max_y:
                    continue

                ev_start = event_write[cell_idx]
                inv_start = interval_write[cell_idx]
                ev_end, inv_end = append_segment_sweep_events(
                    seg_idx,
                    cell_x, cell_y,
                    p1_x, p1_y,
                    x_proj, d,
                    seg_dx,
                    seg_dy,
                    half_len,
                    max_x,
                    butterfly_derivative,
                    band_half_width,
                    max_distance,
                    min_angular_span,
                    event_phi,
                    event_kind,
                    event_inv_idx,
                    inv_smin,
                    inv_smax,
                    ev_start,
                    inv_start,
                )
                event_write[cell_idx] = ev_end
                interval_write[cell_idx] = inv_end

    return (
        event_offsets,
        interval_offsets,
        event_phi,
        event_kind,
        event_inv_idx,
        inv_smin,
        inv_smax,
        event_counts,
    )


@njit(inline="always")
def count_emitted_events(start_ang, end_ang):
    while start_ang > np.pi:
        start_ang -= 2 * np.pi
        end_ang -= 2 * np.pi
    while start_ang < -np.pi:
        start_ang += 2 * np.pi
        end_ang += 2 * np.pi

    if end_ang > np.pi:
        return 4
    return 2


@njit(inline="always")
def count_segment_sweep_events(
    cell_x, cell_y,
    p1_x, p1_y,
    x_proj, d,
    seg_dx,
    seg_dy,
    half_len,
    max_x,
    butterfly_derivative,
    band_half_width,
    max_distance,
    min_angular_span,
):
    v1_x = p1_x - cell_x
    v1_y = p1_y - cell_y
    v2_x = v1_x + seg_dx
    v2_y = v1_y + seg_dy

    # point is straddling
    if abs(x_proj) <= half_len:
        # it's close enough, the segment will be split into two intervals
        dist1 = np.sqrt(v1_x*v1_x + v1_y*v1_y)
        dist2 = np.sqrt(v2_x*v2_x + v2_y*v2_y)
        th1 = np.pi / \
            2.0 if dist1 <= band_half_width else np.arcsin(
                band_half_width / dist1)
        th2 = np.pi / \
            2.0 if dist2 <= band_half_width else np.arcsin(
                band_half_width / dist2)

        ang1 = np.arctan2(v1_y, v1_x)
        ang2 = np.arctan2(v2_y, v2_x)

        p1_s, p1_e = ang1 - th1, ang1 + th1
        p2_s, p2_e = ang2 - th2, ang2 + th2

        ev_count = 0
        inv_count = 0
        if p1_e - p1_s >= min_angular_span:
            ev_count += count_emitted_events(p1_s, p1_e)
            inv_count += 1
        if p2_e - p2_s >= min_angular_span:
            ev_count += count_emitted_events(p2_s, p2_e)
            inv_count += 1
        return ev_count, inv_count

    # point is inside the butterfly
    elif abs(x_proj) < max_x:

        # compute y of the butterfly at that point
        max_butterfly_y = max(
            band_half_width, butterfly_derivative * abs(x_proj))

        if d > max_butterfly_y:
            return 0, 0

        dist1 = np.sqrt(v1_x*v1_x + v1_y*v1_y)
        dist2 = np.sqrt(v2_x*v2_x + v2_y*v2_y)

        # # if both are outside the circle then skip
        # # almost never gonna happen becase of the butterfly check but just in case
        if min(dist1, dist2) > max_distance + half_len:
            return 0, 0

        th1 = np.pi / \
            2.0 if dist1 <= band_half_width else np.arcsin(
                band_half_width / dist1)
        th2 = np.pi / \
            2.0 if dist2 <= band_half_width else np.arcsin(
                band_half_width / dist2)

        # Intersection of the point addmisable intervals is too small
        if min(2*th1, 2*th2) < min_angular_span:
            return 0, 0

        ang1 = np.arctan2(v1_y, v1_x)
        ang2 = np.arctan2(v2_y, v2_x)

        diff = ang2 - ang1
        if diff > np.pi:
            ang2 -= 2*np.pi
        elif diff < -np.pi:
            ang2 += 2*np.pi

        # points are too far apart to fit inside any band
        # shouldn't happen because of the butterfly checks but just in case
        if abs(ang2 - ang1) > (th1 + th2 + 1e-9):
            return 0, 0

        p1_s, p1_e = ang1 - th1, ang1 + th1
        p2_s, p2_e = ang2 - th2, ang2 + th2

        s = max(p1_s, p2_s)
        e = min(p1_e, p2_e)
        if e - s >= min_angular_span:
            return count_emitted_events(s, e), 1

    return 0, 0


@njit(inline="always")
def append_segment_sweep_events(
    i,
    cell_x, cell_y,
    p1_x, p1_y,
    x_proj, d,
    seg_dx,
    seg_dy,
    half_len,
    max_x,
    butterfly_derivative,
    band_half_width,
    max_distance,
    min_angular_span,
    event_phi,
    event_kind,
    event_inv_idx,
    inv_smin,
    inv_smax,
    ev_cnt,
    inv_cnt,
):
    v1_x = p1_x - cell_x
    v1_y = p1_y - cell_y
    v2_x = v1_x + seg_dx
    v2_y = v1_y + seg_dy

    if abs(x_proj) <= half_len:
        dist1 = np.sqrt(v1_x*v1_x + v1_y*v1_y)
        dist2 = np.sqrt(v2_x*v2_x + v2_y*v2_y)
        th1 = np.pi / \
            2.0 if dist1 <= band_half_width else np.arcsin(
                band_half_width / dist1)
        th2 = np.pi / \
            2.0 if dist2 <= band_half_width else np.arcsin(
                band_half_width / dist2)

        ang1 = np.arctan2(v1_y, v1_x)
        ang2 = np.arctan2(v2_y, v2_x)

        p1_s, p1_e = ang1 - th1, ang1 + th1
        p2_s, p2_e = ang2 - th2, ang2 + th2

        if p1_e - p1_s >= min_angular_span:
            idx_1 = inv_cnt
            inv_smin[idx_1] = 0.0
            inv_smax[idx_1] = dist1
            inv_cnt += 1

            ev_cnt = _emit_events(
                p1_s, p1_e, i, idx_1, event_phi, event_kind, event_inv_idx, ev_cnt)

        if p2_e - p2_s >= min_angular_span:
            idx_2 = inv_cnt
            inv_smin[idx_2] = 0.0
            inv_smax[idx_2] = dist2
            inv_cnt += 1

            ev_cnt = _emit_events(
                p2_s, p2_e, i, idx_2, event_phi, event_kind, event_inv_idx, ev_cnt)

        return ev_cnt, inv_cnt

    elif abs(x_proj) < max_x:
        max_butterfly_y = max(
            band_half_width, butterfly_derivative * abs(x_proj))

        if d > max_butterfly_y:
            return ev_cnt, inv_cnt

        dist1 = np.sqrt(v1_x*v1_x + v1_y*v1_y)
        dist2 = np.sqrt(v2_x*v2_x + v2_y*v2_y)

        if min(dist1, dist2) > max_distance + half_len:
            return ev_cnt, inv_cnt

        th1 = np.pi / \
            2.0 if dist1 <= band_half_width else np.arcsin(
                band_half_width / dist1)
        th2 = np.pi / \
            2.0 if dist2 <= band_half_width else np.arcsin(
                band_half_width / dist2)

        if min(2*th1, 2*th2) < min_angular_span:
            return ev_cnt, inv_cnt

        ang1 = np.arctan2(v1_y, v1_x)
        ang2 = np.arctan2(v2_y, v2_x)

        diff = ang2 - ang1
        if diff > np.pi:
            ang2 -= 2*np.pi
        elif diff < -np.pi:
            ang2 += 2*np.pi

        if abs(ang2 - ang1) > (th1 + th2 + 1e-9):
            return ev_cnt, inv_cnt

        p1_s, p1_e = ang1 - th1, ang1 + th1
        p2_s, p2_e = ang2 - th2, ang2 + th2

        s = max(p1_s, p2_s)
        e = min(p1_e, p2_e)
        if e - s >= min_angular_span:
            idx_p = inv_cnt
            inv_smin[idx_p] = min(dist1, dist2)
            inv_smax[idx_p] = max(dist1, dist2)
            inv_cnt += 1

            ev_cnt = _emit_events(
                s, e, i, idx_p, event_phi, event_kind, event_inv_idx, ev_cnt)

    return ev_cnt, inv_cnt


@njit(inline="always")
def _lower_bound_sorted(arr, start, count, value):
    lo = 0
    hi = count
    while lo < hi:
        mid = (lo + hi) // 2
        if arr[start + mid] < value:
            lo = mid + 1
        else:
            hi = mid
    return lo


@njit(inline="always")
def _sort_event_scratch(phi, kind, inv_idx, start, count):
    for i in range(1, count):
        p = phi[start + i]
        k = kind[start + i]
        inv = inv_idx[start + i]
        j = i - 1
        while j >= 0 and phi[start + j] > p:
            phi[start + j + 1] = phi[start + j]
            kind[start + j + 1] = kind[start + j]
            inv_idx[start + j + 1] = inv_idx[start + j]
            j -= 1
        phi[start + j + 1] = p
        kind[start + j + 1] = k
        inv_idx[start + j + 1] = inv


@njit(inline="always")
def _sort_float_scratch(values, start, count):
    for i in range(1, count):
        v = values[start + i]
        j = i - 1
        while j >= 0 and values[start + j] > v:
            values[start + j + 1] = values[start + j]
            j -= 1
        values[start + j + 1] = v


@njit(cache=True, parallel=True)
def process_sweep_grid_inverted(
    w: int,
    h: int,
    quantization_step: float,
    p1s: np.ndarray,
    p2s: np.ndarray,
    centers: np.ndarray,
    dirs: np.ndarray,
    lens: np.ndarray,
    normals: np.ndarray,
    band_half_width: float,
    min_distance: float,
    max_distance: float,
    angle_tol: float,
    alpha: float,
    top_k: int,
    min_angular_dist: float,
    min_angular_span: float,
):
    n_x = int(round(w / quantization_step))
    n_y = int(round(h / quantization_step))
    n_cells = n_x * n_y

    out_phis = np.zeros((n_cells, top_k), dtype=np.float64)
    out_scores = np.zeros((n_cells, top_k), dtype=np.float64)
    out_counts = np.zeros(n_cells, dtype=np.int32)

    (
        event_offsets,
        interval_offsets,
        event_phi_all,
        event_kind_all,
        event_inv_idx_all,
        inv_smin_all,
        inv_smax_all,
        event_counts,
    ) = build_cell_event_csr(
        w,
        h,
        quantization_step,
        p1s,
        p2s,
        centers,
        dirs,
        lens,
        normals,
        band_half_width,
        max_distance,
        angle_tol,
        min_angular_span,
    )

    max_events_per_cell = 1
    max_intervals_per_cell = 1
    for cell_idx in range(n_cells):
        event_count = event_offsets[cell_idx + 1] - event_offsets[cell_idx]
        interval_count = interval_offsets[cell_idx +
                                          1] - interval_offsets[cell_idx]
        if event_count > max_events_per_cell:
            max_events_per_cell = event_count
        if interval_count > max_intervals_per_cell:
            max_intervals_per_cell = interval_count

    n_threads = get_num_threads()
    max_atomic_edges = max_intervals_per_cell * 2
    max_uv = max_intervals_per_cell + 1
    max_plateaus = max_events_per_cell + 2

    sorted_event_phi = np.empty(
        n_threads * max_events_per_cell, dtype=np.float64)
    sorted_event_kind = np.empty(
        n_threads * max_events_per_cell, dtype=np.int8)
    sorted_event_inv_idx = np.empty(
        n_threads * max_events_per_cell, dtype=np.int32)

    all_edges_buf = np.empty(n_threads * max_atomic_edges, dtype=np.float64)
    bin_counts = np.empty(n_threads * max_atomic_edges, dtype=np.int32)
    start_bins = np.empty(n_threads * max_intervals_per_cell, dtype=np.int32)
    end_bins = np.empty(n_threads * max_intervals_per_cell, dtype=np.int32)

    U_buf = np.empty(n_threads * max_uv, dtype=np.float64)
    V_buf = np.empty(n_threads * max_uv, dtype=np.float64)
    L_buf = np.empty(n_threads * max_uv, dtype=np.float64)
    R_buf = np.empty(n_threads * max_uv, dtype=np.float64)

    plat_starts = np.empty(n_threads * max_plateaus, dtype=np.float64)
    plat_ends = np.empty(n_threads * max_plateaus, dtype=np.float64)
    plat_scores = np.empty(n_threads * max_plateaus, dtype=np.float64)
    cell_phis = np.empty(n_threads * max_plateaus, dtype=np.float64)
    cell_scores = np.empty(n_threads * max_plateaus, dtype=np.float64)

    for cell_idx in prange(n_cells):
        event_start = event_offsets[cell_idx]
        event_end = event_offsets[cell_idx + 1]
        num_events = event_end - event_start
        if num_events == 0:
            continue

        interval_start = interval_offsets[cell_idx]
        interval_end = interval_offsets[cell_idx + 1]
        interval_count = interval_end - interval_start
        if interval_count == 0:
            continue

        thread_id = get_thread_id()
        event_scratch_start = thread_id * max_events_per_cell
        interval_scratch_start = thread_id * max_intervals_per_cell
        edge_start = thread_id * max_atomic_edges
        uv_start = thread_id * max_uv
        plateau_start = thread_id * max_plateaus

        for i in range(num_events):
            sorted_event_phi[event_scratch_start +
                             i] = event_phi_all[event_start + i]
            sorted_event_kind[event_scratch_start +
                              i] = event_kind_all[event_start + i]
            sorted_event_inv_idx[event_scratch_start +
                                 i] = event_inv_idx_all[event_start + i] - interval_start
        _sort_event_scratch(sorted_event_phi, sorted_event_kind,
                            sorted_event_inv_idx, event_scratch_start, num_events)

        for i in range(interval_count):
            all_edges_buf[edge_start + i] = inv_smin_all[interval_start + i]
            all_edges_buf[edge_start + interval_count +
                          i] = inv_smax_all[interval_start + i]
        _sort_float_scratch(all_edges_buf, edge_start, interval_count * 2)

        atomic_count = 0
        for i in range(interval_count * 2):
            value = all_edges_buf[edge_start + i]
            if atomic_count == 0 or value > all_edges_buf[edge_start + atomic_count - 1]:
                all_edges_buf[edge_start + atomic_count] = value
                atomic_count += 1

        M = atomic_count - 1
        for i in range(interval_count):
            start_bins[interval_scratch_start + i] = _lower_bound_sorted(
                all_edges_buf, edge_start, atomic_count, inv_smin_all[interval_start + i])
            end_bins[interval_scratch_start + i] = _lower_bound_sorted(
                all_edges_buf, edge_start, atomic_count, inv_smax_all[interval_start + i])

        for i in range(M):
            bin_counts[edge_start + i] = 0

        phi_start = -np.pi
        current_score = 0.0
        num_plats = 0
        i = 0

        while i < num_events:
            curr_phi = sorted_event_phi[event_scratch_start + i]
            changed_in_cluster = False

            while i < num_events and sorted_event_phi[event_scratch_start + i] == curr_phi:
                idx = sorted_event_inv_idx[event_scratch_start + i]
                kind = sorted_event_kind[event_scratch_start + i]
                changed = apply_event_to_bins(
                    idx,
                    kind,
                    bin_counts[edge_start:],
                    start_bins[interval_scratch_start:],
                    end_bins[interval_scratch_start:],
                )
                if changed:
                    changed_in_cluster = True
                i += 1

            if changed_in_cluster:
                new_uv_count = extract_uv_coverage(
                    bin_counts[edge_start:],
                    all_edges_buf[edge_start:edge_start + atomic_count],
                    U_buf[uv_start:],
                    V_buf[uv_start:],
                    M,
                )

                new_score = 0.0
                if new_uv_count > 0:
                    _new_lr_count, area = extract_intervals_and_area(
                        U_buf[uv_start:uv_start + new_uv_count],
                        V_buf[uv_start:uv_start + new_uv_count],
                        alpha,
                        min_distance,
                        max_distance,
                        L_buf[uv_start:],
                        R_buf[uv_start:],
                        0,
                    )
                    if _new_lr_count > 0 and area > 0.1:
                        new_score = area
                    else:
                        new_score = 0.0

                if abs(new_score - current_score) > 1e-9:
                    if curr_phi > phi_start + 1e-9:
                        plat_starts[plateau_start + num_plats] = phi_start
                        plat_ends[plateau_start + num_plats] = curr_phi
                        plat_scores[plateau_start + num_plats] = current_score
                        num_plats += 1

                    phi_start = curr_phi
                    current_score = new_score

        if num_plats > 1:
            write_idx = 1
            for p in range(1, num_plats):
                if abs(plat_scores[plateau_start + p] - plat_scores[plateau_start + write_idx - 1]) <= 1e-9:
                    plat_ends[plateau_start + write_idx -
                              1] = plat_ends[plateau_start + p]
                else:
                    plat_starts[plateau_start +
                                write_idx] = plat_starts[plateau_start + p]
                    plat_ends[plateau_start +
                              write_idx] = plat_ends[plateau_start + p]
                    plat_scores[plateau_start +
                                write_idx] = plat_scores[plateau_start + p]
                    write_idx += 1
            num_plats = write_idx

            if num_plats > 1 and abs(plat_scores[plateau_start] - plat_scores[plateau_start + num_plats - 1]) <= 1e-9:
                span_0 = plat_ends[plateau_start] - plat_starts[plateau_start]
                plat_ends[plateau_start + num_plats - 1] += span_0

                for p in range(1, num_plats):
                    plat_starts[plateau_start + p -
                                1] = plat_starts[plateau_start + p]
                    plat_ends[plateau_start + p -
                              1] = plat_ends[plateau_start + p]
                    plat_scores[plateau_start + p -
                                1] = plat_scores[plateau_start + p]
                num_plats -= 1

        num_plateaus = 0
        for p in range(num_plats):
            phi_mid = (plat_starts[plateau_start + p] +
                       plat_ends[plateau_start + p]) / 2.0

            if phi_mid > np.pi:
                phi_mid -= 2 * np.pi
            elif phi_mid <= -np.pi:
                phi_mid += 2 * np.pi

            cell_phis[plateau_start + num_plateaus] = phi_mid
            cell_scores[plateau_start +
                        num_plateaus] = plat_scores[plateau_start + p]
            num_plateaus += 1

        out_counts[cell_idx] = extract_top_k_peaks(
            cell_phis[plateau_start:],
            cell_scores[plateau_start:],
            num_plateaus,
            top_k,
            min_angular_dist,
            out_phis,
            out_scores,
            cell_idx,
        )

    return (
        out_phis,
        out_scores,
        out_counts,
        np.mean(event_counts),
        np.min(event_counts),
        np.max(event_counts),
        np.median(event_counts),
    )
