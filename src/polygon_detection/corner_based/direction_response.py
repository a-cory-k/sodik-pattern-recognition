from numba import njit, prange, get_num_threads, get_thread_id
import numpy as np
from .fill_intervals import extract_intervals_and_area

REGION_CENTER = 0
REGION_RIGHT_WING = 1
REGION_LEFT_WING = 2


# Grid cell coordinates (xi, yi). Set to None to disable direction-response
# tracing.
# DEBUG_CELL = (45, 44)


@njit(inline="always")
def _wrap_angle_pi(a):
    """ Wrap angle to [-pi, pi). """
    two_pi = 2.0 * np.pi
    while a >= np.pi:
        a -= two_pi

    while a < -np.pi:
        a += two_pi

    return a


@njit(inline="always")
def _endpoint_interval(
    vx,
    vy,
    band_half_width,
):
    """
    Angular interval to a disk of radius band_half_width around an endpoint.

    Returns:
        ang_start, ang_end, dist
    """
    dist = np.sqrt(vx * vx + vy * vy)

    if dist <= band_half_width:
        th = 0.5 * np.pi
    else:
        th = np.arcsin(band_half_width / dist)

    ang = np.arctan2(vy, vx)

    return ang - th, ang + th, dist


@njit(inline="always")
def _write_direct_piece(
    piece_count,
    angle_start,
    angle_end,
    radial_start,
    radial_end,
    piece_start,
    a0,
    a1,
    r0,
    r1,
):
    idx = piece_start + piece_count
    angle_start[idx] = a0
    angle_end[idx] = a1
    radial_start[idx] = r0
    radial_end[idx] = r1
    return piece_count + 1


@njit(inline="always")
def _compute_direct_interval_pieces_for_local_cell(
    local_x,
    local_y,
    seg_len,
    band_half_width,
    max_distance,
    angle_tol,
    min_angular_span,
    region_id,
    angle_start,
    angle_end,
    radial_start,
    radial_end,
    piece_start,
):
    """
    Compute the raw relative angle intervals and radial coverage intervals for
    one segment/cell hit.

    This mirrors butterfly_tables._compute_interval_pieces_for_local_cell, but
    writes directly to small per-thread scratch buffers instead of using a
    quantized lookup table entry.
    """
    h = 0.5 * seg_len
    if h <= 1e-12:
        h = 1e-12
        seg_len = 2e-12

    b = band_half_width
    tan_angle_tol = np.tan(angle_tol)
    butterfly_derivative = b / h
    if tan_angle_tol < butterfly_derivative:
        butterfly_derivative = tan_angle_tol

    far_x = h + max_distance
    max_region_y = butterfly_derivative * (seg_len + max_distance)
    if max_region_y < b:
        max_region_y = b

    eval_local_x = local_x
    eval_local_y = local_y

    if region_id == REGION_CENTER:
        pass

    elif region_id == REGION_RIGHT_WING:
        if eval_local_x > far_x:
            eval_local_x = far_x

        eval_allowed_y = butterfly_derivative * eval_local_x
        if eval_allowed_y < b:
            eval_allowed_y = b
        if eval_allowed_y > max_region_y:
            eval_allowed_y = max_region_y

        if eval_local_y < -eval_allowed_y:
            eval_local_y = -eval_allowed_y
        elif eval_local_y > eval_allowed_y:
            eval_local_y = eval_allowed_y

    elif region_id == REGION_LEFT_WING:
        if eval_local_x < -far_x:
            eval_local_x = -far_x

        eval_allowed_y = butterfly_derivative * (-eval_local_x)
        if eval_allowed_y < b:
            eval_allowed_y = b
        if eval_allowed_y > max_region_y:
            eval_allowed_y = max_region_y

        if eval_local_y < -eval_allowed_y:
            eval_local_y = -eval_allowed_y
        elif eval_local_y > eval_allowed_y:
            eval_local_y = eval_allowed_y

    else:
        return 0

    v1_x = -h - eval_local_x
    v1_y = -eval_local_y

    v2_x = h - eval_local_x
    v2_y = -eval_local_y

    piece_count = 0

    if region_id == REGION_CENTER:
        p1_s, p1_e, dist1 = _endpoint_interval(v1_x, v1_y, b)
        p2_s, p2_e, dist2 = _endpoint_interval(v2_x, v2_y, b)

        if p1_e - p1_s >= min_angular_span:
            piece_count = _write_direct_piece(
                piece_count,
                angle_start,
                angle_end,
                radial_start,
                radial_end,
                piece_start,
                p1_s,
                p1_e,
                0.0,
                dist1,
            )

        if p2_e - p2_s >= min_angular_span:
            piece_count = _write_direct_piece(
                piece_count,
                angle_start,
                angle_end,
                radial_start,
                radial_end,
                piece_start,
                p2_s,
                p2_e,
                0.0,
                dist2,
            )

        return piece_count

    dist1 = np.sqrt(v1_x * v1_x + v1_y * v1_y)
    dist2 = np.sqrt(v2_x * v2_x + v2_y * v2_y)

    if dist1 < dist2:
        min_dist = dist1
        max_dist = dist2
    else:
        min_dist = dist2
        max_dist = dist1

    if min_dist > max_distance + h:
        return 0

    dist1_for_angle = min(dist1, max_distance)
    dist2_for_angle = min(dist2, max_distance)

    if dist1_for_angle <= b:
        th1 = 0.5 * np.pi
    else:
        th1 = np.arcsin(b / dist1_for_angle)

    if dist2_for_angle <= b:
        th2 = 0.5 * np.pi
    else:
        th2 = np.arcsin(b / dist2_for_angle)

    if min(2.0 * th1, 2.0 * th2) < min_angular_span:
        return 0

    ang1 = np.arctan2(v1_y, v1_x)
    ang2 = np.arctan2(v2_y, v2_x)

    diff = ang2 - ang1
    if diff > np.pi:
        ang2 -= 2.0 * np.pi
    elif diff < -np.pi:
        ang2 += 2.0 * np.pi

    if abs(ang2 - ang1) > th1 + th2 + 1e-9:
        return 0

    p1_s = ang1 - th1
    p1_e = ang1 + th1

    p2_s = ang2 - th2
    p2_e = ang2 + th2

    s = p1_s
    if p2_s > s:
        s = p2_s

    e = p1_e
    if p2_e < e:
        e = p2_e

    if e - s >= min_angular_span:
        piece_count = _write_direct_piece(
            piece_count,
            angle_start,
            angle_end,
            radial_start,
            radial_end,
            piece_start,
            s,
            e,
            min_dist,
            max_dist,
        )

    return piece_count


@njit(parallel=True)
def compute_segment_angles(dirs):
    """ Precompute exact segment angle for each segment. """
    n = dirs.shape[0]
    out = np.empty(n, dtype=np.float64)
    for i in prange(n):
        out[i] = np.arctan2(dirs[i, 1], dirs[i, 0])
    return out
# ---------------------------------------------------------------------
# Event-driven angular sweep implementation
# ---------------------------------------------------------------------


@njit(inline="always")
def _emit_one_nonwrapped_interval(
    start_phi,
    end_phi,
    interval_idx,
    event_phi,
    event_kind,
    event_inv_idx,
    event_count,
):
    """
    Emit +1 at start_phi and -1 at end_phi.

    Assumes:
        -pi <= start_phi <= end_phi <= pi
    """
    if end_phi <= start_phi:
        return event_count

    event_phi[event_count] = start_phi
    event_kind[event_count] = 1
    event_inv_idx[event_count] = interval_idx
    event_count += 1

    event_phi[event_count] = end_phi
    event_kind[event_count] = -1
    event_inv_idx[event_count] = interval_idx
    event_count += 1

    return event_count


@njit(inline="always")
def _emit_circular_interval_events(
    a0_relative,
    a1_relative,
    segment_angle,
    interval_idx,
    event_phi,
    event_kind,
    event_inv_idx,
    event_count,
):
    """
    Emit angular events for relative interval [a0_relative, a1_relative]
    rotated by segment_angle.

    The interval is split if it wraps around [-pi, pi).
    """
    two_pi = 2.0 * np.pi

    g0 = a0_relative + segment_angle
    g1 = a1_relative + segment_angle

    width = g1 - g0
    if width <= 0.0:
        return event_count

    if width >= two_pi:
        return _emit_one_nonwrapped_interval(
            -np.pi,
            np.pi,
            interval_idx,
            event_phi,
            event_kind,
            event_inv_idx,
            event_count,
        )

    s = _wrap_angle_pi(g0)
    e = s + width

    if e <= np.pi:
        event_count = _emit_one_nonwrapped_interval(
            s,
            e,
            interval_idx,
            event_phi,
            event_kind,
            event_inv_idx,
            event_count,
        )
    else:
        event_count = _emit_one_nonwrapped_interval(
            s,
            np.pi,
            interval_idx,
            event_phi,
            event_kind,
            event_inv_idx,
            event_count,
        )

        event_count = _emit_one_nonwrapped_interval(
            -np.pi,
            e - two_pi,
            interval_idx,
            event_phi,
            event_kind,
            event_inv_idx,
            event_count,
        )

    return event_count


@njit(inline="always")
def _lower_bound_sorted(arr, start, n, value):
    lo = 0
    hi = n

    while lo < hi:
        mid = (lo + hi) // 2
        if arr[start + mid] < value:
            lo = mid + 1
        else:
            hi = mid

    return lo


@njit
def _sort_event_scratch(event_phi, event_kind, event_inv_idx, start, n):
    """
    Stable insertion sort by phi.

    Event counts are usually small enough that this is fine.
    """
    for i in range(1, n):
        phi = event_phi[start + i]
        kind = event_kind[start + i]
        inv_idx = event_inv_idx[start + i]

        j = i - 1
        while j >= 0 and event_phi[start + j] > phi:
            event_phi[start + j + 1] = event_phi[start + j]
            event_kind[start + j + 1] = event_kind[start + j]
            event_inv_idx[start + j + 1] = event_inv_idx[start + j]
            j -= 1

        event_phi[start + j + 1] = phi
        event_kind[start + j + 1] = kind
        event_inv_idx[start + j + 1] = inv_idx


@njit
def _sort_float_scratch(arr, start, n):
    """
    Insertion sort for small float scratch arrays.
    """
    for i in range(1, n):
        value = arr[start + i]

        j = i - 1
        while j >= 0 and arr[start + j] > value:
            arr[start + j + 1] = arr[start + j]
            j -= 1

        arr[start + j + 1] = value


@njit(inline="always")
def apply_event_to_bins_offset(
    interval_idx,
    kind,
    bin_counts,
    edge_start,
    start_bins,
    interval_start,
    end_bins,
):
    """
    Applies +1/-1 to atomic radial bins for one active interval.

    Returns True if binary coverage changed.
    """
    coverage_changed = False

    start_idx = start_bins[interval_start + interval_idx]
    end_idx = end_bins[interval_start + interval_idx]

    for j in range(start_idx, end_idx):
        pos = edge_start + j
        old_val = bin_counts[pos]
        new_val = old_val + kind
        bin_counts[pos] = new_val

        if (old_val == 0 and new_val > 0) or (old_val > 0 and new_val == 0):
            coverage_changed = True

    return coverage_changed


@njit(inline="always")
def extract_uv_coverage_offset(
    bin_counts,
    edge_start,
    atomic_edges,
    atomic_start,
    U_out,
    V_out,
    uv_start,
    M,
):
    """
    Extract active U/V radial coverage from atomic radial bins.

    M = number of atomic bins = atomic_count - 1.
    """
    in_coverage = False
    uv_count = 0

    for j in range(M):
        active = bin_counts[edge_start + j] > 0

        if active and not in_coverage:
            U_out[uv_start + uv_count] = atomic_edges[atomic_start + j]
            in_coverage = True

        elif not active and in_coverage:
            V_out[uv_start + uv_count] = atomic_edges[atomic_start + j]
            uv_count += 1
            in_coverage = False

    if in_coverage:
        V_out[uv_start + uv_count] = atomic_edges[atomic_start + M]
        uv_count += 1

    return uv_count


@njit(inline="always")
def _mark_nonwrapped_interval_bins(
    angle_start_phi,
    angle_end_phi,
    radial_start_value,
    radial_end_value,
    angle_bin_count,
    radial_bin_size,
    radial_bin_count,
    matrix,
    matrix_start,
):
    if angle_end_phi <= angle_start_phi or radial_end_value <= radial_start_value:
        return

    angle_bin_width = 2.0 * np.pi / angle_bin_count

    a0 = int(np.floor((angle_start_phi + np.pi) / angle_bin_width))
    a1 = int(np.ceil((angle_end_phi + np.pi) / angle_bin_width)) - 1

    if a0 < 0:
        a0 = 0
    if a1 >= angle_bin_count:
        a1 = angle_bin_count - 1
    if a1 < a0:
        return

    r0 = int(np.floor(radial_start_value / radial_bin_size))
    r1 = int(np.ceil(radial_end_value / radial_bin_size)) - 1

    if r0 < 0:
        r0 = 0
    if r1 >= radial_bin_count:
        r1 = radial_bin_count - 1
    if r1 < r0:
        return

    for ai in range(a0, a1 + 1):
        row_start = matrix_start + ai * radial_bin_count
        for ri in range(r0, r1 + 1):
            matrix[row_start + ri] += 1


@njit(inline="always")
def _mark_circular_interval_bins(
    a0_relative,
    a1_relative,
    segment_angle,
    radial_start_value,
    radial_end_value,
    angle_bin_count,
    radial_bin_size,
    radial_bin_count,
    matrix,
    matrix_start,
):
    two_pi = 2.0 * np.pi
    g0 = a0_relative + segment_angle
    g1 = a1_relative + segment_angle

    width = g1 - g0
    if width <= 0.0:
        return

    if width >= two_pi:
        _mark_nonwrapped_interval_bins(
            -np.pi,
            np.pi,
            radial_start_value,
            radial_end_value,
            angle_bin_count,
            radial_bin_size,
            radial_bin_count,
            matrix,
            matrix_start,
        )
        return

    s = _wrap_angle_pi(g0)
    e = s + width

    if e <= np.pi:
        _mark_nonwrapped_interval_bins(
            s,
            e,
            radial_start_value,
            radial_end_value,
            angle_bin_count,
            radial_bin_size,
            radial_bin_count,
            matrix,
            matrix_start,
        )
    else:
        _mark_nonwrapped_interval_bins(
            s,
            np.pi,
            radial_start_value,
            radial_end_value,
            angle_bin_count,
            radial_bin_size,
            radial_bin_count,
            matrix,
            matrix_start,
        )
        _mark_nonwrapped_interval_bins(
            -np.pi,
            e - two_pi,
            radial_start_value,
            radial_end_value,
            angle_bin_count,
            radial_bin_size,
            radial_bin_count,
            matrix,
            matrix_start,
        )


@njit(inline="always")
def _coverage_row_changed(
    matrix,
    matrix_start,
    row_a,
    row_b,
    radial_bin_count,
):
    a_start = matrix_start + row_a * radial_bin_count
    b_start = matrix_start + row_b * radial_bin_count

    for ri in range(radial_bin_count):
        a_active = matrix[a_start + ri] > 0
        b_active = matrix[b_start + ri] > 0
        if a_active != b_active:
            return True

    return False


@njit(inline="always")
def _extract_uv_coverage_from_matrix_row(
    matrix,
    matrix_start,
    angle_bin_idx,
    radial_bin_size,
    radial_bin_count,
    U_out,
    V_out,
    uv_start,
):
    row_start = matrix_start + angle_bin_idx * radial_bin_count
    in_coverage = False
    uv_count = 0

    for ri in range(radial_bin_count):
        active = matrix[row_start + ri] > 0

        if active and not in_coverage:
            U_out[uv_start + uv_count] = ri * radial_bin_size
            in_coverage = True

        elif not active and in_coverage:
            V_out[uv_start + uv_count] = ri * radial_bin_size
            uv_count += 1
            in_coverage = False

    if in_coverage:
        V_out[uv_start + uv_count] = radial_bin_count * radial_bin_size
        uv_count += 1

    return uv_count


@njit
def extract_top_k_peaks_from_histogram(
    score_hist,
    hist_start,
    angle_bin_count,
    top_k,
    min_angular_dist,
    out_phis,
    out_scores,
    out_counts,
    cell_idx,
):
    eps = 1e-9
    bin_width = 2.0 * np.pi / angle_bin_count
    written = 0

    for _ in range(top_k):
        best_i = -1
        best_score = 0.0
        best_phi = 0.0

        for i in range(angle_bin_count):
            s = score_hist[hist_start + i]
            if s <= eps:
                continue

            prev_i = i - 1
            if prev_i < 0:
                prev_i = angle_bin_count - 1

            next_i = i + 1
            if next_i >= angle_bin_count:
                next_i = 0

            prev_s = score_hist[hist_start + prev_i]
            next_s = score_hist[hist_start + next_i]

            if s < prev_s - eps:
                continue
            if s < next_s - eps:
                continue

            plateau_start = i
            scanned = 0
            while scanned < angle_bin_count:
                prev_i = plateau_start - 1
                if prev_i < 0:
                    prev_i = angle_bin_count - 1

                if abs(score_hist[hist_start + prev_i] - s) > eps:
                    break

                plateau_start = prev_i
                scanned += 1

            plateau_end = i
            scanned = 0
            while scanned < angle_bin_count:
                next_i = plateau_end + 1
                if next_i >= angle_bin_count:
                    next_i = 0

                if abs(score_hist[hist_start + next_i] - s) > eps:
                    break

                plateau_end = next_i
                scanned += 1

            if plateau_start <= plateau_end:
                mid_bin = 0.5 * (plateau_start + plateau_end + 1.0)
            else:
                plateau_len = angle_bin_count - plateau_start + plateau_end + 1
                mid_bin = plateau_start + 0.5 * plateau_len

            phi = _wrap_angle_pi(-np.pi + mid_bin * bin_width)

            ok = True
            for j in range(written):
                diff = abs(phi - out_phis[cell_idx, j])
                if diff > np.pi:
                    diff = 2.0 * np.pi - diff

                if diff < min_angular_dist:
                    ok = False
                    break

            if not ok:
                continue

            if best_i < 0 or s > best_score:
                best_i = i
                best_score = s
                best_phi = phi

        if best_i < 0:
            break

        out_phis[cell_idx, written] = best_phi
        out_scores[cell_idx, written] = best_score
        written += 1

        # Suppress the whole equal-score plateau that produced this peak.
        s = score_hist[hist_start + best_i]
        i = best_i
        while True:
            prev_i = i - 1
            if prev_i < 0:
                prev_i = angle_bin_count - 1

            if abs(score_hist[hist_start + prev_i] - s) > eps:
                break

            i = prev_i
            if i == best_i:
                break

        while True:
            score_hist[hist_start + i] = 0.0

            next_i = i + 1
            if next_i >= angle_bin_count:
                next_i = 0

            if next_i == i:
                break
            if abs(score_hist[hist_start + next_i] - s) > eps:
                break

            i = next_i

    out_counts[cell_idx] = written


@njit(inline="always")
def _record_plateau(
    start_phi,
    end_phi,
    score,
    plat_starts,
    plat_ends,
    plat_scores,
    plateau_start,
    num_plats,
):
    eps = 1e-9

    if end_phi <= start_phi + eps:
        return num_plats

    # Keep zero-score gaps too. They matter for plateau separation.
    plat_starts[plateau_start + num_plats] = start_phi
    plat_ends[plateau_start + num_plats] = end_phi
    plat_scores[plateau_start + num_plats] = score

    return num_plats + 1


@njit
def merge_same_score_plateaus_circular(
    plat_starts,
    plat_ends,
    plat_scores,
    plateau_start,
    num_plats,
):
    """
    Merge adjacent same-score plateaus, including the circular boundary.

    Zero-score gaps are preserved as zero-score plateaus, so equal positive
    plateaus separated by a zero gap are NOT merged.
    """
    eps = 1e-9

    if num_plats <= 1:
        return num_plats

    write_idx = 0

    for p in range(num_plats):
        s = plat_scores[plateau_start + p]

        if write_idx == 0:
            plat_starts[plateau_start] = plat_starts[plateau_start + p]
            plat_ends[plateau_start] = plat_ends[plateau_start + p]
            plat_scores[plateau_start] = s
            write_idx = 1
        else:
            prev = write_idx - 1
            prev_s = plat_scores[plateau_start + prev]

            if abs(prev_s - s) <= eps:
                plat_ends[plateau_start + prev] = plat_ends[plateau_start + p]
            else:
                plat_starts[plateau_start +
                            write_idx] = plat_starts[plateau_start + p]
                plat_ends[plateau_start +
                          write_idx] = plat_ends[plateau_start + p]
                plat_scores[plateau_start + write_idx] = s
                write_idx += 1

    num_plats = write_idx

    # Circular merge: last plateau touches +pi, first touches -pi.
    if num_plats > 1:
        first_score = plat_scores[plateau_start]
        last_score = plat_scores[plateau_start + num_plats - 1]

        first_starts_at_neg_pi = abs(
            plat_starts[plateau_start] + np.pi) <= 1e-9
        last_ends_at_pos_pi = abs(
            plat_ends[plateau_start + num_plats - 1] - np.pi) <= 1e-9

        if first_starts_at_neg_pi and last_ends_at_pos_pi and abs(first_score - last_score) <= eps:
            # Represent wrapped merged plateau as:
            #   [last_start, first_end + 2pi]
            last_idx = plateau_start + num_plats - 1
            first_idx = plateau_start

            merged_start = plat_starts[last_idx]
            merged_end = plat_ends[first_idx] + 2.0 * np.pi

            plat_starts[first_idx] = merged_start
            plat_ends[first_idx] = merged_end
            plat_scores[first_idx] = first_score

            # Shift middle plateaus left.
            for p in range(1, num_plats - 1):
                plat_starts[plateau_start + p] = plat_starts[plateau_start + p]
                plat_ends[plateau_start + p] = plat_ends[plateau_start + p]
                plat_scores[plateau_start + p] = plat_scores[plateau_start + p]

            num_plats -= 1

    return num_plats


@njit
def extract_top_k_peaks_from_plateaus(
    plat_starts,
    plat_ends,
    plat_scores,
    plateau_start,
    num_plats,
    top_k,
    min_angular_dist,
    out_phis,
    out_scores,
    out_counts,
    cell_idx,
):
    """
    Extract top-k positive local maxima from angular plateaus.

    Important behavior:
        - zero-score gaps separate positive plateaus
        - adjacent equal-score plateaus should already be merged
        - flat positive regions produce one candidate at their midpoint
        - circular wrap is handled
    """
    eps = 1e-9

    written = 0

    for _ in range(top_k):
        best_p = -1
        best_score = 0.0
        best_phi = 0.0

        for p in range(num_plats):
            s = plat_scores[plateau_start + p]
            if s <= eps:
                continue

            prev_p = p - 1
            if prev_p < 0:
                prev_p = num_plats - 1

            next_p = p + 1
            if next_p >= num_plats:
                next_p = 0

            prev_s = plat_scores[plateau_start + prev_p]
            next_s = plat_scores[plateau_start + next_p]

            # Local max with zero gaps respected.
            if s < prev_s - eps:
                continue
            if s < next_s - eps:
                continue

            mid = 0.5 * (
                plat_starts[plateau_start + p]
                + plat_ends[plateau_start + p]
            )

            phi = _wrap_angle_pi(mid)

            ok = True
            for j in range(written):
                diff = abs(phi - out_phis[cell_idx, j])
                if diff > np.pi:
                    diff = 2.0 * np.pi - diff

                if diff < min_angular_dist:
                    ok = False
                    break

            if not ok:
                continue

            if best_p < 0 or s > best_score:
                best_p = p
                best_score = s
                best_phi = phi

        if best_p < 0:
            break

        out_phis[cell_idx, written] = best_phi
        out_scores[cell_idx, written] = best_score
        written += 1

        # Suppress this plateau so next iteration finds another one.
        plat_scores[plateau_start + best_p] = 0.0

    out_counts[cell_idx] = written


@njit(parallel=True)
def process_cells_with_direct_intervals_binary_matrix_sweep(
    w,
    h,
    quantization_step,
    offsets,
    hit_segment_ids,
    hit_region_ids,
    centers,
    dirs,
    normals,
    segment_angles,
    lens,
    band_half_width,
    angle_tol,
    min_angular_span,
    alpha,
    min_distance,
    max_distance,
    top_k,
    min_angular_dist,
    angle_bin_count,
    radial_bin_size,
):
    """
    Direction response using fixed angle/radial occupancy matrices.

    Each worker thread owns one scratch matrix:
        angle_bin_count x ceil(max_distance / radial_bin_size)

    Direct angle/radial interval pieces are rasterized into the matrix. The
    angle sweep then visits every angle bin, extracts U/V coverage intervals
    from the active radial bins, and recomputes the score only when coverage
    differs from the previous angle bin.
    """
    n_x = int(round(w / quantization_step))
    n_y = int(round(h / quantization_step))
    n_cells = n_x * n_y

    radial_bin_count = int(np.ceil(max_distance / radial_bin_size))
    if radial_bin_count < 1:
        radial_bin_count = 1

    out_phis = np.zeros((n_cells, top_k), dtype=np.float64)
    out_scores = np.zeros((n_cells, top_k), dtype=np.float64)
    out_counts = np.zeros(n_cells, dtype=np.int32)

    n_threads = get_num_threads()
    matrix_size = angle_bin_count * radial_bin_count

    matrix = np.empty(n_threads * matrix_size, dtype=np.int32)
    score_hist = np.empty(n_threads * angle_bin_count, dtype=np.float64)
    direct_angle_start = np.empty(n_threads * 2, dtype=np.float64)
    direct_angle_end = np.empty(n_threads * 2, dtype=np.float64)
    direct_radial_start = np.empty(n_threads * 2, dtype=np.float64)
    direct_radial_end = np.empty(n_threads * 2, dtype=np.float64)

    max_uv = radial_bin_count + 1
    U_buf = np.empty(n_threads * max_uv, dtype=np.float64)
    V_buf = np.empty(n_threads * max_uv, dtype=np.float64)
    L_buf = np.empty(n_threads * max_uv, dtype=np.float64)
    R_buf = np.empty(n_threads * max_uv, dtype=np.float64)

    q = quantization_step

    for cell_idx in prange(n_cells):
        start = offsets[cell_idx]
        end = offsets[cell_idx + 1]

        yi = cell_idx // n_x
        xi = cell_idx - yi * n_x

        cell_x = (xi + 0.5) * q
        cell_y = (yi + 0.5) * q

        if end - start <= 1:
            continue

        thread_id = get_thread_id()
        matrix_start = thread_id * matrix_size
        hist_start = thread_id * angle_bin_count
        piece_start = thread_id * 2
        uv_start = thread_id * max_uv

        for i in range(matrix_size):
            matrix[matrix_start + i] = 0

        for i in range(angle_bin_count):
            score_hist[hist_start + i] = 0.0

        had_piece = False

        for hit_idx in range(start, end):
            seg_idx = hit_segment_ids[hit_idx]
            region_id = hit_region_ids[hit_idx]
            segment_angle = segment_angles[seg_idx]

            dx = cell_x - centers[seg_idx, 0]
            dy = cell_y - centers[seg_idx, 1]

            local_x = dx * dirs[seg_idx, 0] + dy * dirs[seg_idx, 1]
            local_y = dx * normals[seg_idx, 0] + dy * normals[seg_idx, 1]

            n_pieces = _compute_direct_interval_pieces_for_local_cell(
                local_x,
                local_y,
                lens[seg_idx],
                band_half_width,
                max_distance,
                angle_tol,
                min_angular_span,
                region_id,
                direct_angle_start,
                direct_angle_end,
                direct_radial_start,
                direct_radial_end,
                piece_start,
            )

            for p in range(n_pieces):
                piece_idx = piece_start + p
                r0 = direct_radial_start[piece_idx]
                r1 = direct_radial_end[piece_idx]

                if r1 <= r0:
                    continue

                _mark_circular_interval_bins(
                    direct_angle_start[piece_idx],
                    direct_angle_end[piece_idx],
                    segment_angle,
                    r0,
                    r1,
                    angle_bin_count,
                    radial_bin_size,
                    radial_bin_count,
                    matrix,
                    matrix_start,
                )
                had_piece = True

        if not had_piece:
            continue

        current_score = 0.0

        for ai in range(angle_bin_count):
            changed = True
            if ai > 0:
                changed = _coverage_row_changed(
                    matrix,
                    matrix_start,
                    ai - 1,
                    ai,
                    radial_bin_count,
                )

            if changed:
                uv_count = _extract_uv_coverage_from_matrix_row(
                    matrix,
                    matrix_start,
                    ai,
                    radial_bin_size,
                    radial_bin_count,
                    U_buf,
                    V_buf,
                    uv_start,
                )

                new_score = 0.0
                if uv_count > 0:
                    lr_count, area = extract_intervals_and_area(
                        U_buf[uv_start:uv_start + uv_count],
                        V_buf[uv_start:uv_start + uv_count],
                        alpha,
                        min_distance,
                        max_distance,
                        L_buf[uv_start:],
                        R_buf[uv_start:],
                        0,
                    )

                    if lr_count > 0 and area > 0.1:
                        new_score = area

                current_score = new_score

            score_hist[hist_start + ai] = current_score

        extract_top_k_peaks_from_histogram(
            score_hist,
            hist_start,
            angle_bin_count,
            top_k,
            min_angular_dist,
            out_phis,
            out_scores,
            out_counts,
            cell_idx,
        )

    return out_phis, out_scores, out_counts


@njit(parallel=True)
def process_cells_with_direct_intervals_event_sweep(
    w,
    h,
    quantization_step,
    offsets,
    hit_segment_ids,
    hit_region_ids,
    centers,
    dirs,
    normals,
    segment_angles,
    lens,
    band_half_width,
    angle_tol,
    min_angular_span,
    alpha,
    min_distance,
    max_distance,
    top_k,
    min_angular_dist,
):
    """
    Event-driven replacement for the dense angle-bin version.

    For each cell:
        1. Read active segment hits.
        2. Compute exact per-hit angle/radial interval pieces.
        3. Emit angular start/end events.
        4. Build atomic radial bins from all radial interval edges.
        5. Sweep angular events.
        6. Maintain active radial atomic-bin counts.
        7. Extract U/V coverage only when radial coverage changes.
        8. Score with extract_intervals_and_area(...).
        9. Build score plateaus and extract top-k angular peaks.
    """
    n_x = int(round(w / quantization_step))
    n_y = int(round(h / quantization_step))
    n_cells = n_x * n_y

    out_phis = np.zeros((n_cells, top_k), dtype=np.float64)
    out_scores = np.zeros((n_cells, top_k), dtype=np.float64)
    out_counts = np.zeros(n_cells, dtype=np.int32)

    # Determine worst-case hits per cell.
    max_hits = 1
    for i in range(n_cells):
        c = offsets[i + 1] - offsets[i]
        if c > max_hits:
            max_hits = c

    # Worst case:
    #   2 pieces per hit
    #   each piece wraps into 2 angular intervals
    #   each interval emits start/end events
    max_intervals = max_hits * 2
    max_events = max_hits * 8
    max_edges = max_intervals * 2
    max_uv = max_edges + 1
    max_plateaus = max_events + 2

    n_threads = get_num_threads()

    event_phi = np.empty(n_threads * max_events, dtype=np.float64)
    event_kind = np.empty(n_threads * max_events, dtype=np.int32)
    event_inv_idx = np.empty(n_threads * max_events, dtype=np.int32)

    inv_smin = np.empty(n_threads * max_intervals, dtype=np.float64)
    inv_smax = np.empty(n_threads * max_intervals, dtype=np.float64)

    all_edges = np.empty(n_threads * max_edges, dtype=np.float64)
    bin_counts = np.empty(n_threads * max_edges, dtype=np.int32)

    start_bins = np.empty(n_threads * max_intervals, dtype=np.int32)
    end_bins = np.empty(n_threads * max_intervals, dtype=np.int32)

    U_buf = np.empty(n_threads * max_uv, dtype=np.float64)
    V_buf = np.empty(n_threads * max_uv, dtype=np.float64)
    L_buf = np.empty(n_threads * max_uv, dtype=np.float64)
    R_buf = np.empty(n_threads * max_uv, dtype=np.float64)

    plat_starts = np.empty(n_threads * max_plateaus, dtype=np.float64)
    plat_ends = np.empty(n_threads * max_plateaus, dtype=np.float64)
    plat_scores = np.empty(n_threads * max_plateaus, dtype=np.float64)
    direct_angle_start = np.empty(n_threads * 2, dtype=np.float64)
    direct_angle_end = np.empty(n_threads * 2, dtype=np.float64)
    direct_radial_start = np.empty(n_threads * 2, dtype=np.float64)
    direct_radial_end = np.empty(n_threads * 2, dtype=np.float64)

    q = quantization_step
    # debug_enabled = DEBUG_CELL is not None
    # debug_x = -1
    # debug_y = -1
    # if debug_enabled:
    #     debug_x = int(DEBUG_CELL[0])
    #     debug_y = int(DEBUG_CELL[1])

    for cell_idx in prange(n_cells):
        start = offsets[cell_idx]
        end = offsets[cell_idx + 1]

        yi = cell_idx // n_x
        xi = cell_idx - yi * n_x
        # debug_this_cell = debug_enabled and xi == debug_x and yi == debug_y

        cell_x = (xi + 0.5) * q
        cell_y = (yi + 0.5) * q

        # if debug_this_cell:
        #     logger.debug(
        #         "DEBUG_CELL ({}, {}) cell_idx={} world=({:.3f}, {:.3f}) "
        #         "hit_count={} hit_range=[{}, {})",
        #         xi,
        #         yi,
        #         cell_idx,
        #         cell_x,
        #         cell_y,
        #         end - start,
        #         start,
        #         end,
        #     )

        if end - start <= 1:
            #     if debug_this_cell:
            #         logger.debug(
            #             "DEBUG_CELL ({}, {}) skipped: hit_count <= 1, no corner possible",
            #             xi,
            #             yi,
            #         )
            #     # If only one hit, skip, because there can be no corner
            continue
            # pass

        thread_id = get_thread_id()

        event_start = thread_id * max_events
        interval_start = thread_id * max_intervals
        edge_start = thread_id * max_edges
        uv_start = thread_id * max_uv
        plateau_start = thread_id * max_plateaus
        piece_start = thread_id * 2

        event_count = 0
        interval_count = 0

        # ------------------------------------------------------------
        # Compute interval pieces and emit angular events.
        # ------------------------------------------------------------
        for hit_idx in range(start, end):
            seg_idx = hit_segment_ids[hit_idx]
            region_id = hit_region_ids[hit_idx]

            segment_angle = segment_angles[seg_idx]

            dx = cell_x - centers[seg_idx, 0]
            dy = cell_y - centers[seg_idx, 1]

            local_x = dx * dirs[seg_idx, 0] + dy * dirs[seg_idx, 1]
            local_y = dx * normals[seg_idx, 0] + dy * normals[seg_idx, 1]

            n_pieces = _compute_direct_interval_pieces_for_local_cell(
                local_x,
                local_y,
                lens[seg_idx],
                band_half_width,
                max_distance,
                angle_tol,
                min_angular_span,
                region_id,
                direct_angle_start,
                direct_angle_end,
                direct_radial_start,
                direct_radial_end,
                piece_start,
            )

            # if debug_this_cell:
            #     logger.debug(
            #         "DEBUG_CELL hit {}: seg={} region={} segment_angle={:.2f}deg "
            #         "local=({:.3f}, {:.3f}) piece_count={}",
            #         hit_idx - start,
            #         int(seg_idx),
            #         int(region_id),
            #         float(np.rad2deg(segment_angle)),
            #         float(local_x),
            #         float(local_y),
            #         int(n_pieces),
            #     )

            for p in range(n_pieces):
                piece_idx = piece_start + p
                r0 = direct_radial_start[piece_idx]
                r1 = direct_radial_end[piece_idx]

                if r1 <= r0:
                    # if debug_this_cell:
                    #     logger.debug(
                    #         "DEBUG_CELL hit {} piece {} skipped: r1 <= r0 ({:.3f} <= {:.3f})",
                    #         hit_idx - start,
                    #         p,
                    #         float(r1),
                    #         float(r0),
                    #     )
                    continue

                # if r1 <= min_distance:
                #     continue

                # if r0 >= max_distance:
                #     continue

                # if r0 < min_distance:
                #     r0 = min_distance

                # if r1 > max_distance:
                #     r1 = max_distance

                # if r1 <= r0:
                #     continue

                if interval_count >= max_intervals:
                    # if debug_this_cell:
                    #     logger.debug(
                    #         "DEBUG_CELL hit {} piece {} skipped: interval_count {} >= max_intervals {}",
                    #         hit_idx - start,
                    #         p,
                    #         interval_count,
                    #         max_intervals,
                    #     )
                    continue
                    # assert interval_count < max_intervals, "Exceeded max intervals per cell"

                inv_idx = interval_count
                inv_smin[interval_start + inv_idx] = r0
                inv_smax[interval_start + inv_idx] = r1
                interval_count += 1

                a0 = direct_angle_start[piece_idx]
                a1 = direct_angle_end[piece_idx]

                event_count = _emit_circular_interval_events(
                    a0,
                    a1,
                    segment_angle,
                    inv_idx,
                    event_phi,
                    event_kind,
                    event_inv_idx,
                    event_start + event_count,
                ) - event_start

                # if debug_this_cell:
                #     logger.debug(
                #         "DEBUG_CELL hit {} piece {} accepted: interval_idx={} "
                #         "interval_count={} event_count={}",
                #         hit_idx - start,
                #         p,
                #         inv_idx,
                #         interval_count,
                #         event_count,
                #     )

        if interval_count == 0 or event_count == 0:
            # if debug_this_cell:
            #     logger.debug(
            #         "DEBUG_CELL ({}, {}) skipped after direct interval computation: interval_count={} event_count={}",
            #         xi,
            #         yi,
            #         interval_count,
            #         event_count,
            #     )
            continue

        # ------------------------------------------------------------
        # Sort angular events.
        # ------------------------------------------------------------
        _sort_event_scratch(
            event_phi,
            event_kind,
            event_inv_idx,
            event_start,
            event_count,
        )

        # ------------------------------------------------------------
        # Build sorted unique radial atomic edges.
        # ------------------------------------------------------------
        for i in range(interval_count):
            all_edges[edge_start + 2 * i] = inv_smin[interval_start + i]
            all_edges[edge_start + 2 * i + 1] = inv_smax[interval_start + i]

        raw_edge_count = interval_count * 2

        _sort_float_scratch(
            all_edges,
            edge_start,
            raw_edge_count,
        )

        atomic_count = 0
        for i in range(raw_edge_count):
            value = all_edges[edge_start + i]
            if atomic_count == 0 or value > all_edges[edge_start + atomic_count - 1] + 1e-9:
                all_edges[edge_start + atomic_count] = value
                atomic_count += 1

        if atomic_count < 2:
            # if debug_this_cell:
            #     logger.debug(
            #         "DEBUG_CELL ({}, {}) skipped: atomic_count={}",
            #         xi,
            #         yi,
            #         atomic_count,
            #     )
            continue

        M = atomic_count - 1

        for i in range(M):
            bin_counts[edge_start + i] = 0

        for i in range(interval_count):
            start_bins[interval_start + i] = _lower_bound_sorted(
                all_edges,
                edge_start,
                atomic_count,
                inv_smin[interval_start + i],
            )
            end_bins[interval_start + i] = _lower_bound_sorted(
                all_edges,
                edge_start,
                atomic_count,
                inv_smax[interval_start + i],
            )

        # ------------------------------------------------------------
        # Sweep angular events.
        # ------------------------------------------------------------
        current_score = 0.0
        phi_start = -np.pi
        num_plats = 0

        i = 0
        while i < event_count:
            curr_phi = event_phi[event_start + i]

            if curr_phi > phi_start + 1e-9:
                num_plats = _record_plateau(
                    phi_start,
                    curr_phi,
                    current_score,
                    plat_starts,
                    plat_ends,
                    plat_scores,
                    plateau_start,
                    num_plats,
                )

            changed = False

            while i < event_count and abs(event_phi[event_start + i] - curr_phi) <= 1e-12:
                idx = event_inv_idx[event_start + i]
                kind = event_kind[event_start + i]

                c = apply_event_to_bins_offset(
                    idx,
                    kind,
                    bin_counts,
                    edge_start,
                    start_bins,
                    interval_start,
                    end_bins,
                )

                if c:
                    changed = True

                i += 1

            if changed:
                uv_count = extract_uv_coverage_offset(
                    bin_counts,
                    edge_start,
                    all_edges,
                    edge_start,
                    U_buf,
                    V_buf,
                    uv_start,
                    M,
                )

                new_score = 0.0

                if uv_count > 0:
                    lr_count, area = extract_intervals_and_area(
                        U_buf[uv_start:uv_start + uv_count],
                        V_buf[uv_start:uv_start + uv_count],
                        alpha,
                        min_distance,
                        max_distance,
                        L_buf[uv_start:],
                        R_buf[uv_start:],
                        0,
                    )

                    if lr_count > 0 and area > 0.1:
                        new_score = area
                    else:
                        new_score = 0.0

                current_score = new_score

            phi_start = curr_phi

        if phi_start < np.pi - 1e-9:
            num_plats = _record_plateau(
                phi_start,
                np.pi,
                current_score,
                plat_starts,
                plat_ends,
                plat_scores,
                plateau_start,
                num_plats,
            )

        if num_plats == 0:
            # if debug_this_cell:
            #     logger.debug(
            #         "DEBUG_CELL ({}, {}) produced no plateaus",
            #         xi,
            #         yi,
            #     )
            continue

        num_plats = merge_same_score_plateaus_circular(
            plat_starts,
            plat_ends,
            plat_scores,
            plateau_start,
            num_plats,
        )

        extract_top_k_peaks_from_plateaus(
            plat_starts,
            plat_ends,
            plat_scores,
            plateau_start,
            num_plats,
            top_k,
            min_angular_dist,
            out_phis,
            out_scores,
            out_counts,
            cell_idx,
        )

        # if debug_this_cell:
        #     logger.debug(
        #         "DEBUG_CELL ({}, {}) result: interval_count={} event_count={} "
        #         "atomic_count={} plateau_count={} output_count={}",
        #         xi,
        #         yi,
        #         interval_count,
        #         event_count,
        #         atomic_count,
        #         num_plats,
        #         int(out_counts[cell_idx]),
        #     )
        #     for k in range(out_counts[cell_idx]):
        #         logger.debug(
        #             "DEBUG_CELL ({}, {}) output {}: phi={:.2f}deg score={:.6f}",
        #             xi,
        #             yi,
        #             k,
        #             float(np.rad2deg(out_phis[cell_idx, k])),
        #             float(out_scores[cell_idx, k]),
        #         )

    return out_phis, out_scores, out_counts
