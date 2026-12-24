import time

import numpy as np
from numba import get_num_threads, get_thread_id, njit, prange


from .region_generation import fill_all_butterfly_quads
from .region_rasterization import build_cell_hit_csr_from_butterfly_quads

REGION_CENTER = 0
REGION_RIGHT_WING = 1
REGION_LEFT_WING = 2

MAX_INTERVAL_PIECES_PER_HIT = 2
EVENT_START = 1
EVENT_END = -1


@njit(cache=True, inline="always")
def _endpoint_interval(
    vx,
    vy,
    dist,
    band_half_width,
):
    if dist <= band_half_width:
        half_angle = 0.5 * np.pi
    else:
        half_angle = np.arcsin(band_half_width / dist)
    angle = np.arctan2(vy, vx)
    return angle - half_angle, angle + half_angle


@njit(cache=True, inline="always")
def intersect_signless(s, e, seg_angle_start, seg_angle_end, seg_angle):
    cone_mid = 0.5 * (s + e)

    half_pi = 0.5 * np.pi

    while seg_angle - cone_mid > half_pi:
        seg_angle -= np.pi
        seg_angle_start -= np.pi
        seg_angle_end -= np.pi

    while seg_angle - cone_mid < -half_pi:
        seg_angle += np.pi
        seg_angle_start += np.pi
        seg_angle_end += np.pi

    s = max(s, seg_angle_start)
    e = min(e, seg_angle_end)
    return s, e


@njit(cache=True, inline="always")
def intersect_directed_intervals(s1, e1,
                                 s2, e2):
    two_pi = 2.0 * np.pi
    mid1 = 0.5 * (s1 + e1)
    mid2 = 0.5 * (s2 + e2)

    # Shift directed interval by 2*pi until its center is near [s,e].
    while mid2 - mid1 > np.pi:
        mid2 -= two_pi
        s2 -= two_pi
        e2 -= two_pi

    while mid2 - mid1 < -np.pi:
        mid2 += two_pi
        s2 += two_pi
        e2 += two_pi

    s = max(s1, s2)
    e = min(e1, e2)
    return s, e


@njit(cache=True, inline="always")
def emit_piece_pi(s, e,
                  r0, r1,
                  piece_s, piece_e,
                  piece_r0, piece_r1,
                  base, count):
    pi = np.pi
    two_pi = 2.0 * np.pi
    eps = 1e-12

    if e - s <= eps:
        return count

    while s < -pi:
        s += two_pi
        e += two_pi

    while s >= pi:
        s -= two_pi
        e -= two_pi

    if e <= pi:
        idx = base + count
        piece_s[idx] = s
        piece_e[idx] = e
        piece_r0[idx] = r0
        piece_r1[idx] = r1
        return count + 1

    # [s, pi)
    if pi - s > eps:
        idx = base + count
        piece_s[idx] = s
        piece_e[idx] = pi
        piece_r0[idx] = r0
        piece_r1[idx] = r1
        count += 1

    # [-pi, e - 2pi)
    e2 = e - two_pi
    if e2 > -pi + eps:
        idx = base + count
        piece_s[idx] = -pi
        piece_e[idx] = e2
        piece_r0[idx] = r0
        piece_r1[idx] = r1
        count += 1

    return count


@njit(cache=True, inline="always")
def emit_interval_events_pi(s, e,
                            r0, r1,
                            event_angle,
                            event_type,
                            event_radial_start,
                            event_radial_end,
                            base,
                            event_count):
    pi = np.pi
    two_pi = 2.0 * np.pi
    eps = 1e-12

    if e - s <= eps:
        return event_count

    # Shift s into [-pi, pi), shifting e consistently.
    while s < -pi:
        s += two_pi
        e += two_pi

    while s >= pi:
        s -= two_pi
        e -= two_pi

    # Non-wrapping interval [s,e]
    if e <= pi:
        idx = base + event_count
        event_angle[idx] = s
        event_type[idx] = 1
        event_radial_start[idx] = r0
        event_radial_end[idx] = r1
        event_count += 1

        idx = base + event_count
        event_angle[idx] = e
        event_type[idx] = -1
        event_radial_start[idx] = r0
        event_radial_end[idx] = r1
        event_count += 1

        return event_count

    # Wrapping interval:
    # [s, e] -> [s, pi) U [-pi, e - 2*pi)

    # Piece 1: [s, pi)
    if pi - s > eps:
        idx = base + event_count
        event_angle[idx] = s
        event_type[idx] = 1
        event_radial_start[idx] = r0
        event_radial_end[idx] = r1
        event_count += 1

        idx = base + event_count
        event_angle[idx] = pi
        event_type[idx] = -1
        event_radial_start[idx] = r0
        event_radial_end[idx] = r1
        event_count += 1

    # Piece 2: [-pi, e - 2*pi)
    e2 = e - two_pi
    if e2 > -pi + eps:
        idx = base + event_count
        event_angle[idx] = -pi
        event_type[idx] = 1
        event_radial_start[idx] = r0
        event_radial_end[idx] = r1
        event_count += 1

        idx = base + event_count
        event_angle[idx] = e2
        event_type[idx] = -1
        event_radial_start[idx] = r0
        event_radial_end[idx] = r1
        event_count += 1

    return event_count


@njit(cache=True, inline="always")
def sort_events_by_angle(event_angle, event_type, base, count):
    for i in range(1, count):
        a = event_angle[base + i]
        t = event_type[base + i]

        j = i - 1
        while j >= 0 and event_angle[base + j] > a:
            event_angle[base + j + 1] = event_angle[base + j]
            event_type[base + j + 1] = event_type[base + j]
            j -= 1

        event_angle[base + j + 1] = a
        event_type[base + j + 1] = t


@njit(cache=True, inline="always")
def pieces_to_union_components(piece_s, piece_e, piece_base, piece_count,
                               event_angle, event_type, event_base,
                               comp_s, comp_e, comp_base):
    """
    Builds union components in [-pi, pi) from interval pieces.
    Uses active-count sweep. No separate merge routine.
    """
    eps = 1e-12

    ev_count = 0

    for i in range(piece_count):
        s = piece_s[piece_base + i]
        e = piece_e[piece_base + i]

        idx = event_base + ev_count
        event_angle[idx] = s
        event_type[idx] = 1
        ev_count += 1

        idx = event_base + ev_count
        event_angle[idx] = e
        event_type[idx] = -1
        ev_count += 1

    if ev_count == 0:
        return 0

    sort_events_by_angle(event_angle, event_type, event_base, ev_count)

    active = 0
    comp_count = 0
    cur_start = 0.0

    i = 0
    while i < ev_count:
        theta = event_angle[event_base + i]
        old_active = active

        while i < ev_count and abs(event_angle[event_base + i] - theta) <= eps:
            active += event_type[event_base + i]
            i += 1

        if old_active == 0 and active > 0:
            cur_start = theta
        elif old_active > 0 and active == 0:
            idx = comp_base + comp_count
            comp_s[idx] = cur_start
            comp_e[idx] = theta
            comp_count += 1

    return comp_count


@njit(cache=True, inline="always")
def emit_angle_piece_pi(s, e,
                        piece_s, piece_e,
                        base, count):
    pi = np.pi
    two_pi = 2.0 * np.pi
    eps = 1e-12

    if e - s <= eps:
        return count

    if e - s >= two_pi - eps:
        idx = base + count
        piece_s[idx] = -pi
        piece_e[idx] = pi
        return count + 1

    while s < -pi:
        s += two_pi
        e += two_pi

    while s >= pi:
        s -= two_pi
        e -= two_pi

    if e <= pi:
        idx = base + count
        piece_s[idx] = s
        piece_e[idx] = e
        return count + 1

    if pi - s > eps:
        idx = base + count
        piece_s[idx] = s
        piece_e[idx] = pi
        count += 1

    e2 = e - two_pi
    if e2 > -pi + eps:
        idx = base + count
        piece_s[idx] = -pi
        piece_e[idx] = e2
        count += 1

    return count


@njit(cache=True, inline="always")
def build_shifted_u_pieces_from_components(u_s, u_e, u_base, u_count,
                                           low, high,
                                           shifted_s, shifted_e, shifted_base):
    """
    For each U component [a,b], emits:
        [a - high, b - low]
        [a + low,  b + high]

    Handles circular component crossing -pi/pi by merging first+last
    only for shifted-U construction.
    """
    pi = np.pi
    two_pi = 2.0 * np.pi
    eps = 1e-12

    out_count = 0

    if u_count == 0:
        return 0

    boundary_merge = (
        u_count >= 2 and
        u_s[u_base] <= -pi + eps and
        u_e[u_base + u_count - 1] >= pi - eps
    )

    if boundary_merge:
        # last [a, pi) + first [-pi, b) -> [a, b + 2pi)
        a = u_s[u_base + u_count - 1]
        b = u_e[u_base] + two_pi

        out_count = emit_angle_piece_pi(
            a - high, b - low,
            shifted_s, shifted_e,
            shifted_base, out_count
        )
        out_count = emit_angle_piece_pi(
            a + low, b + high,
            shifted_s, shifted_e,
            shifted_base, out_count
        )

        # middle components
        for k in range(1, u_count - 1):
            a = u_s[u_base + k]
            b = u_e[u_base + k]

            out_count = emit_angle_piece_pi(
                a - high, b - low,
                shifted_s, shifted_e,
                shifted_base, out_count
            )
            out_count = emit_angle_piece_pi(
                a + low, b + high,
                shifted_s, shifted_e,
                shifted_base, out_count
            )
    else:
        for k in range(u_count):
            a = u_s[u_base + k]
            b = u_e[u_base + k]

            out_count = emit_angle_piece_pi(
                a - high, b - low,
                shifted_s, shifted_e,
                shifted_base, out_count
            )
            out_count = emit_angle_piece_pi(
                a + low, b + high,
                shifted_s, shifted_e,
                shifted_base, out_count
            )

    return out_count


@njit(cache=True, inline="always")
def intersect_component_lists(a_s, a_e, a_base, a_count,
                              b_s, b_e, b_base, b_count,
                              out_s, out_e, out_base):
    eps = 1e-12

    i = 0
    j = 0
    out_count = 0

    while i < a_count and j < b_count:
        as_ = a_s[a_base + i]
        ae = a_e[a_base + i]
        bs = b_s[b_base + j]
        be = b_e[b_base + j]

        s = as_
        if bs > s:
            s = bs

        e = ae
        if be < e:
            e = be

        if e - s > eps:
            idx = out_base + out_count
            out_s[idx] = s
            out_e[idx] = e
            out_count += 1

        if ae < be:
            i += 1
        else:
            j += 1

    return out_count


@njit(cache=True, inline="always")
def emit_event_pair(s, e,
                    r0, r1,
                    event_angle,
                    event_type,
                    event_radial_start,
                    event_radial_end,
                    base,
                    count):
    idx = base + count
    event_angle[idx] = s
    event_type[idx] = 1
    event_radial_start[idx] = r0
    event_radial_end[idx] = r1
    count += 1

    idx = base + count
    event_angle[idx] = e
    event_type[idx] = -1
    event_radial_start[idx] = r0
    event_radial_end[idx] = r1
    count += 1

    return count


@njit(cache=True, inline="always")
def clip_raw_pieces_to_candidates_and_emit(raw_s, raw_e,
                                           raw_r0, raw_r1,
                                           raw_base, raw_count,
                                           cand_s, cand_e,
                                           cand_base, cand_count,
                                           event_angle,
                                           event_type,
                                           event_radial_start,
                                           event_radial_end,
                                           event_base,
                                           event_count):
    eps = 1e-12

    for i in range(raw_count):
        rs = raw_s[raw_base + i]
        re = raw_e[raw_base + i]
        r0 = raw_r0[raw_base + i]
        r1 = raw_r1[raw_base + i]

        for j in range(cand_count):
            cs = cand_s[cand_base + j]
            ce = cand_e[cand_base + j]

            s = rs
            if cs > s:
                s = cs

            e = re
            if ce < e:
                e = ce

            if e - s > eps:
                event_count = emit_event_pair(
                    s, e,
                    r0, r1,
                    event_angle,
                    event_type,
                    event_radial_start,
                    event_radial_end,
                    event_base,
                    event_count
                )

    return event_count


@njit(parallel=True)
def corner_response(w, h, qs,
                    N, p1s, p2s,
                    v, n, c, l, l_h, bw_h, beta, max_side_len, min_side_len, low_angle, high_angle,
                    min_angular_span):
    """    Compute corner response for all pairs of segments.
    Args:
    N: int, number of segments
    p1s, p2s: (N, 2) arrays of segment endpoints
    v: (N, 2) array of segment directions
    n: (N, 2) array of segment normals
    c: (N, 2) array of segment centers
    l: (N,) array of segment lengths
    l_h: (N,) array of half segment lengths
    bw_h: float, half-width of the band
    beta: float, angle tolerance in radians
    max_side_len: float, maximum side length
    min_side_len: float, minimum side length
    """

    beta_tan = np.tan(beta)
    bw = 2.0 * bw_h
    bw_h_sq = bw_h * bw_h
    len_switch = bw / beta_tan
    max_dist_sq = max_side_len * max_side_len

    sin_half_span = np.sin(0.5 * min_angular_span)
    span_limit = bw_h / sin_half_span
    # Can't be too far away to contribute at least min_angular_span
    span_limit_sq = span_limit * span_limit

    endpoint_limit_sq = min(max_dist_sq, span_limit_sq)

    tan_betas = np.empty(N, dtype=np.float64)
    l_h = np.empty(N, dtype=np.float64)

    angle_intervals_needed = np.empty(N, dtype=np.bool_)
    segment_angles = np.empty(N, dtype=np.float64)
    segment_angle_intervals = np.empty((N, 2), dtype=np.float64)
    for i in prange(N):
        if l[i] <= len_switch:
            tol = beta
            tan_tol = beta_tan
            angle_intervals_needed[i] = True
        else:
            tan_tol = bw / l[i]
            tol = np.arctan(tan_tol)
            angle_intervals_needed[i] = False

        angle = np.arctan2(v[i, 1], v[i, 0])
        segment_angles[i] = angle
        segment_angle_intervals[i, 0] = angle - tol
        segment_angle_intervals[i, 1] = angle + tol

        tan_betas[i] = tan_tol
        l_h[i] = 0.5 * l[i]

    polys = np.empty((N, 3, 4, 2), dtype=np.float64)

    fill_all_butterfly_quads(
        c, v, n, l,
        bw_h,
        max_side_len,
        tan_betas,
        polys
    )

    offsets, hit_segment_ids, hit_region_ids, counts, max_hits = build_cell_hit_csr_from_butterfly_quads(
        w, h, qs, polys)

    grid_w = int(round(w / qs))
    grid_h = int(round(h / qs))
    num_cells = grid_w * grid_h
    # capacities

    max_raw_pieces = max(1, max_hits * 4)
    max_union_events = max_raw_pieces * 2
    max_u_components = max_raw_pieces

    max_shift_pieces = max_u_components * 4
    max_shift_events = max_shift_pieces * 2
    max_shift_components = max_shift_pieces

    max_candidates = max_u_components + max_shift_components

    # final clipped events may be larger than raw events in rare cases
    max_final_events = max(1, max_hits * 16)

    n_threads = get_num_threads()

    scratch_raw_s = np.empty(n_threads * max_raw_pieces, dtype=np.float64)
    scratch_raw_e = np.empty(n_threads * max_raw_pieces, dtype=np.float64)
    scratch_raw_r0 = np.empty(n_threads * max_raw_pieces, dtype=np.float64)
    scratch_raw_r1 = np.empty(n_threads * max_raw_pieces, dtype=np.float64)

    scratch_union_event_angle = np.empty(
        n_threads * max_union_events, dtype=np.float64)
    scratch_union_event_type = np.empty(
        n_threads * max_union_events, dtype=np.int8)

    scratch_u_s = np.empty(n_threads * max_u_components, dtype=np.float64)
    scratch_u_e = np.empty(n_threads * max_u_components, dtype=np.float64)

    scratch_shift_s = np.empty(n_threads * max_shift_pieces, dtype=np.float64)
    scratch_shift_e = np.empty(n_threads * max_shift_pieces, dtype=np.float64)

    scratch_shift_event_angle = np.empty(
        n_threads * max_shift_events, dtype=np.float64)
    scratch_shift_event_type = np.empty(
        n_threads * max_shift_events, dtype=np.int8)

    scratch_shift_u_s = np.empty(
        n_threads * max_shift_components, dtype=np.float64)
    scratch_shift_u_e = np.empty(
        n_threads * max_shift_components, dtype=np.float64)

    scratch_cand_s = np.empty(n_threads * max_candidates, dtype=np.float64)
    scratch_cand_e = np.empty(n_threads * max_candidates, dtype=np.float64)

    scratch_event_angle = np.empty(
        num_cells * max_final_events, dtype=np.float64)
    scratch_event_type = np.empty(num_cells * max_final_events, dtype=np.int8)
    scratch_radial_start = np.empty(
        num_cells * max_final_events, dtype=np.float64)
    scratch_radial_end = np.empty(
        num_cells * max_final_events, dtype=np.float64)
    event_counts = np.zeros(num_cells, dtype=np.int32)

    for cell_id in prange(num_cells):
        thread_id = get_thread_id()
        cy = cell_id // grid_w
        cx = cell_id - cy * grid_w
        px = (cx + 0.5) * qs
        py = (cy + 0.5) * qs

        start = offsets[cell_id]
        end = offsets[cell_id + 1]

        raw_base = thread_id * max_raw_pieces
        union_event_base = thread_id * max_union_events
        u_base = thread_id * max_u_components

        shift_base = thread_id * max_shift_pieces
        shift_event_base = thread_id * max_shift_events
        shift_u_base = thread_id * max_shift_components

        cand_base = thread_id * max_candidates

        event_base = cell_id * max_final_events

        raw_count = 0

        for hit_idx in range(start, end):
            sid = hit_segment_ids[hit_idx]
            # depending on region id split the segment or not.
            region_id = hit_region_ids[hit_idx]
            # Local coordinates of the segment endpoints in cell reference frame.
            p1x = p1s[sid, 0] - px
            p1y = p1s[sid, 1] - py
            p2x = p2s[sid, 0] - px
            p2y = p2s[sid, 1] - py

            dist1_sq = p1x * p1x + p1y * p1y
            dist2_sq = p2x * p2x + p2y * p2y
            if region_id == REGION_CENTER:
                dist1 = np.sqrt(dist1_sq)
                dist2 = np.sqrt(dist2_sq)

                p1_s, p1_e = _endpoint_interval(p1x, p1y, dist1, bw_h)
                p2_s, p2_e = _endpoint_interval(p2x, p2y, dist2, bw_h)

                # Intersect both intervals with segment angle interval separately.
                s1, e1 = intersect_signless(
                    p1_s, p1_e,
                    segment_angle_intervals[sid, 0],
                    segment_angle_intervals[sid, 1],
                    segment_angles[sid],
                )
                if e1 - s1 >= min_angular_span:
                    raw_count = emit_piece_pi(
                        s1, e1,
                        0.0, dist1,
                        scratch_raw_s,
                        scratch_raw_e,
                        scratch_raw_r0,
                        scratch_raw_r1,
                        raw_base,
                        raw_count
                    )

                s2, e2 = intersect_signless(
                    p2_s, p2_e,
                    segment_angle_intervals[sid, 0],
                    segment_angle_intervals[sid, 1],
                    segment_angles[sid],
                )
                if e2 - s2 >= min_angular_span:
                    raw_count = emit_piece_pi(
                        s2, e2,
                        0.0, dist2,
                        scratch_raw_s,
                        scratch_raw_e,
                        scratch_raw_r0,
                        scratch_raw_r1,
                        raw_base,
                        raw_count
                    )

            else:
                # Both endpoints should be inside the radius,
                # or be close enough to contribute with the required angular span.
                # TODO: Not needed in the center region, because segments are always shorter than max_side_len
                if max(dist1_sq, dist2_sq) > endpoint_limit_sq:
                    continue

                # Check that cones for endpoints have overlap. Probably not needed given butterfly region construction, but just in case.
                dot = p1x * p2x + p1y * p2y
                if dist1_sq > bw_h_sq and dist2_sq > bw_h_sq:
                    rhs = np.sqrt(dist1_sq - bw_h_sq) * \
                        np.sqrt(dist2_sq - bw_h_sq) - bw_h_sq

                    if dot < rhs - 1e-9:
                        continue

                dist1 = np.sqrt(dist1_sq)
                dist2 = np.sqrt(dist2_sq)

                p1_s, p1_e = _endpoint_interval(p1x, p1y, dist1, bw_h)
                p2_s, p2_e = _endpoint_interval(p2x, p2y, dist2, bw_h)
                s, e = intersect_directed_intervals(p1_s, p1_e,
                                                    p2_s, p2_e)
                if e - s < min_angular_span:
                    continue

                if angle_intervals_needed[sid]:
                    s, e = intersect_signless(
                        s, e,
                        segment_angle_intervals[sid, 0],
                        segment_angle_intervals[sid, 1],
                        segment_angles[sid],
                    )

                    if e - s < min_angular_span:
                        continue

                r0 = dist1
                r1 = dist2
                if r1 < r0:
                    tmp = r0
                    r0 = r1
                    r1 = tmp

                raw_count = emit_piece_pi(
                    s, e,
                    r0, r1,
                    scratch_raw_s,
                    scratch_raw_e,
                    scratch_raw_r0,
                    scratch_raw_r1,
                    raw_base,
                    raw_count
                )

        if raw_count == 0:
            event_counts[cell_id] = 0
            continue

        # 1. U = union(raw pieces)
        u_count = pieces_to_union_components(
            scratch_raw_s, scratch_raw_e,
            raw_base, raw_count,
            scratch_union_event_angle,
            scratch_union_event_type,
            union_event_base,
            scratch_u_s,
            scratch_u_e,
            u_base
        )

        if u_count == 0:
            event_counts[cell_id] = 0
            continue

        # 2. shifted-U pieces
        shift_piece_count = build_shifted_u_pieces_from_components(
            scratch_u_s,
            scratch_u_e,
            u_base,
            u_count,
            low_angle,
            high_angle,
            scratch_shift_s,
            scratch_shift_e,
            shift_base
        )

        if shift_piece_count == 0:
            event_counts[cell_id] = 0
            continue

        # 3. shifted-U = union(shifted-U pieces)
        shift_u_count = pieces_to_union_components(
            scratch_shift_s,
            scratch_shift_e,
            shift_base,
            shift_piece_count,
            scratch_shift_event_angle,
            scratch_shift_event_type,
            shift_event_base,
            scratch_shift_u_s,
            scratch_shift_u_e,
            shift_u_base
        )

        if shift_u_count == 0:
            event_counts[cell_id] = 0
            continue

        # 4. candidate = U ∩ shifted-U
        cand_count = intersect_component_lists(
            scratch_u_s,
            scratch_u_e,
            u_base,
            u_count,
            scratch_shift_u_s,
            scratch_shift_u_e,
            shift_u_base,
            shift_u_count,
            scratch_cand_s,
            scratch_cand_e,
            cand_base
        )

        if cand_count == 0:
            event_counts[cell_id] = 0
            continue

        # 5. clip raw pieces to candidate components and emit final sweep events
        final_event_count = 0
        final_event_count = clip_raw_pieces_to_candidates_and_emit(
            scratch_raw_s,
            scratch_raw_e,
            scratch_raw_r0,
            scratch_raw_r1,
            raw_base,
            raw_count,
            scratch_cand_s,
            scratch_cand_e,
            cand_base,
            cand_count,
            scratch_event_angle,
            scratch_event_type,
            scratch_radial_start,
            scratch_radial_end,
            event_base,
            final_event_count
        )

        event_counts[cell_id] = final_event_count

    return (
        offsets,
        hit_segment_ids,
        hit_region_ids,
        counts,
        scratch_event_angle,
        scratch_event_type,
        scratch_radial_start,
        scratch_radial_end,
        event_counts,
        max_final_events,
    )
