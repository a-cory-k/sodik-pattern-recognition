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
def emit_raw_piece_pi(s, e,
                      r0, r1,
                      radial_key,
                      segment_id,
                      piece_s, piece_e,
                      piece_r0, piece_r1,
                      piece_radial_keys,
                      piece_segment_ids,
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
        piece_radial_keys[idx] = radial_key
        piece_segment_ids[idx] = segment_id
        return count + 1

    if pi - s > eps:
        idx = base + count
        piece_s[idx] = s
        piece_e[idx] = pi
        piece_r0[idx] = r0
        piece_r1[idx] = r1
        piece_radial_keys[idx] = radial_key
        piece_segment_ids[idx] = segment_id
        count += 1

    e2 = e - two_pi
    if e2 > -pi + eps:
        idx = base + count
        piece_s[idx] = -pi
        piece_e[idx] = e2
        piece_r0[idx] = r0
        piece_r1[idx] = r1
        piece_radial_keys[idx] = radial_key
        piece_segment_ids[idx] = segment_id
        count += 1

    return count


@njit(cache=True, inline="always")
def emit_interval_events_pi(s, e,
                            r0, r1,
                            radial_rank,
                            event_angle,
                            event_type,
                            event_rank,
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
        event_rank[idx] = radial_rank
        event_count += 1

        idx = base + event_count
        event_angle[idx] = e
        event_type[idx] = -1
        event_rank[idx] = radial_rank
        event_count += 1

        return event_count

    # Wrapping interval:
    # [s, e] -> [s, pi) U [-pi, e - 2*pi)

    # Piece 1: [s, pi)
    if pi - s > eps:
        idx = base + event_count
        event_angle[idx] = s
        event_type[idx] = 1
        event_rank[idx] = radial_rank
        event_count += 1

        idx = base + event_count
        event_angle[idx] = pi
        event_type[idx] = -1
        event_rank[idx] = radial_rank
        event_count += 1

    # Piece 2: [-pi, e - 2*pi)
    e2 = e - two_pi
    if e2 > -pi + eps:
        idx = base + event_count
        event_angle[idx] = -pi
        event_type[idx] = 1
        event_rank[idx] = radial_rank
        event_count += 1

        idx = base + event_count
        event_angle[idx] = e2
        event_type[idx] = -1
        event_rank[idx] = radial_rank
        event_count += 1

    return event_count


@njit(cache=True, inline="always")
def upsert_radial_interval(radial_key,
                           segment_id,
                           r0,
                           r1,
                           radial_key_ids,
                           radial_segment_ids,
                           radial_start,
                           radial_end,
                           base,
                           count):
    for i in range(count):
        idx = base + i
        if radial_key_ids[idx] == radial_key:
            if r0 < radial_start[idx]:
                radial_start[idx] = r0
            if r1 > radial_end[idx]:
                radial_end[idx] = r1
            return count

    idx = base + count
    radial_key_ids[idx] = radial_key
    radial_segment_ids[idx] = segment_id
    radial_start[idx] = r0
    radial_end[idx] = r1
    return count + 1


@njit(cache=True, inline="always")
def sort_radial_intervals_by_start(radial_key_ids,
                                   radial_segment_ids,
                                   radial_start,
                                   radial_end,
                                   base,
                                   count):
    for i in range(1, count):
        key = radial_key_ids[base + i]
        sid = radial_segment_ids[base + i]
        r0 = radial_start[base + i]
        r1 = radial_end[base + i]

        j = i - 1
        while j >= 0 and radial_start[base + j] > r0:
            radial_key_ids[base + j + 1] = radial_key_ids[base + j]
            radial_segment_ids[base + j + 1] = radial_segment_ids[base + j]
            radial_start[base + j + 1] = radial_start[base + j]
            radial_end[base + j + 1] = radial_end[base + j]
            j -= 1

        radial_key_ids[base + j + 1] = key
        radial_segment_ids[base + j + 1] = sid
        radial_start[base + j + 1] = r0
        radial_end[base + j + 1] = r1


@njit(cache=True, inline="always")
def remap_event_keys_to_radial_ranks(event_rank,
                                     event_base,
                                     event_count,
                                     radial_key_ids,
                                     radial_base,
                                     radial_count):
    for i in range(event_count):
        radial_key = event_rank[event_base + i]
        rank = -1
        for j in range(radial_count):
            if radial_key_ids[radial_base + j] == radial_key:
                rank = j
                break
        event_rank[event_base + i] = rank


@njit(cache=True, inline="always")
def sort_angle_events_by_angle(event_angle, event_type, event_rank, base, count):
    for i in range(1, count):
        a = event_angle[base + i]
        t = event_type[base + i]
        r = event_rank[base + i]

        j = i - 1
        while j >= 0 and event_angle[base + j] > a:
            event_angle[base + j + 1] = event_angle[base + j]
            event_type[base + j + 1] = event_type[base + j]
            event_rank[base + j + 1] = event_rank[base + j]
            j -= 1

        event_angle[base + j + 1] = a
        event_type[base + j + 1] = t
        event_rank[base + j + 1] = r


@njit(cache=True, inline="always")
def coverage_upper_bound_passes(u_min, mass_sum,
                                min_side_len,
                                max_side_len,
                                side_fill):
    """
    Optimistic saturated upper bound.

    Assumes best possible coverage arrangement:
        coverage density <= 1
        total available mass <= mass_sum
        no coverage before u_min

    Checks whether H(x) = F(x) - side_fill*x can become > 0
    for some x in [min_side_len, max_side_len].
    """
    if u_min >= max_side_len:
        return False

    if mass_sum <= 0.0:
        return False

    max_mass = max_side_len - u_min
    if mass_sum > max_mass:
        mass_sum = max_mass

    if mass_sum <= 0.0:
        return False

    x_best = u_min + mass_sum

    if x_best < min_side_len:
        x_best = min_side_len
    elif x_best > max_side_len:
        x_best = max_side_len

    covered = x_best - u_min
    if covered < 0.0:
        covered = 0.0
    if covered > mass_sum:
        covered = mass_sum

    h_bound = covered - side_fill * x_best
    return h_bound > 0.0


@njit(cache=True, inline="always")
def side_fill_mask_passes(active_mask,
                          radial_segment_ids,
                          radial_start,
                          radial_end,
                          radial_base,
                          radial_count,
                          segment_weights,
                          min_side_len,
                          max_side_len,
                          side_fill):
    if active_mask == np.uint64(0):
        return False

    min_u1 = np.inf
    mass_sum = 0.0

    for rank in range(radial_count):
        bit = np.uint64(1) << np.uint64(rank)
        if active_mask & bit:
            idx = radial_base + rank
            r0 = radial_start[idx]
            r1 = radial_end[idx]

            if r0 < min_u1:
                min_u1 = r0

            length = r1 - r0
            if length > 0.0:
                sid = radial_segment_ids[idx]
                mass_sum += segment_weights[sid] * length

    return coverage_upper_bound_passes(
        min_u1,
        mass_sum,
        min_side_len,
        max_side_len,
        side_fill
    )


@njit(cache=True, inline="always")
def emit_mask_transition(theta,
                         previous_mask,
                         next_mask,
                         tmp_event_angle,
                         tmp_event_type,
                         tmp_event_rank,
                         tmp_base,
                         tmp_count,
                         max_events):
    closed_mask = previous_mask & ~next_mask
    opened_mask = next_mask & ~previous_mask

    for rank in range(64):
        bit = np.uint64(1) << np.uint64(rank)
        if closed_mask & bit:
            if tmp_count >= max_events:
                return tmp_count
            idx = tmp_base + tmp_count
            tmp_event_angle[idx] = theta
            tmp_event_type[idx] = EVENT_END
            tmp_event_rank[idx] = rank
            tmp_count += 1

    for rank in range(64):
        bit = np.uint64(1) << np.uint64(rank)
        if opened_mask & bit:
            if tmp_count >= max_events:
                return tmp_count
            idx = tmp_base + tmp_count
            tmp_event_angle[idx] = theta
            tmp_event_type[idx] = EVENT_START
            tmp_event_rank[idx] = rank
            tmp_count += 1

    return tmp_count


@njit(cache=True, inline="always")
def filter_angle_events_by_side_fill(event_angle,
                                     event_type,
                                     event_rank,
                                     event_base,
                                     event_count,
                                     radial_segment_ids,
                                     radial_start,
                                     radial_end,
                                     radial_base,
                                     radial_count,
                                     segment_weights,
                                     min_side_len,
                                     max_side_len,
                                     side_fill,
                                     tmp_event_angle,
                                     tmp_event_type,
                                     tmp_event_rank,
                                     tmp_base,
                                     max_events):
    eps = 1e-12
    active_mask = np.uint64(0)
    previous_kept_mask = np.uint64(0)
    tmp_count = 0

    i = 0
    while i < event_count:
        theta = event_angle[event_base + i]

        while i < event_count and abs(event_angle[event_base + i] - theta) <= eps:
            rank = event_rank[event_base + i]
            if 0 <= rank < 64:
                bit = np.uint64(1) << np.uint64(rank)
                if event_type[event_base + i] == EVENT_START:
                    active_mask |= bit
                else:
                    active_mask &= ~bit
            i += 1

        next_theta = theta
        if i < event_count:
            next_theta = event_angle[event_base + i]

        kept_mask = np.uint64(0)
        if i < event_count and next_theta - theta > eps:
            if side_fill_mask_passes(
                active_mask,
                radial_segment_ids,
                radial_start,
                radial_end,
                radial_base,
                radial_count,
                segment_weights,
                min_side_len,
                max_side_len,
                side_fill
            ):
                kept_mask = active_mask

        if kept_mask != previous_kept_mask:
            tmp_count = emit_mask_transition(
                theta,
                previous_kept_mask,
                kept_mask,
                tmp_event_angle,
                tmp_event_type,
                tmp_event_rank,
                tmp_base,
                tmp_count,
                max_events
            )
            previous_kept_mask = kept_mask

    return tmp_count


@njit(cache=True, inline="always")
def ranked_events_to_raw_pieces(event_angle,
                                event_type,
                                event_rank,
                                event_base,
                                event_count,
                                radial_key_ids,
                                radial_segment_ids,
                                radial_start,
                                radial_end,
                                radial_base,
                                radial_count,
                                raw_s,
                                raw_e,
                                raw_r0,
                                raw_r1,
                                raw_radial_keys,
                                raw_segment_ids,
                                raw_base,
                                max_raw_pieces):
    raw_count = 0

    for i in range(event_count):
        if event_type[event_base + i] != EVENT_START:
            continue

        rank = event_rank[event_base + i]
        if rank < 0 or rank >= radial_count:
            continue

        s = event_angle[event_base + i]
        e = s
        found_end = False

        for j in range(i + 1, event_count):
            if event_rank[event_base + j] == rank and event_type[event_base + j] == EVENT_END:
                e = event_angle[event_base + j]
                found_end = True
                break

        if found_end and e > s and raw_count < max_raw_pieces:
            radial_idx = radial_base + rank
            idx = raw_base + raw_count
            raw_s[idx] = s
            raw_e[idx] = e
            raw_r0[idx] = radial_start[radial_idx]
            raw_r1[idx] = radial_end[radial_idx]
            raw_radial_keys[idx] = radial_key_ids[radial_idx]
            raw_segment_ids[idx] = radial_segment_ids[radial_idx]
            raw_count += 1

    return raw_count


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


@njit(cache=True, inline="always")
def clip_raw_pieces_to_candidates_and_emit_ranked(raw_s, raw_e,
                                                  raw_r0, raw_r1,
                                                  raw_radial_keys,
                                                  raw_segment_ids,
                                                  raw_base, raw_count,
                                                  cand_s, cand_e,
                                                  cand_base, cand_count,
                                                  event_angle,
                                                  event_type,
                                                  event_rank,
                                                  event_base,
                                                  event_count,
                                                  radial_key_ids,
                                                  radial_segment_ids,
                                                  radial_start,
                                                  radial_end,
                                                  radial_base,
                                                  radial_count):
    eps = 1e-12

    for i in range(raw_count):
        rs = raw_s[raw_base + i]
        re = raw_e[raw_base + i]
        r0 = raw_r0[raw_base + i]
        r1 = raw_r1[raw_base + i]
        radial_key = raw_radial_keys[raw_base + i]
        sid = raw_segment_ids[raw_base + i]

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
                radial_count = upsert_radial_interval(
                    radial_key,
                    sid,
                    r0, r1,
                    radial_key_ids,
                    radial_segment_ids,
                    radial_start,
                    radial_end,
                    radial_base,
                    radial_count
                )
                event_count = emit_interval_events_pi(
                    s, e,
                    r0, r1,
                    radial_key,
                    event_angle,
                    event_type,
                    event_rank,
                    event_base,
                    event_count
                )

    return event_count, radial_count


@njit(parallel=True)
def corner_response(w, h, qs,
                    N, p1s, p2s, segment_weights,
                    v, n, c, l, l_h, bw_h, beta, max_side_len, min_side_len, low_angle, high_angle,
                    min_angular_span, side_fill):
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
    upper_u1_bound = (1 - side_fill) * max_side_len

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
    max_raw_pieces = max(1, max_hits * 4)
    max_union_events = max_raw_pieces * 2
    max_u_components = max_raw_pieces
    max_shift_pieces = max_u_components * 4
    max_shift_events = max_shift_pieces * 2
    max_shift_components = max_shift_pieces
    max_candidates = max_u_components + max_shift_components

    num_threads = get_num_threads()

    scratch_raw_s = np.empty(num_threads * max_raw_pieces, dtype=np.float64)
    scratch_raw_e = np.empty(num_threads * max_raw_pieces, dtype=np.float64)
    scratch_raw_r0 = np.empty(num_threads * max_raw_pieces, dtype=np.float64)
    scratch_raw_r1 = np.empty(num_threads * max_raw_pieces, dtype=np.float64)
    scratch_raw_radial_keys = np.empty(
        num_threads * max_raw_pieces, dtype=np.int32)
    scratch_raw_segment_ids = np.empty(
        num_threads * max_raw_pieces, dtype=np.int32)

    scratch_union_event_angle = np.empty(
        num_threads * max_union_events, dtype=np.float64)
    scratch_union_event_type = np.empty(
        num_threads * max_union_events, dtype=np.int8)
    scratch_u_s = np.empty(num_threads * max_u_components, dtype=np.float64)
    scratch_u_e = np.empty(num_threads * max_u_components, dtype=np.float64)

    scratch_shift_s = np.empty(num_threads * max_shift_pieces, dtype=np.float64)
    scratch_shift_e = np.empty(num_threads * max_shift_pieces, dtype=np.float64)
    scratch_shift_event_angle = np.empty(
        num_threads * max_shift_events, dtype=np.float64)
    scratch_shift_event_type = np.empty(
        num_threads * max_shift_events, dtype=np.int8)
    scratch_shift_u_s = np.empty(
        num_threads * max_shift_components, dtype=np.float64)
    scratch_shift_u_e = np.empty(
        num_threads * max_shift_components, dtype=np.float64)

    scratch_cand_s = np.empty(num_threads * max_candidates, dtype=np.float64)
    scratch_cand_e = np.empty(num_threads * max_candidates, dtype=np.float64)

    # Each hit can emit up to 4 final events after wrapping/splitting.
    max_final_events = max(1, max_hits * 16)

    scratch_event_angle = np.empty(
        num_threads * max_final_events, dtype=np.float64)
    scratch_event_type = np.empty(num_threads * max_final_events, dtype=np.int8)
    scratch_event_rank = np.empty(
        num_threads * max_final_events, dtype=np.int32)
    max_radials = max(1, max_hits * 2)
    scratch_radial_start = np.empty(
        num_threads * max_radials, dtype=np.float64)
    scratch_radial_end = np.empty(
        num_threads * max_radials, dtype=np.float64)
    scratch_radial_key_ids = np.empty(num_threads * max_radials, dtype=np.int32)
    scratch_radial_segment_ids = np.empty(
        num_threads * max_radials, dtype=np.int32)
    event_counts = np.zeros(num_cells, dtype=np.int32)
    radial_counts = np.zeros(num_cells, dtype=np.int32)
    tmp_event_angle = np.empty(
        num_threads * max_final_events, dtype=np.float64)
    tmp_event_type = np.empty(num_threads * max_final_events, dtype=np.int8)
    tmp_event_rank = np.empty(num_threads * max_final_events, dtype=np.int32)

    for cell_id in prange(num_cells):
        cy = cell_id // grid_w
        cx = cell_id - cy * grid_w
        px = (cx + 0.5) * qs
        py = (cy + 0.5) * qs

        start = offsets[cell_id]
        end = offsets[cell_id + 1]

        thread_id = get_thread_id()
        raw_base = thread_id * max_raw_pieces
        union_event_base = thread_id * max_union_events
        u_base = thread_id * max_u_components
        shift_base = thread_id * max_shift_pieces
        shift_event_base = thread_id * max_shift_events
        shift_u_base = thread_id * max_shift_components
        cand_base = thread_id * max_candidates

        event_base = thread_id * max_final_events
        radial_base = thread_id * max_radials
        tmp_base = thread_id * max_final_events

        event_count = 0
        radial_count = 0
        raw_count = 0
        min_u1 = np.inf
        mass_sum = 0.0

        for hit_idx in range(start, end):
            sid = hit_segment_ids[hit_idx]
            region_id = hit_region_ids[hit_idx]

            p1x = p1s[sid, 0] - px
            p1y = p1s[sid, 1] - py
            p2x = p2s[sid, 0] - px
            p2y = p2s[sid, 1] - py

            dist1_sq = p1x * p1x + p1y * p1y
            dist2_sq = p2x * p2x + p2y * p2y

            w_seg = segment_weights[sid]

            if region_id == REGION_CENTER:
                # Center creates two independent endpoint pieces.
                # Do NOT require both endpoints to pass.
                if dist1_sq <= endpoint_limit_sq:
                    dist1 = np.sqrt(dist1_sq)
                    min_u1 = 0.0
                    mass_sum += w_seg * dist1

                if dist2_sq <= endpoint_limit_sq:
                    dist2 = np.sqrt(dist2_sq)
                    min_u1 = 0.0
                    mass_sum += w_seg * dist2

            else:
                # Wing requires both endpoints to jointly fit.
                if dist1_sq > endpoint_limit_sq or dist2_sq > endpoint_limit_sq:
                    continue

                dist1 = np.sqrt(dist1_sq)
                dist2 = np.sqrt(dist2_sq)

                if dist1 < dist2:
                    r0 = dist1
                    r1 = dist2
                else:
                    r0 = dist2
                    r1 = dist1

                if r0 < min_u1:
                    min_u1 = r0

                length = r1 - r0
                if length > 0.0:
                    mass_sum += w_seg * length

        if not coverage_upper_bound_passes(
            min_u1,
            mass_sum,
            min_side_len,
            max_side_len,
            side_fill,
        ):
            event_counts[cell_id] = 0
            continue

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
                    raw_count = emit_raw_piece_pi(
                        s1, e1,
                        0.0, dist1,
                        sid * 3,
                        sid,
                        scratch_raw_s,
                        scratch_raw_e,
                        scratch_raw_r0,
                        scratch_raw_r1,
                        scratch_raw_radial_keys,
                        scratch_raw_segment_ids,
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
                    raw_count = emit_raw_piece_pi(
                        s2, e2,
                        0.0, dist2,
                        sid * 3 + 1,
                        sid,
                        scratch_raw_s,
                        scratch_raw_e,
                        scratch_raw_r0,
                        scratch_raw_r1,
                        scratch_raw_radial_keys,
                        scratch_raw_segment_ids,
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

                raw_count = emit_raw_piece_pi(
                    s, e,
                    r0, r1,
                    sid * 3 + 2,
                    sid,
                    scratch_raw_s,
                    scratch_raw_e,
                    scratch_raw_r0,
                    scratch_raw_r1,
                    scratch_raw_radial_keys,
                    scratch_raw_segment_ids,
                    raw_base,
                    raw_count
                )

        if raw_count == 0:
            event_counts[cell_id] = 0
            radial_counts[cell_id] = 0
            continue

        scratch_cand_s[cand_base] = -np.pi
        scratch_cand_e[cand_base] = np.pi
        event_count, radial_count = clip_raw_pieces_to_candidates_and_emit_ranked(
            scratch_raw_s,
            scratch_raw_e,
            scratch_raw_r0,
            scratch_raw_r1,
            scratch_raw_radial_keys,
            scratch_raw_segment_ids,
            raw_base,
            raw_count,
            scratch_cand_s,
            scratch_cand_e,
            cand_base,
            1,
            scratch_event_angle,
            scratch_event_type,
            scratch_event_rank,
            event_base,
            event_count,
            scratch_radial_key_ids,
            scratch_radial_segment_ids,
            scratch_radial_start,
            scratch_radial_end,
            radial_base,
            radial_count
        )
        if event_count == 0:
            event_counts[cell_id] = 0
            radial_counts[cell_id] = 0
            continue

        sort_radial_intervals_by_start(
            scratch_radial_key_ids,
            scratch_radial_segment_ids,
            scratch_radial_start,
            scratch_radial_end,
            radial_base,
            radial_count
        )
        remap_event_keys_to_radial_ranks(
            scratch_event_rank,
            event_base,
            event_count,
            scratch_radial_key_ids,
            radial_base,
            radial_count
        )
        sort_angle_events_by_angle(
            scratch_event_angle,
            scratch_event_type,
            scratch_event_rank,
            event_base,
            event_count
        )
        event_count = filter_angle_events_by_side_fill(
            scratch_event_angle,
            scratch_event_type,
            scratch_event_rank,
            event_base,
            event_count,
            scratch_radial_segment_ids,
            scratch_radial_start,
            scratch_radial_end,
            radial_base,
            radial_count,
            segment_weights,
            min_side_len,
            max_side_len,
            side_fill,
            tmp_event_angle,
            tmp_event_type,
            tmp_event_rank,
            tmp_base,
            max_final_events
        )
        for i in range(event_count):
            scratch_event_angle[event_base + i] = tmp_event_angle[tmp_base + i]
            scratch_event_type[event_base + i] = tmp_event_type[tmp_base + i]
            scratch_event_rank[event_base + i] = tmp_event_rank[tmp_base + i]

        if event_count == 0:
            event_counts[cell_id] = 0
            radial_counts[cell_id] = radial_count
            continue

        raw_count = ranked_events_to_raw_pieces(
            scratch_event_angle,
            scratch_event_type,
            scratch_event_rank,
            event_base,
            event_count,
            scratch_radial_key_ids,
            scratch_radial_segment_ids,
            scratch_radial_start,
            scratch_radial_end,
            radial_base,
            radial_count,
            scratch_raw_s,
            scratch_raw_e,
            scratch_raw_r0,
            scratch_raw_r1,
            scratch_raw_radial_keys,
            scratch_raw_segment_ids,
            raw_base,
            max_raw_pieces
        )
        if raw_count == 0:
            event_counts[cell_id] = 0
            radial_counts[cell_id] = 0
            continue

        u_count = pieces_to_union_components(
            scratch_raw_s,
            scratch_raw_e,
            raw_base,
            raw_count,
            scratch_union_event_angle,
            scratch_union_event_type,
            union_event_base,
            scratch_u_s,
            scratch_u_e,
            u_base
        )
        if u_count == 0:
            event_counts[cell_id] = 0
            radial_counts[cell_id] = 0
            continue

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
            radial_counts[cell_id] = 0
            continue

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
            radial_counts[cell_id] = 0
            continue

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
            radial_counts[cell_id] = 0
            continue

        event_count = 0
        radial_count = 0
        event_count, radial_count = clip_raw_pieces_to_candidates_and_emit_ranked(
            scratch_raw_s,
            scratch_raw_e,
            scratch_raw_r0,
            scratch_raw_r1,
            scratch_raw_radial_keys,
            scratch_raw_segment_ids,
            raw_base,
            raw_count,
            scratch_cand_s,
            scratch_cand_e,
            cand_base,
            cand_count,
            scratch_event_angle,
            scratch_event_type,
            scratch_event_rank,
            event_base,
            event_count,
            scratch_radial_key_ids,
            scratch_radial_segment_ids,
            scratch_radial_start,
            scratch_radial_end,
            radial_base,
            radial_count
        )
        if event_count == 0:
            event_counts[cell_id] = 0
            radial_counts[cell_id] = 0
            continue
        sort_radial_intervals_by_start(
            scratch_radial_key_ids,
            scratch_radial_segment_ids,
            scratch_radial_start,
            scratch_radial_end,
            radial_base,
            radial_count
        )
        remap_event_keys_to_radial_ranks(
            scratch_event_rank,
            event_base,
            event_count,
            scratch_radial_key_ids,
            radial_base,
            radial_count
        )
        sort_angle_events_by_angle(
            scratch_event_angle,
            scratch_event_type,
            scratch_event_rank,
            event_base,
            event_count
        )
        event_count = filter_angle_events_by_side_fill(
            scratch_event_angle,
            scratch_event_type,
            scratch_event_rank,
            event_base,
            event_count,
            scratch_radial_segment_ids,
            scratch_radial_start,
            scratch_radial_end,
            radial_base,
            radial_count,
            segment_weights,
            min_side_len,
            max_side_len,
            side_fill,
            tmp_event_angle,
            tmp_event_type,
            tmp_event_rank,
            tmp_base,
            max_final_events
        )
        for i in range(event_count):
            scratch_event_angle[event_base + i] = tmp_event_angle[tmp_base + i]
            scratch_event_type[event_base + i] = tmp_event_type[tmp_base + i]
            scratch_event_rank[event_base + i] = tmp_event_rank[tmp_base + i]

        event_counts[cell_id] = event_count
        radial_counts[cell_id] = radial_count

    empty_float = np.empty(0, dtype=np.float64)
    empty_i8 = np.empty(0, dtype=np.int8)
    empty_i32 = np.empty(0, dtype=np.int32)

    return (
        offsets,
        hit_segment_ids,
        hit_region_ids,
        counts,
        empty_float,
        empty_i8,
        empty_i32,
        empty_float,
        empty_float,
        empty_i32,
        event_counts,
        radial_counts,
        0,
        0,
    )
