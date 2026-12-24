
import numpy as np
# import numba as nb
from numba import njit, prange
from loguru import logger
from line_profiler import profile

from .interval_helpers import (
    clip_merge_sorted_intervals,
    merge_sorted_intervals,
    intersect_interval_sets,
)

__all__ = [
    "build_virtual_segments_and_coverage_intervals",
]


@njit(cache=True, inline="always")
def _get_normalized_angle_intervals(center, half_width):
    """Convert circular interval [center-half_width, center+half_width] to linear pieces."""
    if center > np.pi / 2:
        center -= np.pi
    elif center <= -np.pi / 2:
        center += np.pi

    if half_width >= np.pi / 2 - 1e-9:
        return 1, -np.pi / 2, np.pi / 2, 0.0, 0.0

    start = center - half_width
    end = center + half_width

    if end > np.pi / 2:
        val_wrap = end - np.pi
        return 2, -np.pi / 2, val_wrap, start, np.pi / 2

    if start <= -np.pi / 2:
        val_wrap = start + np.pi
        return 2, -np.pi / 2, end, val_wrap, np.pi / 2

    return 1, start, end, 0.0, 0.0


@njit(cache=True)
def _segment_in_band_space(
    p1,
    p2,
    segment_length,
    center,
    v,
    n,
    beta_i,
    beta_j,
    band_half_width,
    max_dist_squared,
    max_y_projection,
):
    p1 = p1 - center
    p2 = p2 - center

    dist_sq_p1 = p1.dot(p1)
    if dist_sq_p1 > max_dist_squared:
        return False, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0

    dist_sq_p2 = p2.dot(p2)
    if dist_sq_p2 > max_dist_squared:
        return False, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0

    p1_dot_n = p1.dot(n)
    if abs(p1_dot_n) > max_y_projection:
        return False, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0

    p2_dot_n = p2.dot(n)
    if abs(p2_dot_n) > max_y_projection:
        return False, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0

    dist_p1 = np.sqrt(dist_sq_p1)
    dist_p2 = np.sqrt(dist_sq_p2)
    p1_norm = p1 / dist_p1
    p2_norm = p2 / dist_p2

    d = p2 - p1
    d_norm = d / segment_length
    d_dot_v = d_norm.dot(v)
    d_dot_n = d_norm.dot(n)

    if abs(d_dot_v) < 1e-6:
        phi = np.pi / 2
    else:
        phi = np.sign(d_dot_v * d_dot_n) * np.arccos(np.abs(d_dot_v))

    p1_dot_v = p1_norm.dot(v)
    p1_dot_n = p1_norm.dot(n)
    if abs(p1_dot_v) < 1e-6:
        p1_ang = np.pi / 2
    else:
        p1_ang = np.sign(p1_dot_v * p1_dot_n) * np.arccos(np.abs(p1_dot_v))

    p2_dot_v = p2_norm.dot(v)
    p2_dot_n = p2_norm.dot(n)
    if abs(p2_dot_v) < 1e-6:
        p2_ang = np.pi / 2
    else:
        p2_ang = np.sign(p2_dot_v * p2_dot_n) * np.arccos(np.abs(p2_dot_v))

    th1 = np.pi / \
        2 if dist_p1 <= band_half_width else np.arcsin(
            band_half_width / dist_p1)
    th2 = np.pi / \
        2 if dist_p2 <= band_half_width else np.arcsin(
            band_half_width / dist_p2)

    p1_dot_p2 = p1_norm.dot(p2_norm)
    if abs(p1_dot_p2) < np.cos(th1 + th2):
        return False, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0

    curr_cnt = 1
    curr_s1, curr_e1 = -beta_i, beta_i
    curr_s2, curr_e2 = 0.0, 0.0

    cone_cnt, c_s1, c_e1, c_s2, c_e2 = _get_normalized_angle_intervals(
        phi, beta_j)
    curr_cnt, curr_s1, curr_e1, curr_s2, curr_e2 = intersect_interval_sets(
        curr_cnt, curr_s1, curr_e1, curr_s2, curr_e2, cone_cnt, c_s1, c_e1, c_s2, c_e2
    )
    if curr_cnt == 0:
        return False, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0

    p1_cnt, p1_s1, p1_e1, p1_s2, p1_e2 = _get_normalized_angle_intervals(
        p1_ang, th1)
    curr_cnt, curr_s1, curr_e1, curr_s2, curr_e2 = intersect_interval_sets(
        curr_cnt, curr_s1, curr_e1, curr_s2, curr_e2, p1_cnt, p1_s1, p1_e1, p1_s2, p1_e2
    )
    if curr_cnt == 0:
        return False, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0

    p2_cnt, p2_s1, p2_e1, p2_s2, p2_e2 = _get_normalized_angle_intervals(
        p2_ang, th2)
    curr_cnt, curr_s1, curr_e1, curr_s2, curr_e2 = intersect_interval_sets(
        curr_cnt, curr_s1, curr_e1, curr_s2, curr_e2, p2_cnt, p2_s1, p2_e1, p2_s2, p2_e2
    )
    if curr_cnt == 0:
        return False, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0

    signed_dist_p1 = np.sign(p1_dot_v) * dist_p1
    signed_dist_p2 = np.sign(p2_dot_v) * dist_p2
    min_dist = min(signed_dist_p1, signed_dist_p2)
    max_dist = max(signed_dist_p1, signed_dist_p2)

    return True, curr_cnt, curr_s1, curr_e1, curr_s2, curr_e2, min_dist, max_dist


# FIXME: Are we merging similar value plateaus in the final histogram?
# If there is a big plateau that's split into many platforms we will not detect local max there.
@njit(cache=True, inline="always")
def _is_local_max(score_hist, idx, n, eps):
    cur = score_hist[idx]
    if n == 1:
        return True
    if idx == 0:
        return cur > score_hist[1] + eps
    if idx == n - 1:
        return cur > score_hist[n - 2] + eps

    left = score_hist[idx - 1]
    right = score_hist[idx + 1]

    # Strictly higher than both neighbors.
    return (cur > left + eps) and (cur > right + eps)


@njit(cache=True)
def _build_segment_sweep_histories(
    i,
    p1s,
    p2s,
    centers,
    dirs,
    lens,
    band_half_w,
    angle_tol,
    max_side_len,
    alpha,
    eps,
):
    N = p1s.shape[0]
    # assert N > 0, "_build_segment_sweep_histories: N must be > 0"
    # assert 0 <= i < N, "_build_segment_sweep_histories: i out of range"
    assert lens[i] > 0.0, "_build_segment_sweep_histories: parent length must be > 0"
    # assert band_half_w >= 0.0, "_build_segment_sweep_histories: band_half_w must be >= 0"
    # assert 0.0 < angle_tol <= np.pi / 2 + \
    #     1e-12, "_build_segment_sweep_histories: angle_tol out of range"
    # assert 0.0 <= alpha <= 1.0 + \
    #     1e-12, "_build_segment_sweep_histories: alpha out of range"
    # assert 0.0 < eps < 1e-3, "_build_segment_sweep_histories: eps out of range"

    # debug_this_segment = debug_enabled and (
    #     debug_segment_filter < 0 or debug_segment_filter == int(i)
    # )

    center_i = centers[i]
    dir_i = dirs[i]
    normal_i = np.array([-dir_i[1], dir_i[0]], np.float64)

    max_dist = 0.5 * lens[i] + max_side_len
    beta_i = min(angle_tol, np.arctan(2 * band_half_w / lens[i]))
    max_y_projection = max_dist * np.sin(beta_i) + band_half_w
    max_dist_squared = max_dist * max_dist

    # -----------------------------------------------------------------
    # Pass 1: Admittance & Static Projections
    # -----------------------------------------------------------------
    src_u1 = np.empty(N + 1, dtype=np.float64)
    src_u2 = np.empty(N + 1, dtype=np.float64)

    max_events = (N + 1) * 4
    event_phi = np.empty(max_events, dtype=np.float64)
    event_kind = np.empty(max_events, dtype=np.int8)
    event_sidx = np.empty(max_events, dtype=np.int32)
    ev_cnt = 0
    m = 0

    # Main Segment (Index 0)
    src_u1[0] = -0.5 * lens[i]
    src_u2[0] = 0.5 * lens[i]
    event_phi[0] = -beta_i
    event_kind[0] = 1
    event_sidx[0] = 0
    event_phi[1] = beta_i
    event_kind[1] = -1
    event_sidx[1] = 0
    ev_cnt = 2
    m = 1

    for j in range(N):
        if i == j:
            continue

        assert lens[j] > 0.0, "_build_segment_sweep_histories: all segment lengths must be > 0"
        beta_j = min(angle_tol, np.arctan(2 * band_half_w / lens[j]))
        (
            segment_admitted, count,
            lower1, upper1, lower2, upper2,
            _, _,
        ) = _segment_in_band_space(
            p1s[j], p2s[j], lens[j], center_i, dir_i, normal_i,
            beta_i, beta_j, band_half_w, max_dist_squared, max_y_projection,
        )

        if segment_admitted:
            # if debug_this_segment:
            #     print(
            #         "sweep_admit parent=", int(i),
            #         " seg=", int(j),
            #         " interval_count=", int(count),
            #         " lower1=", float(lower1),
            #         " upper1=", float(upper1),
            #         " lower2=", float(lower2),
            #         " upper2=", float(upper2),
            #     )
            # STATIC PROJECTION: Lock U coordinates to dir_i
            p1_loc = p1s[j] - center_i
            p2_loc = p2s[j] - center_i
            u1 = p1_loc[0] * dir_i[0] + p1_loc[1] * dir_i[1]
            u2 = p2_loc[0] * dir_i[0] + p2_loc[1] * dir_i[1]

            if u1 > u2:
                u1, u2 = u2, u1

            # assert m < src_u1.size, "_build_segment_sweep_histories: src_u buffer overflow"
            src_u1[m] = u1
            src_u2[m] = u2

            if count >= 1:
                # assert ev_cnt + 1 < max_events, "_build_segment_sweep_histories: type-1 event buffer overflow"
                event_phi[ev_cnt] = lower1
                event_kind[ev_cnt] = 1
                event_sidx[ev_cnt] = m
                ev_cnt += 1
                event_phi[ev_cnt] = upper1
                event_kind[ev_cnt] = -1
                event_sidx[ev_cnt] = m
                ev_cnt += 1
            if count == 2:
                # assert ev_cnt + 1 < max_events, "_build_segment_sweep_histories: type-2 event buffer overflow"
                event_phi[ev_cnt] = lower2
                event_kind[ev_cnt] = 1
                event_sidx[ev_cnt] = m
                ev_cnt += 1
                event_phi[ev_cnt] = upper2
                event_kind[ev_cnt] = -1
                event_sidx[ev_cnt] = m
                ev_cnt += 1
            m += 1

    # assert 1 <= m <= N, "_build_segment_sweep_histories: admitted segment count out of bounds"
    # assert 2 <= ev_cnt <= max_events, "_build_segment_sweep_histories: event count out of bounds"

    # -----------------------------------------------------------------
    # Pass 2: Build Atomic Intervals (Edges)
    # -----------------------------------------------------------------
    raw_E = np.empty(2 * m, dtype=np.float64)
    for j in range(m):
        raw_E[2*j] = src_u1[j]
        raw_E[2*j+1] = src_u2[j]

    raw_E = np.sort(raw_E)
    E = np.empty(2 * m, dtype=np.float64)
    E[0] = raw_E[0]
    K = 1
    for j in range(1, 2 * m):
        if raw_E[j] > E[K - 1] + eps:
            E[K] = raw_E[j]
            K += 1

    # Map static segments to atomic bins
    start_bin = np.empty(m, dtype=np.int32)
    end_bin = np.empty(m, dtype=np.int32)
    for j in range(m):
        idx = 0
        while idx < K and E[idx] < src_u1[j] - eps:
            idx += 1
        start_bin[j] = idx
        idx = 0
        while idx < K and E[idx] < src_u2[j] - eps:
            idx += 1
        end_bin[j] = idx
        # assert 0 <= start_bin[j] <= end_bin[j] <= K, "_build_segment_sweep_histories: invalid start/end atomic bin mapping"

    # -----------------------------------------------------------------
    # Pass 3: Sort Events and Setup Discretized Sweep
    # -----------------------------------------------------------------

    phi_left_hist = np.empty(ev_cnt, np.float64)
    phi_right_hist = np.empty(ev_cnt, np.float64)

    # Add a tiny epsilon to entry events so they process before exits at the exact same phi
    order = np.argsort(event_phi[:ev_cnt] +
                       (event_kind[:ev_cnt] == 1) * 1e-12)
    e_phi = event_phi[order]
    e_kind = event_kind[order]
    e_sidx = event_sidx[order]

    coverage_count = np.zeros(K, dtype=np.int32)
    score_hist = np.empty(ev_cnt, np.float64)
    phi_hist = np.empty(ev_cnt, np.float64)
    interval_cnt_hist = np.empty(ev_cnt, np.int32)
    support_cnt_hist = np.empty(ev_cnt, np.int32)

    Uc_buf = np.empty(K, dtype=np.float64)
    Vc_buf = np.empty(K, dtype=np.float64)

    num_platforms = 0
    p = 0

    # Prune micro-platforms threshold (e.g. 1e-4 radians ~ 0.005 degrees)
    min_platform_width = 1e-4

    active_segments = 0  # Start with 1 for the main segment

    # -----------------------------------------------------------------
    # Pass 4: The Counter Sweep
    # -----------------------------------------------------------------
    while p < ev_cnt:
        x = e_phi[p]
        q = p + 1
        while q < ev_cnt and abs(e_phi[q] - x) <= eps:
            q += 1

        # Apply topological updates (Atomic bin tracking)
        for t in range(p, q):
            s_idx = e_sidx[t]
            # assert 0 <= s_idx < m, "_build_segment_sweep_histories: event segment index out of range"
            s_b = start_bin[s_idx]
            e_b = end_bin[s_idx]
            # assert 0 <= s_b <= e_b <= K, "_build_segment_sweep_histories: event atomic bin range out of bounds"

            if e_kind[t] == 1:
                active_segments += 1  # Segment entered the band
                for b in range(s_b, e_b):
                    coverage_count[b] += 1
            else:
                active_segments -= 1  # Segment left the band
                for b in range(s_b, e_b):
                    coverage_count[b] -= 1
                    # assert coverage_count[b] >= 0, "_build_segment_sweep_histories: coverage_count dropped below zero"

        next_x = e_phi[q] if q < ev_cnt else x

        # If platform is wide enough to form a stable geometric state
        if next_x > x + min_platform_width:
            phi_mid = 0.5 * (x + next_x)

            # --- O(K) PRE-MERGED INTERVAL EXTRACTION ---
            m_cnt = 0
            in_interval = False
            start_u = 0.0

            # K endpoints means K-1 atomic bins
            for b in range(K - 1):
                is_cov = (coverage_count[b] > 0)

                if is_cov and not in_interval:
                    start_u = E[b]
                    in_interval = True
                elif not is_cov and in_interval:
                    # assert m_cnt < K, "_build_segment_sweep_histories: merged interval buffer overflow"
                    Uc_buf[m_cnt] = start_u
                    Vc_buf[m_cnt] = E[b]
                    m_cnt += 1
                    in_interval = False

            if in_interval:
                # assert m_cnt < K, "_build_segment_sweep_histories: merged interval buffer overflow on final flush"
                Uc_buf[m_cnt] = start_u
                Vc_buf[m_cnt] = E[K - 1]
                m_cnt += 1

            # assert m_cnt <= K, "_build_segment_sweep_histories: merged interval count exceeds K"

            # --- VIABLE REGIONS EVALUATION ---
            main_idx = -1
            for a in range(m_cnt):
                if Uc_buf[a] <= eps and Vc_buf[a] >= -eps:
                    main_idx = a
                    break

            vr_len = 0.0
            vr_intervals = 0
            if main_idx != -1 and m_cnt > 0:
                L_vr, R_vr = _viable_regions_for_first_intersection(
                    Uc_buf[:m_cnt],
                    Vc_buf[:m_cnt],
                    main_idx,
                    alpha,
                    # debug_this_segment,
                    # int(i),
                    # int(num_platforms),
                )
                vr_intervals = L_vr.size
                for a in range(vr_intervals):
                    vr_len += R_vr[a] - L_vr[a]

            # assert num_platforms < ev_cnt, "_build_segment_sweep_histories: platform history buffer overflow"
            score_hist[num_platforms] = vr_len
            phi_left_hist[num_platforms] = x
            phi_right_hist[num_platforms] = next_x
            phi_hist[num_platforms] = phi_mid
            interval_cnt_hist[num_platforms] = vr_intervals

            # Support count correctly tracking active segments!
            support_cnt_hist[num_platforms] = max(0, active_segments - 1)
            num_platforms += 1

        p = q
    # -----------------------------------------------------------------
    # Pass 5: Compress Identical Score Plateaus & Prune Unstable Spikes
    # -----------------------------------------------------------------
    comp_n = 0
    i_idx = 0

    # Define your stability threshold (e.g., 2.0 degrees)
    min_stable_width = 1.0 * np.pi / 180.0

    while i_idx < num_platforms:
        j_idx = i_idx + 1
        max_sup = support_cnt_hist[i_idx]
        max_int = interval_cnt_hist[i_idx]

        # Scan forward while the score is identical (within eps)
        while j_idx < num_platforms and abs(score_hist[j_idx] - score_hist[i_idx]) <= eps:
            if support_cnt_hist[j_idx] > max_sup:
                max_sup = support_cnt_hist[j_idx]
            if interval_cnt_hist[j_idx] > max_int:
                max_int = interval_cnt_hist[j_idx]
            j_idx += 1

        # The plateau geometrically spans from the left edge of i_idx to the right edge of (j_idx - 1)
        p_left = phi_left_hist[i_idx]
        p_right = phi_right_hist[j_idx - 1]
        width = p_right - p_left
        true_midpoint = 0.5 * (p_left + p_right)

        # ONLY keep the plateau if it is wide enough to be stable
        if width >= min_stable_width:
            score_hist[comp_n] = score_hist[i_idx]
            phi_hist[comp_n] = true_midpoint
            interval_cnt_hist[comp_n] = max_int
            support_cnt_hist[comp_n] = max_sup
            comp_n += 1

        i_idx = j_idx

    # 3. Strict Fallback: If everything was unstable (or no platforms existed),
    # return exactly one baseline mode at phi = 0.0
    if comp_n == 0:
        score_hist[0] = lens[i]
        phi_hist[0] = 0.0
        interval_cnt_hist[0] = 1
        support_cnt_hist[0] = 0
        comp_n = 1

    return score_hist[:comp_n], phi_hist[:comp_n], interval_cnt_hist[:comp_n], support_cnt_hist[:comp_n], comp_n


@njit(cache=True, fastmath=True)
def _viable_regions_for_first_intersection(
    U: np.ndarray,
    V: np.ndarray,
    main_segment_idx: int,
    alpha: float,
    # debug_enabled: bool = False,
    # debug_parent: int = -1,
    # debug_bin: int = -1,
):
    """Compute viable regions by sweeping H(t) against pruned anchor levels.

    Anchor levels are knot values H(U[i]), H(V[i]) filtered to the main-segment
    H band [H(U_main), H(V_main)]. The final viable set is the union over all
    anchors of points x that satisfy:
      - x > a and H(x) >= H(a)
      - x < a and H(x) <= H(a)
      - x = a (anchor itself).
    """
    n = U.size
    m = 2 * n
    cap = (2 * n + 2) * (2 * n + 2)
    Ltmp = np.empty(cap, U.dtype)
    Rtmp = np.empty(cap, U.dtype)

    if n == 0:
        return Ltmp[:0], Rtmp[:0]
    # assert 0 <= main_segment_idx < n, "_viable_regions_for_first_intersection: main_segment_idx out of range"

    eps = 1e-12

    # # Coverage knots must be ordered and non-empty per segment.
    # for i in range(n):
    #     assert V[i] >= U[i] - \
    #         eps, "_viable_regions_for_first_intersection: interval endpoint order violated"
    #     if i > 0:
    #         assert U[i] >= V[i - 1] - \
    #             eps, "_viable_regions_for_first_intersection: input intervals must be sorted/disjoint"

    # Interleaved knot positions T = [U0, V0, U1, V1, ...] and knot values H(T).
    T = np.empty(m, U.dtype)
    H = np.empty(m, U.dtype)

    f = 0.0
    for i in range(n):
        T[i * 2] = U[i]
        H[i * 2] = f - alpha * U[i]

        f += V[i] - U[i]
        T[i * 2 + 1] = V[i]
        H[i * 2 + 1] = f - alpha * V[i]

    main_L_H = H[main_segment_idx * 2]
    main_R_H = H[main_segment_idx * 2 + 1]
    if main_L_H > main_R_H:
        tmp = main_L_H
        main_L_H = main_R_H
        main_R_H = tmp

    # Select anchors by scanning outwards from main segment.
    # Left scan stops when H(V_i) exceeds main_R_H.
    # Right scan stops when H(U_i) drops below main_L_H.
    max_anchors = m
    A_pos = np.empty(max_anchors, U.dtype)
    A_val = np.empty(max_anchors, U.dtype)
    k = 0

    main_l_idx = main_segment_idx * 2
    main_r_idx = main_segment_idx * 2 + 1

    # Always keep main segment endpoints.
    A_pos[k] = T[main_l_idx]
    A_val[k] = H[main_l_idx]
    # if debug_enabled:
    #     print(
    #         "vr_anchor_keep parent=", debug_parent,
    #         " bin=", debug_bin,
    #         " idx=", main_l_idx,
    #         " T=", T[main_l_idx],
    #         " H=", H[main_l_idx],
    #         " reason=main_endpoint",
    #     )
    k += 1

    A_pos[k] = T[main_r_idx]
    A_val[k] = H[main_r_idx]
    # if debug_enabled:
    #     print(
    #         "vr_anchor_keep parent=", debug_parent,
    #         " bin=", debug_bin,
    #         " idx=", main_r_idx,
    #         " T=", T[main_r_idx],
    #         " H=", H[main_r_idx],
    #         " reason=main_endpoint",
    #     )
    k += 1

    # Scan left from main segment.
    if main_segment_idx > 0:
        for seg_i in range(main_segment_idx - 1, -1, -1):
            right_idx = seg_i * 2 + 1
            if H[right_idx] > main_R_H + eps:
                # if debug_enabled:
                #     print(
                #         "vr_anchor_stop_left parent=", debug_parent,
                #         " bin=", debug_bin,
                #         " seg=", seg_i,
                #         " idx=", right_idx,
                #         " T=", T[right_idx],
                #         " H=", H[right_idx],
                #         " main_R_H=", main_R_H,
                #         " reason=H_above_main_R",
                #     )
                break

            left_idx = seg_i * 2
            A_pos[k] = T[left_idx]
            A_val[k] = H[left_idx]
            # if debug_enabled:
            #     print(
            #         "vr_anchor_keep parent=", debug_parent,
            #         " bin=", debug_bin,
            #         " idx=", left_idx,
            #         " T=", T[left_idx],
            #         " H=", H[left_idx],
            #         " reason=left_scan_within_main_H",
            #     )
            k += 1

            A_pos[k] = T[right_idx]
            A_val[k] = H[right_idx]
            # if debug_enabled:
            #     print(
            #         "vr_anchor_keep parent=", debug_parent,
            #         " bin=", debug_bin,
            #         " idx=", right_idx,
            #         " T=", T[right_idx],
            #         " H=", H[right_idx],
            #         " reason=left_scan_within_main_H",
            #     )
            k += 1

    # Scan right from main segment.
    if main_segment_idx < (n - 1):
        for seg_i in range(main_segment_idx + 1, n):
            left_idx = seg_i * 2
            if H[left_idx] < main_L_H - eps:
                # if debug_enabled:
                #     print(
                #         "vr_anchor_stop_right parent=", debug_parent,
                #         " bin=", debug_bin,
                #         " seg=", seg_i,
                #         " idx=", left_idx,
                #         " T=", T[left_idx],
                #         " H=", H[left_idx],
                #         " main_L_H=", main_L_H,
                #         " reason=H_below_main_L",
                #     )
                break

            right_idx = seg_i * 2 + 1
            A_pos[k] = T[left_idx]
            A_val[k] = H[left_idx]
            # if debug_enabled:
            #     print(
            #         "vr_anchor_keep parent=", debug_parent,
            #         " bin=", debug_bin,
            #         " idx=", left_idx,
            #         " T=", T[left_idx],
            #         " H=", H[left_idx],
            #         " reason=right_scan_within_main_H",
            #     )
            k += 1

            A_pos[k] = T[right_idx]
            A_val[k] = H[right_idx]
            # if debug_enabled:
            #     print(
            #         "vr_anchor_keep parent=", debug_parent,
            #         " bin=", debug_bin,
            #         " idx=", right_idx,
            #         " T=", T[right_idx],
            #         " H=", H[right_idx],
            #         " reason=right_scan_within_main_H",
            #     )
            k += 1

    if k == 0:
        return Ltmp[:0], Rtmp[:0]

    cnt = 0

    # Add anchors as singleton viable points so they are always included.
    for a in range(k):
        # assert cnt < cap, "_viable_regions_for_first_intersection: anchor singleton append overflow"
        Ltmp[cnt] = A_pos[a]
        Rtmp[cnt] = A_pos[a]
        # if debug_enabled:
        #     print(
        #         "vr_add_anchor_point parent=", debug_parent,
        #         " bin=", debug_bin,
        #         " a=", a,
        #         " x=", A_pos[a],
        #         " H=", A_val[a],
        #     )
        cnt += 1

    # Left ray x < U[0], where H(x) = -alpha*x and all anchors are to the right.
    # Condition reduces to H(x) <= max_anchor_level.
    max_c = A_val[0]
    min_c = A_val[0]
    for a in range(1, k):
        if A_val[a] > max_c:
            max_c = A_val[a]
        if A_val[a] < min_c:
            min_c = A_val[a]

    if alpha > eps:
        x_left = -max_c / alpha
        if x_left < U[0] - eps:
            # assert cnt < cap, "_viable_regions_for_first_intersection: left ray append overflow"
            Ltmp[cnt] = x_left
            Rtmp[cnt] = U[0]
            # if debug_enabled:
            #     print(
            #         "vr_add_left_interval parent=", debug_parent,
            #         " bin=", debug_bin,
            #         " L=", x_left,
            #         " R=", U[0],
            #     )
            cnt += 1

    # Interior sweep on each linear piece [T[j], T[j+1]].
    # Roots of H(x)=const split each piece into sub-intervals where membership is constant.
    roots = np.empty(k, U.dtype)
    for j in range(m - 1):
        t0 = T[j]
        t1 = T[j + 1]
        if t1 <= t0 + eps:
            continue

        h0 = H[j]
        h1 = H[j + 1]
        s = (h1 - h0) / (t1 - t0)

        nroots = 0
        if abs(s) > eps:
            for a in range(k):
                xr = t0 + (A_val[a] - h0) / s
                if xr > t0 + eps and xr < t1 - eps:
                    roots[nroots] = xr
                    nroots += 1

        if nroots > 0:
            roots_sorted = np.sort(roots[:nroots])
            # for rr in range(1, nroots):
            #     assert roots_sorted[rr] >= roots_sorted[rr - 1] - \
            #         eps, "_viable_regions_for_first_intersection: roots not sorted"
        else:
            roots_sorted = roots[:0]

        seg_l = t0
        for r_idx in range(nroots + 1):
            seg_r = t1 if r_idx == nroots else roots_sorted[r_idx]
            if seg_r <= seg_l + eps:
                seg_l = seg_r
                continue

            xm = 0.5 * (seg_l + seg_r)
            hm = h0 + s * (xm - t0)

            c_active = 0
            for a in range(k):
                if xm > A_pos[a] + eps:
                    if hm >= A_val[a] - eps:
                        c_active += 1
                elif xm < A_pos[a] - eps:
                    if hm <= A_val[a] + eps:
                        c_active += 1
                else:
                    c_active += 1

            if c_active > 0:
                # assert cnt < cap, "_viable_regions_for_first_intersection: interior interval append overflow"
                Ltmp[cnt] = seg_l
                Rtmp[cnt] = seg_r
                # if debug_enabled:
                #     print(
                #         "vr_add_piece_interval parent=", debug_parent,
                #         " bin=", debug_bin,
                #         " piece=", j,
                #         " L=", seg_l,
                #         " R=", seg_r,
                #         " hm=", hm,
                #         " c_active=", c_active,
                #     )
                cnt += 1

            seg_l = seg_r

    # Right ray x > V[-1], where H(x) = f - alpha*x and all anchors are to the left.
    # Condition reduces to H(x) >= min_anchor_level.
    if alpha > eps:
        x_right = (f - min_c) / alpha
        if x_right > V[-1] + eps:
            # assert cnt < cap, "_viable_regions_for_first_intersection: right ray append overflow"
            Ltmp[cnt] = V[-1]
            Rtmp[cnt] = x_right
            # if debug_enabled:
            #     print(
            #         "vr_add_right_interval parent=", debug_parent,
            #         " bin=", debug_bin,
            #         " L=", V[-1],
            #         " R=", x_right,
            #     )
            cnt += 1

    order = np.argsort(Ltmp[:cnt])
    Ls = np.empty(cnt, U.dtype)
    Rs = np.empty(cnt, U.dtype)
    for k in range(cnt):
        idx = order[k]
        Ls[k] = Ltmp[idx]
        Rs[k] = Rtmp[idx]
    Ls_merged, Rs_merged = merge_sorted_intervals(Ls, Rs)

    # assert Ls_merged.size == Rs_merged.size, "_viable_regions_for_first_intersection: merged L/R size mismatch"
    mrg_n = Ls_merged.size
    # for i in range(mrg_n):
    #     assert Rs_merged[i] >= Ls_merged[i] - \
    #         eps, "_viable_regions_for_first_intersection: merged interval has negative width"
    #     if i > 0:
    #         # After merge, intervals must be ordered and disjoint.
    #         assert Ls_merged[i] >= Rs_merged[i - 1] - \
    #             eps, "_viable_regions_for_first_intersection: merged intervals overlap/out of order"

    # Counter-style integrity check over merged intervals:
    # for each interval we must open once and close once, ending at zero.
    # open_cnt = 0
    # for i in range(mrg_n):
    #     # assert open_cnt == 0, "_viable_regions_for_first_intersection: open counter not reset before interval"
    #     open_cnt += 1
    #     open_cnt -= 1
    # assert open_cnt == 0, "_viable_regions_for_first_intersection: open counter did not close"

    return Ls_merged, Rs_merged


@njit(cache=True, fastmath=False, parallel=False)
def build_virtual_segments_and_coverage_intervals(
    p1s,
    p2s,
    centers,
    dirs,
    lens,
    *,
    mode_k: int,
    band_half_w: float,
    angle_tol: float,
    max_side_len: float,
    side_fill_percent: float,
    eps: float = 1e-9,
):
    """Build orientation modes and interval evidence for all input segments.

    This routine converts each input segment into one original orientation mode
    plus up to ``mode_k`` additional rotated orientation modes,
    (virtual segments), then computes per-mode merged coverage intervals,
    support indices, and viable regions used by downstream pairing/quad generation.

    Parameters
    ----------
    p1s, p2s : ndarray, shape (N, 2)
        Endpoints of the original segments.
    centers : ndarray, shape (N, 2)
        Segment centers, typically ``0.5 * (p1s + p2s)``.
    dirs : ndarray, shape (N, 2)
        Unit direction vectors of original segments.
    lens : ndarray, shape (N,)
        Original segment lengths.
    mode_k : int
        Maximum number of additional rotated candidates kept per original
        segment (on top of the always-kept original orientation).
        ``mode_k = 1`` keeps 2 modes per segment in total:
        original + best rotated candidate.
    band_half_w : float
        Half-width of the support band around each candidate mode line.
    angle_tol : float
        Angular admissibility threshold (radians) for supporting segments.
    max_side_len : float
        Maximum side length used to bound longitudinal search windows.
    side_fill_percent : float
        Fill ratio parameter forwarded to viable-region computation.
    eps : float, default=1e-9
        Numerical tolerance for interval clipping/merging checks.

    Returns
    -------
    dirs_v : ndarray, shape (M, 2)
        Direction of each selected mode.
    lens_v : ndarray, shape (M,)
        Length of each selected mode.
    mode_offsets : ndarray, shape (N + 1,)
        Prefix offsets mapping parent segment ``i`` to mode range
        ``[mode_offsets[i], mode_offsets[i+1])``.
    mode_parent : ndarray, shape (M,)
        Parent original segment index for each mode.
    mode_rank : ndarray, shape (M,)
        In-parent rank of each mode (0 is best score among kept modes).
    centers_v : ndarray, shape (M, 2)
        Center for each virtual segment (inherited from parent centers).
    U_cov, V_cov : ndarray
        Flattened merged coverage intervals per mode.
    cov_offsets : ndarray, shape (M + 1,)
        Prefix offsets for slicing per-mode coverage intervals from
        ``U_cov``/``V_cov``.
    vr_offsets : ndarray, shape (M + 1,)
        Prefix offsets for slicing per-mode viable-region intervals from
        ``L_all``/``R_all``.
    L_all, R_all : ndarray
        Flattened viable-region intervals per mode.
    support_indices : ndarray
        Flattened supporting segment indices per mode.
    support_offsets : ndarray, shape (M + 1,)
        Prefix offsets for slicing per-mode support indices from
        ``support_indices``.

    Algorithm Overview
    ------------------
     1. For each original segment ``i``, build an orientation sweep histogram over
         admissible angular events and score one candidate angle per sweep bin.
         2. Always keep the original orientation, then keep up to ``mode_k`` best
             rotated candidates (selection sort on score), yielding
       mode direction/length and per-mode pre-counts:
       - merged coverage interval count,
       - supporting segment count.
    3. Prefix-sum these counts to preallocate flat output buffers once
       (coverage/support), avoiding dynamic list growth in hot paths.
    4. For each mode, recompute admitted supports in its band frame, insert projected
       intervals, merge them, and write directly into the preallocated coverage slice.
    5. Compute viable-region counts from merged coverage, prefix-sum them, then fill
       viable-region intervals in a final fixed-array pass.

    Notes
    -----
    The implementation is optimized for Numba: fixed-shape buffers plus offset-based
    flattening are preferred over Python ragged containers for speed and compilation
    stability.
    """
    N = p1s.shape[0]
    # assert N > 0, "build_virtual_segments_and_coverage_intervals: N must be > 0"
    # assert mode_k >= 0, "build_virtual_segments_and_coverage_intervals: mode_k must be >= 0"
    # assert 0.0 < angle_tol <= np.pi / 2 + \
    #     1e-12, "build_virtual_segments_and_coverage_intervals: angle_tol out of range"
    # assert max_side_len >= 0.0, "build_virtual_segments_and_coverage_intervals: max_side_len must be >= 0"
    # assert 0.0 <= side_fill_percent <= 1.0 + \
    #     1e-12, "build_virtual_segments_and_coverage_intervals: side_fill_percent out of range"
    # assert 0.0 < eps < 1e-3, "build_virtual_segments_and_coverage_intervals: eps out of range"

    # Hard cap for plausible orientation modes per parent segment.

    mode_offsets = np.empty(N + 1, np.int32)
    mode_offsets[0] = 0

    max_total_modes = N * (mode_k + 1)
    mode_dirs_buf = np.empty((max_total_modes, 2), np.float64)
    mode_lens_buf = np.empty(max_total_modes, np.float64)
    mode_interval_cnt_buf = np.empty(max_total_modes, np.int32)
    mode_support_cnt_buf = np.empty(max_total_modes, np.int32)

    for i in prange(N):
        # 1. Fetch exact mid-platform evaluations from the stateless sweep
        score_hist, phi_hist, interval_cnt_hist, support_cnt_hist, hist_n = _build_segment_sweep_histories(
            i,
            p1s,
            p2s,
            centers,
            dirs,
            lens,
            band_half_w,
            angle_tol,
            max_side_len,
            side_fill_percent,
            eps,
        )

        # debug_this_segment = debug_enabled and (
        #     debug_segment_filter < 0 or debug_segment_filter == int(i)
        # )
        # if debug_this_segment:
        #     print("sweep_hist_start parent=", int(i), " hist_n=", int(hist_n))
        #     for t in range(hist_n):
        #         print(
        #             "sweep_hist_bin parent=", int(i),
        #             " bin=", int(t),
        #             " phi(deg)=", np.rad2deg(float(phi_hist[t])),
        #             " score=", float(score_hist[t]),
        #             " interval_cnt=", int(interval_cnt_hist[t]),
        #             " support_cnt=", int(support_cnt_hist[t]),
        #         )

        dir_i = dirs[i]

        # assert hist_n > 0, "build_virtual_segments_and_coverage_intervals: sweep must return at least one candidate"
        # Safe fallback if sweep returns nothing

        phi_tmp = np.empty(hist_n, np.float64)
        score_tmp = np.empty(hist_n, np.float64)
        interval_cnt_hist_tmp = np.empty(hist_n, np.int32)
        support_cnt_hist_tmp = np.empty(hist_n, np.int32)

        # Island-wise 1D NMS over positive-support sweep bins
        # FIXME: Pull this out to be a function parameter
        nms_radius = 5.0 * np.pi / 180.0
        min_global_peak_ratio = 0.3
        keep_n = 0
        i_idx = 0

        while i_idx < hist_n:
            if support_cnt_hist[i_idx] == 0:
                i_idx += 1
                continue

            island_start = i_idx
            island_end = i_idx
            while island_end < hist_n and support_cnt_hist[island_end] > 0:
                island_end += 1

            island_len = island_end - island_start
            selected_in_island = np.zeros(island_len, dtype=np.uint8)
            suppressed = np.zeros(island_len, dtype=np.uint8)

            for _ in range(island_len):
                best_val = -1.0
                best_idx = -1
                for k in range(island_len):
                    if suppressed[k] == 0:
                        global_idx = island_start + k
                        if not _is_local_max(score_hist, global_idx, hist_n, eps):
                            continue
                        val = score_hist[global_idx]
                        if val > best_val:
                            best_val = val
                            best_idx = k

                if best_idx == -1:
                    break

                selected_in_island[best_idx] = 1
                suppressed[best_idx] = 1
                best_phi = phi_hist[island_start + best_idx]

                # Suppress nearby within radius
                for k in range(island_len):
                    if suppressed[k] == 0:
                        phi_k = phi_hist[island_start + k]
                        dphi = abs(phi_k - best_phi)
                        if dphi > np.pi:
                            dphi = 2.0 * np.pi - dphi
                        if dphi <= nms_radius:
                            suppressed[k] = 1

            # Gather survivors
            for k in range(island_len):
                if selected_in_island[k] != 0:
                    global_idx = island_start + k
                    phi_tmp[keep_n] = phi_hist[global_idx]
                    score_tmp[keep_n] = score_hist[global_idx]
                    interval_cnt_hist_tmp[keep_n] = interval_cnt_hist[global_idx]
                    support_cnt_hist_tmp[keep_n] = support_cnt_hist[global_idx]
                    keep_n += 1

            i_idx = island_end

        # Global confidence gate: retain only peaks that are close enough to the
        # best surviving peak score, even if they are far apart in angle.
        if keep_n > 0:
            best_score = score_tmp[0]
            for t in range(1, keep_n):
                if score_tmp[t] > best_score:
                    best_score = score_tmp[t]

            min_keep_score = min_global_peak_ratio * best_score
            write = 0
            for t in range(keep_n):
                if score_tmp[t] + eps >= min_keep_score:
                    phi_tmp[write] = phi_tmp[t]
                    score_tmp[write] = score_tmp[t]
                    interval_cnt_hist_tmp[write] = interval_cnt_hist_tmp[t]
                    support_cnt_hist_tmp[write] = support_cnt_hist_tmp[t]
                    write += 1
            keep_n = write

        if keep_n == 0:
            phi_tmp[0] = 0.0
            score_tmp[0] = lens[i]
            interval_cnt_hist_tmp[0] = 1
            support_cnt_hist_tmp[0] = 0
            keep_n = 1
            # if debug_this_segment:
            #     print(
            #         "sweep_fallback parent=", int(i),
            #         " phi=", float(phi_tmp[0]),
            #         " score=", float(score_tmp[0]),
            #         " interval_cnt=", int(interval_cnt_hist_tmp[0]),
            #         " support_cnt=", int(support_cnt_hist_tmp[0]),
            #     )

        # Keep only rotated candidates that are not near the original orientation.
        # Peaks within 2 degrees from phi=0 are considered redundant.
        min_rot_angle = 2.0 * np.pi / 180.0
        rot_keep_n = 0
        for t in range(keep_n):
            if abs(phi_tmp[t]) <= min_rot_angle + eps:
                continue
            phi_tmp[rot_keep_n] = phi_tmp[t]
            score_tmp[rot_keep_n] = score_tmp[t]
            interval_cnt_hist_tmp[rot_keep_n] = interval_cnt_hist_tmp[t]
            support_cnt_hist_tmp[rot_keep_n] = support_cnt_hist_tmp[t]
            rot_keep_n += 1

        top_rot_n = min(rot_keep_n, mode_k)

        # if debug_this_segment:
        #     print(
        #         "sweep_candidates parent=", int(i),
        #         " keep_n=", int(keep_n),
        #         " rot_keep_n=", int(rot_keep_n),
        #         " top_rot_n=", int(top_rot_n),
        #     )
        #     for t in range(rot_keep_n):
        #         print(
        #             "sweep_candidate parent=", int(i),
        #             " idx=", int(t),
        #             " phi=", float(phi_tmp[t]),
        #             " score=", float(score_tmp[t]),
        #             " interval_cnt=", int(interval_cnt_hist_tmp[t]),
        #             " support_cnt=", int(support_cnt_hist_tmp[t]),
        #             " selected=", int(t < top_rot_n),
        #         )

        # Partial selection sort: place top rotated-N scores at the front
        for a in range(top_rot_n):
            best = a
            for b in range(a + 1, rot_keep_n):
                if score_tmp[b] > score_tmp[best]:
                    best = b
            if best != a:
                # Swap values
                score_tmp[a], score_tmp[best] = score_tmp[best], score_tmp[a]
                phi_tmp[a], phi_tmp[best] = phi_tmp[best], phi_tmp[a]
                interval_cnt_hist_tmp[a], interval_cnt_hist_tmp[best] = interval_cnt_hist_tmp[best], interval_cnt_hist_tmp[a]
                support_cnt_hist_tmp[a], support_cnt_hist_tmp[best] = support_cnt_hist_tmp[best], support_cnt_hist_tmp[a]

        out_base = mode_offsets[i]
        out_n = 1 + top_rot_n
        mode_offsets[i + 1] = out_base + out_n
        # if debug_this_segment and top_n > 0:
        #     print(
        #         "sweep_selected_rank0 parent=", int(i),
        #         " phi=", float(phi_tmp[0]),
        #         " score=", float(score_tmp[0]),
        #         " interval_cnt=", int(interval_cnt_hist_tmp[0]),
        #         " support_cnt=", int(support_cnt_hist_tmp[0]),
        #     )
        # assert 0 <= mode_offsets[i] <= mode_offsets[i +
        #                                             1] <= max_total_modes, "build_virtual_segments_and_coverage_intervals: mode_offsets out of bounds"
        # Rank 0: always keep the original segment orientation.
        mode_dirs_buf[out_base, 0] = dir_i[0]
        mode_dirs_buf[out_base, 1] = dir_i[1]
        mode_lens_buf[out_base] = lens[i]
        mode_interval_cnt_buf[out_base] = np.int32(N)
        mode_support_cnt_buf[out_base] = np.int32(max(0, N - 1))

        # Rank 1..: rotated candidates.
        for t in range(top_rot_n):
            phi = phi_tmp[t]
            c = np.cos(phi)
            s = np.sin(phi)
            out_idx = out_base + 1 + t
            mode_dirs_buf[out_idx, 0] = dir_i[0] * c - dir_i[1] * s
            mode_dirs_buf[out_idx, 1] = dir_i[0] * s + dir_i[1] * c
            mode_lens_buf[out_idx] = lens[i] * np.cos(abs(phi))
            mode_interval_cnt_buf[out_idx] = interval_cnt_hist_tmp[t]
            mode_support_cnt_buf[out_idx] = support_cnt_hist_tmp[t]

    M = int(mode_offsets[-1])
    dirs_v = mode_dirs_buf[:M]
    lens_v = mode_lens_buf[:M]
    mode_interval_cnt = mode_interval_cnt_buf[:M]
    mode_support_cnt = mode_support_cnt_buf[:M]

    centers_v = np.empty((M, 2), dtype=np.float64)
    mode_parent = np.empty(M, dtype=np.int32)
    mode_rank = np.empty(M, dtype=np.int32)
    for i in range(centers.shape[0]):
        a = int(mode_offsets[i])
        b = int(mode_offsets[i + 1])
        for k in range(a, b):
            centers_v[k, 0] = centers[i, 0]
            centers_v[k, 1] = centers[i, 1]
            mode_parent[k] = np.int32(i)
            mode_rank[k] = np.int32(k - a)

    # -------------------------------------------------------------------------
    # Final Geometric Pass & Array Pre-allocation
    # -------------------------------------------------------------------------
    cov_offsets = np.empty(M + 1, dtype=np.int32)
    vr_offsets = np.empty(M + 1, dtype=np.int32)
    support_offsets = np.empty(M + 1, dtype=np.int32)

    cov_offsets[0] = 0
    vr_offsets[0] = 0
    support_offsets[0] = 0

    # 1. UPPER BOUND ALLOCATIONS
    max_cov_size = np.sum(mode_support_cnt) + M
    U_cov = np.empty(max_cov_size, dtype=np.float64)
    V_cov = np.empty(max_cov_size, dtype=np.float64)

    max_vr_size = np.sum(mode_interval_cnt) + M
    L_all = np.empty(max_vr_size, dtype=np.float64)
    R_all = np.empty(max_vr_size, dtype=np.float64)

    max_supports = np.sum(mode_support_cnt)
    support_indices = np.empty(max_supports, dtype=np.int32)

    # Dynamic counts to tightly pack the true final arrays
    global_cov_cnt = 0
    global_vr_cnt = 0
    global_sup_cnt = 0

    N_parent = centers.shape[0]

    for m in prange(M):
        parent_i = mode_parent[m]
        center_i = centers[parent_i]
        shifted_dir_i = dirs_v[m]
        normal_i = np.asarray(
            [-shifted_dir_i[1], shifted_dir_i[0]], dtype=np.float64)

        seed_half = 0.5 * lens_v[m]
        win_l = -seed_half - max_side_len
        win_r = +seed_half + max_side_len
        max_dist_sq = (0.5 * lens[parent_i] + max_side_len) ** 2

        # Overallocate the LOCAL buffer to N_parent+1 just to be perfectly safe
        # against float-desyncs during the Cartesian check. It costs zero memory.
        U_buf = np.empty(N_parent + 1, dtype=np.float64)
        V_buf = np.empty(N_parent + 1, dtype=np.float64)
        nins = 0

        # Inject main segment
        U_buf[nins] = max(-seed_half, win_l)
        V_buf[nins] = min(seed_half, win_r)
        nins += 1

        # 2. Gather exact projections
        for j in range(N_parent):
            if j == parent_i:
                continue

            dir_j = dirs[j]
            beta_j = min(angle_tol, np.arctan(2.0 * band_half_w / lens[j]))
            dot_ij = abs(shifted_dir_i[0] *
                         dir_j[0] + shifted_dir_i[1] * dir_j[1])
            dot_ij = min(1.0, max(-1.0, dot_ij))
            if np.arccos(dot_ij) > beta_j:
                continue

            d1 = p1s[j] - center_i
            d2 = p2s[j] - center_i
            if d1.dot(d1) > max_dist_sq or d2.dot(d2) > max_dist_sq:
                continue

            s1 = d1[0] * normal_i[0] + d1[1] * normal_i[1]
            s2 = d2[0] * normal_i[0] + d2[1] * normal_i[1]
            if abs(s1) > band_half_w + eps or abs(s2) > band_half_w + eps:
                continue

            t1 = d1[0] * shifted_dir_i[0] + d1[1] * shifted_dir_i[1]
            t2 = d2[0] * shifted_dir_i[0] + d2[1] * shifted_dir_i[1]
            l = min(t1, t2)
            r = max(t1, t2)

            u = max(l, win_l)
            v = min(r, win_r)
            if v <= u + eps:
                continue

            U_buf[nins] = u
            V_buf[nins] = v
            nins += 1

            # DYNAMICALLY PACK SUPPORTS
            if global_sup_cnt < max_supports:
                support_indices[global_sup_cnt] = np.int32(j)
                global_sup_cnt += 1

        # Write the exact offset based on what actually fit at phi_mid
        support_offsets[m + 1] = global_sup_cnt

        # 3. Fast argsort and sequential merge
        Uc = np.empty(nins, dtype=np.float64)
        Vc = np.empty(nins, dtype=np.float64)
        m_cnt = 0

        if nins > 0:
            order = np.argsort(U_buf[:nins])
            idx0 = order[0]
            cur_l = U_buf[idx0]
            cur_r = V_buf[idx0]

            for a in range(1, nins):
                idx = order[a]
                u_l = U_buf[idx]
                u_r = V_buf[idx]

                if u_l <= cur_r + eps:
                    if u_r > cur_r:
                        cur_r = u_r
                else:
                    Uc[m_cnt] = cur_l
                    Vc[m_cnt] = cur_r
                    m_cnt += 1
                    cur_l = u_l
                    cur_r = u_r

            Uc[m_cnt] = cur_l
            Vc[m_cnt] = cur_r
            m_cnt += 1

        # DYNAMICALLY PACK COVERAGE
        for a in range(m_cnt):
            if global_cov_cnt + a < max_cov_size:
                U_cov[global_cov_cnt + a] = Uc[a]
                V_cov[global_cov_cnt + a] = Vc[a]

        global_cov_cnt += m_cnt
        cov_offsets[m + 1] = global_cov_cnt

        # 4. Locate main segment index
        main_idx = -1
        for a in range(m_cnt):
            if Uc[a] <= eps and Vc[a] >= -eps:
                main_idx = a
                break

        # 5. Evaluate Viable Regions
        if main_idx != -1 and m_cnt > 0:
            L_vr, R_vr = _viable_regions_for_first_intersection(
                Uc[:m_cnt], Vc[:m_cnt], main_idx, side_fill_percent
            )

            if L_vr.size > 0:
                L_vr, R_vr = clip_merge_sorted_intervals(
                    L_vr, R_vr, win_l, win_r, eps
                )

            # DYNAMICALLY PACK VIABLE REGIONS
            for a in range(L_vr.size):
                if global_vr_cnt + a < max_vr_size:
                    L_all[global_vr_cnt + a] = L_vr[a]
                    R_all[global_vr_cnt + a] = R_vr[a]

            global_vr_cnt += L_vr.size

        vr_offsets[m + 1] = global_vr_cnt

    # Slicing the exact actual lengths returned
    return (
        dirs_v,
        lens_v,
        mode_offsets,
        mode_parent,
        mode_rank,
        centers_v,
        U_cov[:global_cov_cnt],
        V_cov[:global_cov_cnt],
        cov_offsets,
        vr_offsets,
        L_all[:global_vr_cnt],
        R_all[:global_vr_cnt],
        support_indices[:global_sup_cnt],
        support_offsets,
    )
