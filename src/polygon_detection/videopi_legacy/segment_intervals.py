import numpy as np
import numba as nb

from .fill_intervals import fill_intervals_anchor_at_knot
from .interval_helpers import clip_merge_sorted_intervals, merge_sorted_intervals, insert_pair_sorted

@nb.njit(parallel=True, cache=True, fastmath=True)
def build_candidates_and_regions(p1s, p2s, centers, dirs, lens,
                                 half_w: float, angle_tol: float,
                                 max_side_len: float,
                                 side_fill_percent: float,
                                 eps: float = 1e-9):
    """
    Build coverage intervals per reference line and viable regions for the first intersection.

    For each line i (with direction `dirs[i]`), we gather candidate segments j that are
    sufficiently aligned (|cos(theta)| >= cos(angle_tol)) and lie within a band of half-width
    `half_w`. Their projections define coverage intervals which are merged. From merged coverage,
    viable regions (where fill meets `alpha = side_fill_percent`) are computed using the tilted
    potential H(t) = F(t) - alpha*t (see fill_intervals).

    Args:
        p1s, p2s: (N,2) endpoints of all segments.
        centers: (N,2) centers of segments.
        dirs: (N,2) normalized directions of segments.
        lens: (N,) lengths of segments.
        half_w: Half-width of sampling band (pixels) around each reference line.
        angle_tol: Maximum deviation angle (radians) to accept candidates by orientation.
        max_side_len: Max allowed side length (defines window [win_l, win_r]).
        side_fill_percent: Alpha in [0,1] for fill threshold along the side.
        eps: Tolerance for interval non-emptiness and merging.

    Returns:
        (
          ids_offsets (N+1), ids_all (int32): CSR mapping i -> candidate indices j
          cov_full_offsets (N+1), U_full, V_full (float64): raw coverage intervals per i
          cov_merged_offsets (N+1), U_cov, V_cov (float64): merged coverage per i
          vr_offsets (N+1), L_all, R_all (float64): viable-region intervals per i
        )
    """
    N = p1s.shape[0]
    # ---- pass 1: count per line ----
    ids_counts = np.zeros(N, np.int32)
    cov_full_counts = np.zeros(N, np.int32)
    cov_merged_counts = np.zeros(N, np.int32)
    vr_counts = np.zeros(N, np.int32)
    cos_tol = np.cos(angle_tol)

    for i in nb.prange(N):
        center_i = centers[i]
        dir_i = dirs[i]
        normal_i = np.array([-dir_i[1], dir_i[0]], np.float64)

        seed_half = float(lens[i]) * 0.5
        win_l = -seed_half - float(max_side_len)
        win_r = +seed_half + float(max_side_len)

        # local buffers (worst-case N candidates)
        U_full_buf = np.empty(N, np.float64)
        V_full_buf = np.empty(N, np.float64)
        nins = 0
        cand_cnt = 0

        for j in range(N):
            # orientation gate
            dir_j = dirs[j]
            d = abs(dir_i[0]*dir_j[0] + dir_i[1]*dir_j[1])
            if d < cos_tol:
                continue
            # band gate: both endpoints within band around line i
            dx1 = float(p1s[j, 0]) - center_i[0]
            dy1 = float(p1s[j, 1]) - center_i[1]
            dx2 = float(p2s[j, 0]) - center_i[0]
            dy2 = float(p2s[j, 1]) - center_i[1]
            s1 = dx1*normal_i[0] + dy1*normal_i[1]
            s2 = dx2*normal_i[0] + dy2*normal_i[1]
            if abs(s1) > half_w or abs(s2) > half_w:
                continue

            # projection along dir_i (relative to center_i)
            t1 = dx1*dir_i[0] + dy1*dir_i[1]
            t2 = dx2*dir_i[0] + dy2*dir_i[1]
            l = t1 if t1 < t2 else t2
            r = t2 if t2 > t1 else t1

            u = l if l > win_l else win_l
            v = r if r < win_r else win_r
            if v <= u + eps:
                continue

            # insert into sorted list
            nins = insert_pair_sorted(U_full_buf, V_full_buf, nins, u, v)
            cand_cnt += 1

        if nins > 0:
            # merged coverage along i
            Uc, Vc = merge_sorted_intervals(
                U_full_buf[:nins], V_full_buf[:nins])
            cov_merged_counts[i] = Uc.size

            if Uc.size > 0:
                # viable regions (union over anchors)
                Lvr, Rvr = viable_regions_for_line(
                    Uc, Vc, side_fill_percent)

                if Lvr.size > 0:
                    Lvr, Rvr = clip_merge_sorted_intervals(
                        Lvr, Rvr, win_l, win_r, eps)
                    vr_counts[i] = Lvr.size
                else:
                    vr_counts[i] = 0
        else:
            cov_merged_counts[i] = 0
            vr_counts[i] = 0

        # TODO: Use one offset list for both ids and full coverage
        ids_counts[i] = cand_cnt
        cov_full_counts[i] = cand_cnt

    # ---- build offsets and allocate flat arrays ----
    ids_offsets = np.empty(N+1, np.int32)
    ids_offsets[0] = 0
    cov_full_offsets = np.empty(N+1, np.int32)
    cov_full_offsets[0] = 0
    cov_merged_offsets = np.empty(N+1, np.int32)
    cov_merged_offsets[0] = 0
    vr_offsets = np.empty(N+1, np.int32)
    vr_offsets[0] = 0
    for i in range(N):
        ids_offsets[i+1] = ids_offsets[i] + ids_counts[i]
        cov_full_offsets[i+1] = cov_full_offsets[i] + cov_full_counts[i]
        cov_merged_offsets[i+1] = cov_merged_offsets[i] + cov_merged_counts[i]
        vr_offsets[i+1] = vr_offsets[i] + vr_counts[i]

    ids_all = np.empty(ids_offsets[-1], np.int32)
    U_full = np.empty(cov_full_offsets[-1], np.float64)
    V_full = np.empty(cov_full_offsets[-1], np.float64)
    U_cov = np.empty(cov_merged_offsets[-1], np.float64)
    V_cov = np.empty(cov_merged_offsets[-1], np.float64)
    L_all = np.empty(vr_offsets[-1],  np.float64)
    R_all = np.empty(vr_offsets[-1],  np.float64)

    # ---- pass 2: fill ----
    for i in nb.prange(N):
        center_i = centers[i]
        dir_i = dirs[i]
        normal_i = np.array([-dir_i[1], dir_i[0]], np.float64)

        seed_half = float(lens[i]) * 0.5
        win_l = -seed_half - float(max_side_len)
        win_r = +seed_half + float(max_side_len)

        U_cov_buf = np.empty(N, np.float64)
        V_cov_buf = np.empty(N, np.float64)
        U_full_buf = np.empty(N, np.float64)
        V_full_buf = np.empty(N, np.float64)
        cand_tmp = np.empty(N, np.int32)

        nins = 0
        cand_cnt = 0

        for j in range(N):
            dir_j = dirs[j]
            # signed dot for orientation; abs() for gating
            d = abs(dir_i[0]*dir_j[0] + dir_i[1]*dir_j[1])
            if d < cos_tol:
                continue
            dx1 = float(p1s[j, 0]) - center_i[0]
            dy1 = float(p1s[j, 1]) - center_i[1]
            dx2 = float(p2s[j, 0]) - center_i[0]
            dy2 = float(p2s[j, 1]) - center_i[1]
            s1 = dx1*normal_i[0] + dy1*normal_i[1]
            s2 = dx2*normal_i[0] + dy2*normal_i[1]
            if abs(s1) > half_w or abs(s2) > half_w:
                continue

            t1 = dx1*dir_i[0] + dy1*dir_i[1]
            t2 = dx2*dir_i[0] + dy2*dir_i[1]
            l = t1 if t1 < t2 else t2
            r = t2 if t2 > t1 else t1

            u = l if l > win_l else win_l
            v = r if r < win_r else win_r
            if v <= u + eps:
                continue

            nins = insert_pair_sorted(U_cov_buf, V_cov_buf, nins, u, v)

            U_full_buf[cand_cnt] = u
            V_full_buf[cand_cnt] = v
            cand_tmp[cand_cnt] = j
            cand_cnt += 1

        # fill IDs (original order of acceptance)
        ids_a = ids_offsets[i]
        covf_a = cov_full_offsets[i]
        for k in range(cand_cnt):
            ids_all[ids_a + k] = cand_tmp[k]
            U_full[covf_a + k] = U_full_buf[k]
            V_full[covf_a + k] = V_full_buf[k]

        # merged + clipped coverage
        covm_a = cov_merged_offsets[i]
        if nins > 0:
            Uc, Vc = merge_sorted_intervals(
                U_cov_buf[:nins], V_cov_buf[:nins])
            for k in range(Uc.size):
                U_cov[covm_a + k] = Uc[k]
                V_cov[covm_a + k] = Vc[k]

            # viable regions
            vr_a = vr_offsets[i]
            if Uc.size > 0:
                Lvr, Rvr = viable_regions_for_line(
                    Uc, Vc, side_fill_percent)
                if Lvr.size > 0:
                    Lvr, Rvr = clip_merge_sorted_intervals(
                        Lvr, Rvr, win_l, win_r, eps)
                    for k in range(Lvr.size):
                        L_all[vr_a + k] = Lvr[k]
                        R_all[vr_a + k] = Rvr[k]

    return (ids_offsets, ids_all,
            cov_full_offsets, U_full, V_full,
            cov_merged_offsets, U_cov, V_cov,
            vr_offsets,  L_all, R_all,
            )


@nb.njit(cache=True, fastmath=True)
def viable_regions_for_line(U: np.ndarray, V: np.ndarray, alpha: float):
    """Compute union of viable regions along a line for a given fill threshold.

    For each knot in the interleaved sequence [U[0], V[0], U[1], V[1], ...],
    compute feasible intervals anchored at that knot, then merge across anchors.

    Args:
        U: Left endpoints of merged coverage segments along the line.
        V: Right endpoints of merged coverage segments along the line.
        alpha: Fill threshold in [0,1].

    Returns:
        (Ls_merged, Rs_merged): merged viable intervals.
    """
    # for each knot, at most m intervals L and R
    cap = (U.size * 2) * (U.size + 2)
    Ltmp = np.empty(cap, U.dtype)
    Rtmp = np.empty(cap, U.dtype)

    cnt = 0
    for i in range(U.size * 2):
        if i % 2 == 0:
            knot = U[i // 2]
        else:
            knot = V[i // 2]
        cnt += fill_intervals_anchor_at_knot(U,
                                             V, alpha, i, knot, Ltmp, Rtmp, cnt)

    order = np.argsort(Ltmp[:cnt])
    Ls = np.empty(cnt, U.dtype)
    Rs = np.empty(cnt, U.dtype)
    for k in range(cnt):
        idx = order[k]
        Ls[k] = Ltmp[idx]
        Rs[k] = Rtmp[idx]
    Ls_merged, Rs_merged = merge_sorted_intervals(Ls, Rs)

    return Ls_merged, Rs_merged



