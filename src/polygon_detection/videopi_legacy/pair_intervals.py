import numpy as np
import numba as nb

from .fill_intervals import fill_intervals_random_anchor
from .interval_helpers import clip_merged_to_box, clip_merged_to_left, clip_merged_to_right

@nb.njit(inline="always")
def _clip_for_anchor(U, V, t, h, eps=1e-9):
    """Clip merged coverage to the ray(s) consistent with anchor position t.

    If the anchor t lies inside the segment (-h, h), keep coverage as-is.
    Otherwise, keep only the half-line starting from t toward the segment:
      - t < -h → keep [t, +inf) (left of segment)
      - t >  h → keep (-inf, t] (right of segment)

    Args:
        U, V: Merged coverage arrays (same length), with [U[k], V[k]] segments.
        t: Anchor parameter along the reference axis (intersection on this line).
        h: Half-length of the reference segment.
        eps: Tolerance for emptiness.

    Returns:
        (U_clip, V_clip): clipped merged coverage.
    """
    # clip merged intervals to the ray starting at t, going outward
    if -h < t < h:
        # intersection inside the segment: keep as-is
        return U, V
    elif t < -h:
        # intersection to the LEFT of the segment: keep [t, +inf)
        return clip_merged_to_left(U, V, t, eps)
    else:
        # intersection to the RIGHT of the segment: keep (-inf, t]
        return clip_merged_to_right(U, V, t, eps)
    
@nb.njit(inline="always")
def _clip_for_viable_regions(L, R, t, h, max_side_len, min_side_len, eps=1e-9):
    """Restrict feasible X2 intervals around anchor t to respect side length bounds.

    If t is inside (-h, h), allow both boxes: [t-Lmax, t-Lmin] and [t+Lmin, t+Lmax].
    If t is left of segment, allow only the right box; if right of segment, only left box.
    When single-sided, the box is clipped to include the segment range itself.

    Args:
        L, R: Viable intervals (union) from H-based construction.
        t: Anchor parameter (intersection X1).
        h: Half-length of the reference segment.
        max_side_len, min_side_len: Length bounds for the second side.
        eps: Tolerance for clipping.

    Returns:
        (Lc, Rc): intervals intersected with appropriate box(es).
    """

    use_left = False
    use_right = False
    if (-h < t) and (t < h):
        use_left = True
        use_right = True
    elif t < -h:
        use_right = True
    else:  # t > h
        use_left = True

    if use_left and use_right:
        left_a = t - max_side_len
        left_b = t - min_side_len
        right_a = t + min_side_len
        right_b = t + max_side_len

        L1, R1 = clip_merged_to_box(L, R, left_a, left_b, eps)
        L2, R2 = clip_merged_to_box(L, R, right_a, right_b, eps)

        n1 = L1.size
        n2 = L2.size
        if n1 == 0 and n2 == 0:
            return L1, R1  # both empty, return empty pair
        elif n1 == 0:
            return L2, R2
        elif n2 == 0:
            return L1, R1

        # Concatenate (left box then right box). They are disjoint by construction.
        Lc = np.empty(n1 + n2, L.dtype)
        Rc = np.empty(n1 + n2, R.dtype)
        for i in range(n1):
            Lc[i] = L1[i]
            Rc[i] = R1[i]
        for i in range(n2):
            Lc[n1+i] = L2[i]
            Rc[n1+i] = R2[i]

        return Lc, Rc
    elif use_left:
        left_a = t - max_side_len
        left_b = t - min_side_len
        # make sure the segment is included in the region for the second intersection
        left_b = min(left_b, h)
        return clip_merged_to_box(L, R, left_a, left_b, eps)
    else:
        right_a = t + min_side_len
        right_b = t + max_side_len
        # make sure the segment is included in the region for the second intersection
        right_a = max(right_a, -h)
        return clip_merged_to_box(L, R, right_a, right_b, eps)


@nb.njit(inline="always")
def _nan4(dtype):
    """Return a 4-vector of NaNs with the given dtype (utility)."""
    out = np.empty(4, dtype)
    out[0] = np.nan
    out[1] = np.nan
    out[2] = np.nan
    out[3] = np.nan
    return out


@nb.njit(inline="always")
def _intervals_for_segment(U: np.ndarray, V: np.ndarray,
                           Xt: float, h: float, alpha: float,
                           max_side_len: float, min_side_len: float,
                           eps: float = 1e-9,
                           #    verbose: bool = False
                           ):
    """Compute feasible X2-intervals on a single segment anchored at Xt.

    Steps:
      1) Clip merged coverage to the ray(s) compatible with Xt.
      2) Build viable intervals from tilted potential (fill_intervals_random_anchor).
      3) Restrict to side-length boxes around Xt.
      4) Extract closest/farthest boundaries on both sides (limits vector).

    Args:
        U, V: Merged coverage along the segment's axis.
        Xt: Anchor parameter (intersection along the segment).
        h: Half-length of the segment.
        alpha: Fill threshold in [0,1].
        max_side_len, min_side_len: Side length bounds.
        eps: Tolerance for clipping.

    Returns:
        (Lc, Rc, T_lim):
          Lc, Rc: Feasible intervals after clipping.
          T_lim: [t_max_L, t_min_L, t_min_R, t_max_R] around Xt (NaN if missing).
    """
    U2, V2 = _clip_for_anchor(U, V, Xt, h, eps)
    if U2.size == 0:
        out = np.empty(4, U.dtype)
        out[:] = np.nan
        return U2, V2, out

    cap = 2 * U2.size * (U2.size + 2)
    Ltmp = np.empty(cap, U2.dtype)
    Rtmp = np.empty(cap, U2.dtype)
    cnt = fill_intervals_random_anchor(
        U2, V2, alpha, Xt, Ltmp, Rtmp, 0)

    if cnt == 0:
        return U2[:0], V2[:0], _nan4(U.dtype)

    Lc, Rc = _clip_for_viable_regions(
        Ltmp[:cnt], Rtmp[:cnt], Xt, h, max_side_len, min_side_len, eps)

    if Lc.size == 0:
        return Lc[:0], Rc[:0], _nan4(U.dtype)

    # 5) compute limits around Xt
    # Use ±inf sentinels to avoid nan comparisons; convert to nan at the end.
    left_closest = -np.inf  # max r' < 0 (closest to 0 from the left)
    left_farthest = np.inf  # min l' < 0 (most negative)
    right_closest = np.inf  # min l' > 0 (closest to 0 from the right)
    right_farthest = -np.inf  # max r' > 0 (most positive)

    for k in range(Lc.size):
        l_rel = Lc[k] - Xt
        r_rel = Rc[k] - Xt

        # entirely left of Xt
        if r_rel <= -eps:
            if r_rel > left_closest:
                # closer (less negative) boundary on the left
                left_closest = r_rel
            if l_rel < left_farthest:
                left_farthest = l_rel     # farthest negative boundary

        # entirely right of Xt
        elif l_rel >= eps:
            if l_rel < right_closest:
                # closer (smallest positive) boundary on the right
                right_closest = l_rel
            if r_rel > right_farthest:
                right_farthest = r_rel    # farthest positive boundary

        # intervals that straddle/touch Xt (~0) should not appear after your
        # viable-region clipping; if they do (numerics), they are ignored here.

    # map sentinels to NaN and shift back to absolute t
    t_min_L = np.nan if left_closest == -np.inf else Xt + left_closest
    t_max_L = np.nan if left_farthest == np.inf else Xt + left_farthest
    t_min_R = np.nan if right_closest == np.inf else Xt + right_closest
    t_max_R = np.nan if right_farthest == -np.inf else Xt + right_farthest

    out = np.empty(4, Lc.dtype)
    out[0] = t_max_L
    out[1] = t_min_L
    out[2] = t_min_R
    out[3] = t_max_R
    return Lc, Rc, out


@nb.njit(parallel=True, cache=True, fastmath=False)
def build_intersection_intervals(pairs_i: np.ndarray,
                                 pairs_j: np.ndarray,
                                 Xti: np.ndarray,
                                 Xtj: np.ndarray,
                                 lens: np.ndarray,
                                 U_cov: np.ndarray, V_cov: np.ndarray,
                                 cov_offsets: np.ndarray,
                                 alpha: float,
                                 max_side_len: float,
                                 min_side_len: float,
                                 eps: float = 1e-9,
                                 ):
    """Build feasible X2-intervals for both lines of each accepted pair.

    For each pair k with intersection parameters Xti[k], Xtj[k], compute viable
    intervals on line i anchored at Xti[k] and on line j anchored at Xtj[k],
    using coverage U_cov/V_cov and length bounds. Also produce limits vectors
    T_lims_* per pair that summarize the nearest/farthest boundaries around Xt.

    Args:
        pairs_i, pairs_j: (M,) arrays of pair indices.
        Xti, Xtj: (M,) anchor parameters per pair along lines i and j.
        lens: (N,) lengths of segments (for half-lengths).
        U_cov, V_cov: Merged coverage arrays per line (flattened by CSR).
        cov_offsets: (N+1,) offsets into U_cov/V_cov per line.
        alpha: Fill threshold in [0,1].
        max_side_len, min_side_len: Side length bounds.
        eps: Tolerance for clipping.

    Returns:
        (Li_all, Ri_all, offs_i, Lj_all, Rj_all, offs_j, T_lims_i, T_lims_j, keep_mask)
        where *_all are flattened intervals in CSR layout, offs_* are offsets, and
        keep_mask flags pairs with any viable side on both lines.
    """
    M = pairs_i.size

    # ---------- PASS 1: count ----------
    cnt_i = np.zeros(M, np.int32)
    cnt_j = np.zeros(M, np.int32)

    # [t_max_L, t_min_L, t_max_R, t_min_R]
    T_lims_i = np.empty((M, 4), np.float64)
    T_lims_j = np.empty((M, 4), np.float64)
    keep_mask = np.zeros(M, np.uint8)

    for k in nb.prange(M):
        i = pairs_i[k]
        j = pairs_j[k]

        h_i = 0.5*float(lens[i])
        h_j = 0.5*float(lens[j])

        # line i
        Ui = U_cov[cov_offsets[i]:cov_offsets[i+1]]
        Vi = V_cov[cov_offsets[i]:cov_offsets[i+1]]

        Li, Ri, T_lim_i = _intervals_for_segment(
            Ui, Vi, Xti[k], h_i, alpha, max_side_len, min_side_len, eps)

        T_lims_i[k] = T_lim_i

        # line j
        Uj = U_cov[cov_offsets[j]:cov_offsets[j+1]]
        Vj = V_cov[cov_offsets[j]:cov_offsets[j+1]]

        Lj, Rj, T_lim_j = _intervals_for_segment(
            Uj, Vj, Xtj[k], h_j, alpha, max_side_len, min_side_len, eps)

        T_lims_j[k] = T_lim_j

        # side existence using our convention:
        # left side exists if both t_max_L and t_min_L are finite
        # right side exists if both t_min_R and t_max_R are finite
        i_has_L = (np.isfinite(T_lim_i[0]) and np.isfinite(T_lim_i[1]))
        i_has_R = (np.isfinite(T_lim_i[2]) and np.isfinite(T_lim_i[3]))
        j_has_L = (np.isfinite(T_lim_j[0]) and np.isfinite(T_lim_j[1]))
        j_has_R = (np.isfinite(T_lim_j[2]) and np.isfinite(T_lim_j[3]))

        if (i_has_L or i_has_R) and (j_has_L or j_has_R):
            keep_mask[k] = 1
            cnt_i[k] = Li.size
            cnt_j[k] = Lj.size
        else:
            keep_mask[k] = 0
            cnt_i[k] = 0
            cnt_j[k] = 0

    # build offsets
    offs_i = np.empty(M+1, np.int32)
    offs_i[0] = 0
    offs_j = np.empty(M+1, np.int32)
    offs_j[0] = 0
    for k in range(M):
        offs_i[k+1] = offs_i[k] + cnt_i[k]
        offs_j[k+1] = offs_j[k] + cnt_j[k]

    L_i_all = np.empty(offs_i[-1], np.float64)
    R_i_all = np.empty(offs_i[-1], np.float64)
    L_j_all = np.empty(offs_j[-1], np.float64)
    R_j_all = np.empty(offs_j[-1], np.float64)

    # ---------- PASS 2: fill ----------
    for k in nb.prange(M):
        if keep_mask[k] == 0:
            continue

        i = pairs_i[k]
        j = pairs_j[k]

        # line i
        Ui = U_cov[cov_offsets[i]:cov_offsets[i+1]]
        Vi = V_cov[cov_offsets[i]:cov_offsets[i+1]]

        Li, Ri, T_lim_i = _intervals_for_segment(
            Ui, Vi, Xti[k], 0.5*float(lens[i]), alpha, max_side_len, min_side_len, eps)
        base = offs_i[k]
        for t in range(Li.size):
            L_i_all[base + t] = Li[t]
            R_i_all[base + t] = Ri[t]

        # line j
        Uj = U_cov[cov_offsets[j]:cov_offsets[j+1]]
        Vj = V_cov[cov_offsets[j]:cov_offsets[j+1]]
        Lj, Rj, T_lim_j = _intervals_for_segment(
            Uj, Vj, Xtj[k], 0.5*float(lens[j]), alpha, max_side_len, min_side_len, eps)
        base = offs_j[k]
        for t in range(Lj.size):
            L_j_all[base + t] = Lj[t]
            R_j_all[base + t] = Rj[t]

    return L_i_all, R_i_all, offs_i, L_j_all, R_j_all, offs_j, T_lims_i, T_lims_j, keep_mask


def compact_intersection_csr(
    keep_mask: np.ndarray,
    pairs_i: np.ndarray, pairs_j: np.ndarray,
    X: np.ndarray, Xti: np.ndarray, Xtj: np.ndarray,
    offs_i: np.ndarray, L_i_all: np.ndarray, R_i_all: np.ndarray,
    offs_j: np.ndarray, L_j_all: np.ndarray, R_j_all: np.ndarray,
    T_lims_i: np.ndarray, T_lims_j: np.ndarray,
):
    """Compact pair-wise and CSR data to only kept pairs (keep_mask == 1).

    Args:
        keep_mask: (M,) uint8 flags for pairs to keep.
        pairs_i, pairs_j: (M,) pair indices.
        X, Xti, Xtj: per-pair intersection geometry.
        offs_i, L_i_all, R_i_all: CSR i-side intervals and offsets.
        offs_j, L_j_all, R_j_all: CSR j-side intervals and offsets.
        T_lims_i, T_lims_j: Per-pair limits vectors.

    Returns:
        Tuple of compacted arrays matching inputs, with only kept rows retained.
    """
    # indices to keep, in original order
    sel = np.nonzero(keep_mask.astype(bool))[0]
    new_M = sel.size

    # ---- compact pairs & per-pair data ----
    pairs_i_new = pairs_i[sel]
    pairs_j_new = pairs_j[sel]
    X_new = X[sel]
    Xti_new = Xti[sel]
    Xtj_new = Xtj[sel]
    T_lims_i_new = T_lims_i[sel]
    T_lims_j_new = T_lims_j[sel]

    # ---- compact CSR for i-side ----
    counts_i = np.empty(new_M, dtype=np.int32)
    for idx, p in enumerate(sel):
        counts_i[idx] = offs_i[p+1] - offs_i[p]

    offs_i_new = np.empty(new_M+1, dtype=np.int32)
    offs_i_new[0] = 0
    for idx in range(new_M):
        offs_i_new[idx+1] = offs_i_new[idx] + counts_i[idx]

    L_i_new = np.empty(offs_i_new[-1], dtype=L_i_all.dtype)
    R_i_new = np.empty(offs_i_new[-1], dtype=R_i_all.dtype)

    write = 0
    for p in sel:
        a = offs_i[p]
        b = offs_i[p+1]
        n = b - a
        if n > 0:
            L_i_new[write:write+n] = L_i_all[a:b]
            R_i_new[write:write+n] = R_i_all[a:b]
            write += n

    # ---- compact CSR for j-side ----
    counts_j = np.empty(new_M, dtype=np.int32)
    for idx, p in enumerate(sel):
        counts_j[idx] = offs_j[p+1] - offs_j[p]

    offs_j_new = np.empty(new_M+1, dtype=np.int32)
    offs_j_new[0] = 0
    for idx in range(new_M):
        offs_j_new[idx+1] = offs_j_new[idx] + counts_j[idx]

    L_j_new = np.empty(offs_j_new[-1], dtype=L_j_all.dtype)
    R_j_new = np.empty(offs_j_new[-1], dtype=R_j_all.dtype)

    write = 0
    for p in sel:
        a = offs_j[p]
        b = offs_j[p+1]
        n = b - a
        if n > 0:
            L_j_new[write:write+n] = L_j_all[a:b]
            R_j_new[write:write+n] = R_j_all[a:b]
            write += n

    return (pairs_i_new, pairs_j_new,
            X_new, Xti_new, Xtj_new,
            L_i_new, R_i_new, offs_i_new,
            L_j_new, R_j_new, offs_j_new,
            T_lims_i_new, T_lims_j_new)
