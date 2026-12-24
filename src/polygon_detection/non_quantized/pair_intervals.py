import numpy as np
import numba as nb

from .fill_intervals import fill_intervals_random_anchor
from .interval_helpers import clip_merged_to_box, clip_merged_to_left, clip_merged_to_right


@nb.njit(cache=True, inline="always")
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


@nb.njit(cache=True, inline="always")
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


@nb.njit(cache=True, inline="always")
def _nan4(dtype):
    """Return a 4-vector of NaNs with the given dtype (utility)."""
    out = np.empty(4, dtype)
    out[0] = np.nan
    out[1] = np.nan
    out[2] = np.nan
    out[3] = np.nan
    return out


@nb.njit(cache=True, inline="always")
def _intervals_for_segment(U: np.ndarray, V: np.ndarray,
                           Xt: float, h: float, alpha: float,
                           max_side_len: float, min_side_len: float,
                           eps: float = 1e-9,
                           ):
    """Compute feasible X2-intervals on a single segment anchored at Xt.

    Steps:
      1) Clip merged coverage to the ray(s) compatible with Xt.
      2) Build viable intervals from tilted potential (fill_intervals_random_anchor).
      3) Restrict to side-length boxes around Xt.

    Args:
        U, V: Merged coverage along the segment's axis.
        Xt: Anchor parameter (intersection along the segment).
        h: Half-length of the segment.
        alpha: Fill threshold in [0,1].
        max_side_len, min_side_len: Side length bounds.
        eps: Tolerance for clipping.

    Returns:
        (Lc, Rc): Feasible intervals after clipping.
    """
    U2, V2 = _clip_for_anchor(U, V, Xt, h, eps)
    if U2.size == 0:
        return U2, V2

    cap = 2 * U2.size * (U2.size + 2)
    Ltmp = np.empty(cap, U2.dtype)
    Rtmp = np.empty(cap, U2.dtype)
    cnt = fill_intervals_random_anchor(
        U2, V2, alpha, Xt, Ltmp, Rtmp, 0)

    if cnt == 0:
        return U2[:0], V2[:0]

    Lc, Rc = _clip_for_viable_regions(
        Ltmp[:cnt], Rtmp[:cnt], Xt, h, max_side_len, min_side_len, eps)

    return Lc, Rc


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
        (Li_all, Ri_all, offs_i, Lj_all, Rj_all, offs_j)
        where *_all are flattened intervals in CSR layout, offs_* are offsets, and
        keep_mask flags pairs with any viable side on both lines.
    """
    M = pairs_i.size

    # ---------- PASS 1: count ----------
    cnt_i = np.zeros(M, np.int32)
    cnt_j = np.zeros(M, np.int32)

    for k in nb.prange(M):
        i = pairs_i[k]
        j = pairs_j[k]

        h_i = 0.5*float(lens[i])
        h_j = 0.5*float(lens[j])

        # line i
        Ui = U_cov[cov_offsets[i]:cov_offsets[i+1]]
        Vi = V_cov[cov_offsets[i]:cov_offsets[i+1]]

        Li, Ri = _intervals_for_segment(
            Ui, Vi, Xti[k], h_i, alpha, max_side_len, min_side_len, eps)

        # line j
        Uj = U_cov[cov_offsets[j]:cov_offsets[j+1]]
        Vj = V_cov[cov_offsets[j]:cov_offsets[j+1]]

        Lj, Rj = _intervals_for_segment(
            Uj, Vj, Xtj[k], h_j, alpha, max_side_len, min_side_len, eps)
        cnt_i[k] = Li.size
        cnt_j[k] = Lj.size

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

        i = pairs_i[k]
        j = pairs_j[k]

        # line i
        Ui = U_cov[cov_offsets[i]:cov_offsets[i+1]]
        Vi = V_cov[cov_offsets[i]:cov_offsets[i+1]]

        Li, Ri = _intervals_for_segment(
            Ui, Vi, Xti[k], 0.5*float(lens[i]), alpha, max_side_len, min_side_len, eps)
        base = offs_i[k]
        for t in range(Li.size):
            L_i_all[base + t] = Li[t]
            R_i_all[base + t] = Ri[t]

        # line j
        Uj = U_cov[cov_offsets[j]:cov_offsets[j+1]]
        Vj = V_cov[cov_offsets[j]:cov_offsets[j+1]]
        Lj, Rj = _intervals_for_segment(
            Uj, Vj, Xtj[k], 0.5*float(lens[j]), alpha, max_side_len, min_side_len, eps)
        base = offs_j[k]
        for t in range(Lj.size):
            L_j_all[base + t] = Lj[t]
            R_j_all[base + t] = Rj[t]

    return L_i_all, R_i_all, offs_i, L_j_all, R_j_all, offs_j
