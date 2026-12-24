import numpy as np
import numba as nb

from .interval_helpers import _t_in_intervals


@nb.njit(inline="always")
def _blocked_by_support_uv_triu(i, j, t_i, h_i, N,
                                keep, pairs_i, pairs_j,
                                ids_offsets, ids_all, seed_mask,
                                cov_offsets, U_full, V_full, eps=1e-9):
    """Test if pair (i,j) is blocked by a supporting segment of i.

    A supporter s of i is an edge index with seed_mask[e]==True in the CSR row of i.
    If (s,j) is an accepted pair (keep[k_sj]==1) and any coverage interval [u,v] of s
    (projected onto i's axis) contains t_i or lies strictly between t_i and i's nearest edge,
    then (i,j) is considered blocked.

    Args:
        i, j: Indices of the main pair.
        t_i: Intersection parameter along i's axis (relative to i's center and direction).
        h_i: Half-length of segment i.
        N: Total number of segments (for triu indexing bounds).
        keep: uint8 array of length M with acceptance flags for pairs.
        pairs_i, pairs_j: Triangular (upper) pair lists (length M).
        ids_offsets, ids_all: CSR mapping i -> candidate indices s.
        seed_mask: Boolean mask per edge in CSR row of i; True marks supporters.
        cov_offsets: CSR offsets for coverage intervals per i.
        U_full, V_full: Coverage intervals (flattened) for each supporter edge in i's row.
        eps: Tolerance for strict inequalities.

    Returns:
        bool: True if a supporter blocks (i,j), False otherwise.
    """
    r_edge = h_i
    l_edge = -h_i

    row0 = ids_offsets[i]
    row1 = ids_offsets[i+1]
    if t_i >= -h_i + eps and t_i <= h_i - eps:
        return False

    for e in range(row0, row1):
        if not seed_mask[e]:
            continue
        s = ids_all[e]
        if s == i or s == j:
            continue

        # O(1) lookup of (s,j)
        k_sj = triu_index(s, j, N)
        # quick sanity check (cheap and safe)
        a = pairs_i[k_sj]
        b = pairs_j[k_sj]
        if not ((a == s and b == j) or (a == j and b == s)):
            # pairs_i/pairs_j are not canonical triu order; skip here
            # (see note below if this triggers)
            continue

        if keep[k_sj] == 0:
            continue  # (s,j) wasn't accepted, ignore

        u = U_full[e]
        v = V_full[e]
        if v < u:
            tmp = u
            u = v
            v = tmp

        # (2) interval contains t_i
        if (t_i >= u - eps) and (t_i <= v + eps):
            return True

        # (3) interval has a part between t_i and nearest edge of i
        if t_i >= 0.0:
            # right side: interval inside (t_i, +h_i)
            if ((u > r_edge + eps) and (u < t_i - eps)) or ((v > r_edge + eps) and (v < t_i - eps)):
                return True
        else:
            # left side: interval inside (-h_i, t_i)
            if ((u < l_edge + eps) and (u > t_i - eps)) or ((v < l_edge + eps) and (v > t_i - eps)):
                return True
    return False


@nb.njit(inline="always")
def triu_index(a, b, N):
    """Return linear index of unordered pair (a,b) in upper-triangular storage.

    Layout: rows of lengths N-1, N-2, ..., 1 (excluding diagonal), in row-major order.

    Args:
        a, b: Zero-based indices (a != b).
        N: Total number of items.

    Returns:
        int: Position of the pair {a,b} in compact triu array.
    """
    if a > b:
        t = a
        a = b
        b = t
    # k = sum_{r=0}^{a-1} (N-1-r) + (b-a-1)
    return a * (2*N - a - 1) // 2 + (b - a - 1)


@nb.njit(parallel=True, cache=True, fastmath=True)
def intersect_and_filter_pairs(C: np.ndarray, U: np.ndarray, lens: np.ndarray,
                               pairs_i: np.ndarray, pairs_j: np.ndarray,
                               U_all: np.ndarray, V_all: np.ndarray,
                               cov_offsets: np.ndarray,
                               L_all: np.ndarray, R_all: np.ndarray,
                               offsets_intervals: np.ndarray,
                               ids_all: np.ndarray,
                               ids_offsets: np.ndarray,
                               seed_mask: np.ndarray,
                               min_angle_rad: float, max_angle_rad: float,
                               eps_parallel: float = 1e-12,
                               eps_hit: float = 1e-9):
    """Compute pair intersections and filter by angle and coverage membership.

    Steps per pair (i,j):
    - angle gate on |dot(U[i], U[j])| within [cos(max_angle), cos(min_angle)]
    - intersection point X and parameters (ti, tj) along i and j
    - membership: ti in coverage intervals of i, and tj in coverage intervals of j
    - second pass: block (i,j) if a supporter of either side covers ti/tj (mutual exclusion)

    Args:
        C: (N,2) centers of segments.
        U: (N,2) unit direction vectors of segments.
        lens: (N,) lengths of segments.
        pairs_i, pairs_j: (M,) arrays of pair indices (upper-tri listing of unordered pairs).
        U_all, V_all: Flattened coverage intervals per CSR row of i (paired with cov_offsets).
        cov_offsets: (N+1,) CSR offsets into U_all/V_all for each i.
        L_all, R_all: Flattened viable-region intervals per i (paired with offsets_intervals).
        offsets_intervals: (N+1,) CSR offsets into L_all/R_all per i.
        ids_all, ids_offsets: CSR mapping i -> candidate indices and offsets (for supporters).
        seed_mask: Boolean per-edge mask in CSR rows, True for supporter edges.
        min_angle_rad, max_angle_rad: Angle bounds (radians) on adjacent sides.
        eps_parallel: Tolerance to consider lines parallel (skip intersection).
        eps_hit: Tolerance for interval membership tests.

    Returns:
        (keep, X, Xti, Xtj):
          keep: uint8 (M,) acceptance flags for each pair
          X: (M,2) intersection points (undefined for keep==0)
          Xti, Xtj: parameters along i and j (undefined for keep==0)
    """
    N = C.shape[0]
    M = pairs_i.size
    keep = np.zeros(M, np.uint8)
    X = np.empty((M, 2), np.float64)
    Xti = np.empty(M, np.float64)
    Xtj = np.empty(M, np.float64)

    # cosine thresholds (use |dot| to avoid arccos)
    cos_min = np.cos(min_angle_rad)
    cos_max = np.cos(max_angle_rad)
    # valid if cos_max <= |dot| <= cos_min
    # (since cos is decreasing on [0,π], and 0<min<max<π ⇒ cos_min > cos_max if both < π/2)

    for k in nb.prange(M):
        i = int(pairs_i[k])
        j = int(pairs_j[k])

        ui_x = float(U[i, 0])
        ui_y = float(U[i, 1])
        uj_x = float(U[j, 0])
        uj_y = float(U[j, 1])

        # angle gate
        d = ui_x*uj_x + ui_y*uj_y
        ad = d if d >= 0.0 else -d
        if not (ad >= cos_max and ad <= cos_min):
            keep[k] = 0
            continue

        # intersection via cross formulas
        ci_x = float(C[i, 0])
        ci_y = float(C[i, 1])
        cj_x = float(C[j, 0])
        cj_y = float(C[j, 1])

        den = ui_x*uj_y - ui_y*uj_x
        if den > -eps_parallel and den < eps_parallel:
            keep[k] = 0
            continue

        rx = cj_x - ci_x
        ry = cj_y - ci_y

        ti = (rx*uj_y - ry*uj_x) / den
        tj = (rx*ui_y - ry*ui_x) / den

        # membership in coverage intervals (CSR)
        ai = int(offsets_intervals[i])
        bi = int(offsets_intervals[i+1])
        aj = int(offsets_intervals[j])
        bj = int(offsets_intervals[j+1])

        inside_i = _t_in_intervals(L_all, R_all, ai, bi, ti, eps_hit)
        if not inside_i:
            continue

        inside_j = _t_in_intervals(L_all, R_all, aj, bj, tj, eps_hit)
        if not inside_j:
            continue

        # accepted
        px = ci_x + ti*ui_x
        py = ci_y + ti*ui_y
        X[k, 0] = px
        X[k, 1] = py
        Xti[k] = ti
        Xtj[k] = tj
        keep[k] = 1

    keep_prev = keep.copy()
    keep2 = keep.copy()

    for k in nb.prange(M):
        if keep2[k] == 0:
            continue
        i = pairs_i[k]
        j = pairs_j[k]

        h_i = float(lens[i]) * 0.5
        h_j = float(lens[j]) * 0.5

        # block via supporters of i relative to (i,j)
        if _blocked_by_support_uv_triu(i, j, Xti[k], h_i, N,
                                       keep_prev, pairs_i, pairs_j,
                                       ids_offsets, ids_all, seed_mask,
                                       cov_offsets, U_all, V_all):
            keep2[k] = 0
            continue

        # block via supporters of j relative to (j,i)
        if _blocked_by_support_uv_triu(j, i, Xtj[k], h_j, N,
                                       keep_prev, pairs_i, pairs_j,
                                       ids_offsets, ids_all, seed_mask,
                                       cov_offsets, U_all, V_all):
            keep2[k] = 0
    keep = keep2

    return keep, X, Xti, Xtj
