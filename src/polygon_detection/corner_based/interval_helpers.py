"""Interval helpers: clipping, merging, and membership checks (Numba-jitted).

Usage and optimization map:
- clip_merge_sorted_intervals: used in segment interval builders to clip+merge viable
    ranges against side windows; optimized for sorted interval streams and low allocs.
- insert_pair_sorted: used by simple interval builder for in-place sorted insertion;
    optimized for small per-line candidate buffers.
- merge_sorted_intervals: used by simple and variable-orientation builders and viable
    region post-processing; optimized for already-sorted input.
- insert_triplet_sorted: used by variable/multiple orientation builders where each
    interval carries a flag; optimized for in-place stable insertion.
- merge_sorted_intervals_with_flag: used in variable/multiple orientation builders to
    retain main-segment ownership through merges.
- clip_merged_intervals/clip_merged_to_*: used by pair_intervals for second-stage
    clipping to directional boxes/rays.
- _t_in_intervals: binary membership primitive for sorted disjoint intervals.
- intersect_interval_sets: tiny scalar intersection primitive for up-to-two interval
    sets; used by segment orientation admissibility checks.
"""
import numpy as np
import numba as nb


@nb.njit(cache=True, inline="always")
def intersect_interval_sets(
        cnt_a,
        s_a1,
        e_a1,
        s_a2,
        e_a2,
        cnt_b,
        s_b1,
        e_b1,
        s_b2,
        e_b2,
):
    """Intersect two sets of at most two sorted intervals each.

    This scalar form avoids temporary array allocation in tight Numba loops.
    """
    out_count = 0
    o1_s, o1_e = 0.0, 0.0
    o2_s, o2_e = 0.0, 0.0

    for i in range(cnt_a):
        if i == 0:
            cur_a_s, cur_a_e = s_a1, e_a1
        else:
            cur_a_s, cur_a_e = s_a2, e_a2

        for j in range(cnt_b):
            if j == 0:
                cur_b_s, cur_b_e = s_b1, e_b1
            else:
                cur_b_s, cur_b_e = s_b2, e_b2

            inter_s = max(cur_a_s, cur_b_s)
            inter_e = min(cur_a_e, cur_b_e)

            if inter_s < inter_e:
                if out_count == 0:
                    o1_s, o1_e = inter_s, inter_e
                    out_count = 1
                elif out_count == 1:
                    if abs(inter_s - o1_e) <= 1e-9:
                        o1_e = inter_e
                    else:
                        o2_s, o2_e = inter_s, inter_e
                        out_count = 2

    return out_count, o1_s, o1_e, o2_s, o2_e


@nb.njit(cache=True, fastmath=True)
def clip_merge_sorted_intervals(L: np.ndarray, R: np.ndarray,
                                x_min: float, x_max: float,
                                eps: float = 1e-9):
    """Clip and merge sorted intervals to a bounding window.

    Args:
        L: Array of left endpoints (ascending; length n).
        R: Array of right endpoints (same length; may contain inverted pairs).
        x_min: Left bound of clipping window.
        x_max: Right bound of clipping window.
        eps: Tolerance for touching/emptiness checks.

    Returns:
        Tuple (Lm, Rm): merged, clipped interval arrays (trimmed views).
    """
    n = L.size
    if n == 0:
        return L, R
    if x_min > x_max:
        t = x_min
        x_min = x_max
        x_max = t
    Lm = np.empty(n, L.dtype)
    Rm = np.empty(n, R.dtype)
    cnt = 0
    cur_set = False
    curL = 0.0
    curR = 0.0
    for i in range(n):
        l = L[i]
        r = R[i]
        if r < l:
            t = l
            l = r
            r = t
        if r <= x_min + eps or l >= x_max - eps:
            continue
        if l < x_min:
            l = x_min
        if r > x_max:
            r = x_max
        if r <= l + eps:
            continue
        if not cur_set:
            curL = l
            curR = r
            cur_set = True
        else:
            if l <= curR + eps:
                if r > curR:
                    curR = r
            else:
                Lm[cnt] = curL
                Rm[cnt] = curR
                cnt += 1
                curL = l
                curR = r
    if cur_set:
        Lm[cnt] = curL
        Rm[cnt] = curR
        cnt += 1
    return Lm[:cnt], Rm[:cnt]


@nb.njit(cache=True, fastmath=True)
def insert_pair_sorted(L: np.ndarray, R: np.ndarray, size: int,
                       l: float, r: float) -> int:
    """Insert [l, r] into sorted L/R arrays in-place.

    Args:
        L: Array of left endpoints (capacity >= size+1), ascending in first `size` slots.
        R: Array of right endpoints (capacity >= size+1), paired with L.
        size: Current number of valid intervals.
        l: Proposed left endpoint.
        r: Proposed right endpoint (may be < l; function will swap).

    Returns:
        New size after insertion.
    """
    if r < l:
        t = l
        l = r
        r = t
    j = size - 1
    while j >= 0 and L[j] > l:
        L[j+1] = L[j]
        R[j+1] = R[j]
        j -= 1
    L[j+1] = l
    R[j+1] = r
    return size + 1


@nb.njit(cache=True, fastmath=True)
def merge_sorted_intervals(Ls: np.ndarray, Rs: np.ndarray, eps: float = 1e-9):
    """
    Merge touching/overlapping intervals assuming Ls are already sorted ascending.
    Two intervals [a,b], [c,d] merge if c <= b + eps.

    Args:
        Ls: Sorted left endpoints (length n).
        Rs: Right endpoints (length n).
        eps: Tolerance for touching.

    Returns:
        (Lm, Rm): merged arrays (trimmed views), preserving order.
    """
    n = Ls.size
    if n == 0:
        return Ls, Rs

    Lm = np.empty(n, Ls.dtype)
    Rm = np.empty(n, Rs.dtype)
    cnt = 0

    curL = Ls[0]
    curR = Rs[0]
    if curR < curL:  # be robust to inverted pairs
        tmp = curL
        curL = curR
        curR = tmp

    for i in range(1, n):
        l = Ls[i]
        r = Rs[i]
        if r < l:  # robustify
            tmp = l
            l = r
            r = tmp

        if l <= curR + eps:           # overlap/touch
            if r > curR:
                curR = r
        else:                          # flush and start new
            Lm[cnt] = curL
            Rm[cnt] = curR
            cnt += 1
            curL = l
            curR = r

    Lm[cnt] = curL
    Rm[cnt] = curR
    cnt += 1
    return Lm[:cnt], Rm[:cnt]


@nb.njit(cache=True, fastmath=True)
def merge_sorted_intervals_global(
    raw_u: np.ndarray,
    raw_v: np.ndarray,
    order: np.ndarray,
    out_u: np.ndarray,
    out_v: np.ndarray,
    offset: int
) -> int:
    """
    Merges overlapping intervals in-place directly into global pre-allocated 
    output arrays (out_u, out_v) using a provided sorting index (order).
    Returns the number of merged intervals written.
    """
    n = order.size
    if n == 0:
        return 0

    # Grab the first interval using the sorted index
    first_idx = order[0]
    cur_u = raw_u[first_idx]
    cur_v = raw_v[first_idx]

    merged_cnt = 0

    for i in range(1, n):
        idx = order[i]
        next_u = raw_u[idx]
        next_v = raw_v[idx]

        # Check for overlap (with a tiny float tolerance)
        if next_u <= cur_v + 1e-9:
            # Extend current interval if needed
            if next_v > cur_v:
                cur_v = next_v
        else:
            # No overlap: write current interval to global array and reset
            write_idx = offset + merged_cnt
            if write_idx >= out_u.size:
                raise AssertionError("Merged interval output overflow.")
            out_u[write_idx] = cur_u
            out_v[write_idx] = cur_v
            merged_cnt += 1

            cur_u = next_u
            cur_v = next_v

    # Write the final interval lingering in memory
    write_idx = offset + merged_cnt
    if write_idx >= out_u.size:
        raise AssertionError("Merged interval output overflow.")
    out_u[write_idx] = cur_u
    out_v[write_idx] = cur_v
    merged_cnt += 1

    return merged_cnt


@nb.njit(cache=True, fastmath=True)
def insert_triplet_sorted(U, V, F, n, u, v, f):
    """Stable insert (by U) of (u,v,f) into first n slots of U,V,F."""
    k = n
    # shift right while keep ascending U
    while k > 0 and U[k-1] > u:
        U[k] = U[k-1]
        V[k] = V[k-1]
        F[k] = F[k-1]
        k -= 1
    U[k] = u
    V[k] = v
    F[k] = f
    return n + 1


@nb.njit(cache=True, fastmath=True)
def merge_sorted_intervals_with_flag(Ls, Rs, Fs, eps=1e-9):
    """
    Merge sorted intervals and OR-aggregate a per-interval flag.
    Returns (Lm, Rm, main_idx). main_idx is the merged-slot index whose run had Fs>0,
    or -1 if none.
    """
    n = Ls.size
    if n == 0:
        return Ls, Rs, -1

    Lm = np.empty(n, Ls.dtype)
    Rm = np.empty(n, Rs.dtype)
    cnt = 0
    main_idx = -1

    curL = Ls[0]
    curR = Rs[0]
    if curR < curL:
        curL, curR = curR, curL
    curF = Fs[0] != 0

    for i in range(1, n):
        l = Ls[i]
        r = Rs[i]
        if r < l:
            l, r = r, l
        if l <= curR + eps:         # merge
            if r > curR:
                curR = r
            curF = curF or (Fs[i] != 0)
        else:                        # flush
            Lm[cnt] = curL
            Rm[cnt] = curR
            if curF and main_idx == -1:
                main_idx = cnt
            cnt += 1
            curL = l
            curR = r
            curF = (Fs[i] != 0)

    Lm[cnt] = curL
    Rm[cnt] = curR
    if curF and main_idx == -1:
        main_idx = cnt
    cnt += 1
    return Lm[:cnt], Rm[:cnt], main_idx


@nb.njit(cache=True)
def clip_merged_intervals(L: np.ndarray, R: np.ndarray,
                          xmin: float, xmax: float,
                          use_min: bool, use_max: bool,
                          eps: float = 1e-9):
    """
    Clip a sorted, disjoint (merged) list of intervals [L[i], R[i]]
    to [xmin, xmax], where either bound can be disabled to get
    [xmin, +inf) or (-inf, xmax].

    Args:
      L, R     : float arrays of equal length, sorted by L, non-overlapping (merged)
      xmin     : left bound (used only if use_min=True)
      xmax     : right bound (used only if use_max=True)
      use_min  : if True, apply xmin; else treat as -inf
      use_max  : if True, apply xmax; else treat as +inf
      eps      : tolerance for emptiness & touching merges

    Returns:
      (Lc, Rc) : clipped (and re-merged if touching within eps)
    """
    n = L.size
    Lc = np.empty(n, L.dtype)
    Rc = np.empty(n, R.dtype)
    cnt = 0

    for i in range(n):
        a = L[i]
        b = R[i]

        # early rejections thanks to monotonicity
        if use_max and a > xmax + eps:
            break
        if use_min and b < xmin - eps:
            continue

        c = a
        d = b
        if use_min and c < xmin:
            c = xmin
        if use_max and d > xmax:
            d = xmax

        if d > c + eps:
            # optional merge if clipping created a boundary touch
            if cnt > 0 and c <= Rc[cnt-1] + eps:
                if d > Rc[cnt-1]:
                    Rc[cnt-1] = d
            else:
                Lc[cnt] = c
                Rc[cnt] = d
                cnt += 1

    return Lc[:cnt], Rc[:cnt]


@nb.njit(cache=True, fastmath=True)
def _t_in_intervals(L: np.ndarray, R: np.ndarray,
                    a: int, b: int, t: float, eps: float) -> bool:
    """
    Return True iff t ∈ [L[k], R[k]] for some k in [a, b).
    L,R are sorted, disjoint; binary search on L.
    """
    if b <= a:
        return False
    lo = a
    hi = b - 1
    idx = a - 1
    while lo <= hi:
        mid = (lo + hi) // 2
        if L[mid] <= t:
            idx = mid
            lo = mid + 1
        else:
            hi = mid - 1
    if idx >= a:
        return t <= (R[idx] + eps)
    return False


@nb.njit(cache=True)
def clip_merged_to_box(L, R, xmin, xmax, eps=1e-9):
    """Clip merged intervals to [xmin, xmax]."""
    return clip_merged_intervals(L, R, xmin, xmax, True, True, eps)


@nb.njit(cache=True)
def clip_merged_to_left(L, R, xmin, eps=1e-9):     # [xmin, +inf)
    """Clip merged intervals to [xmin, +inf)."""
    return clip_merged_intervals(L, R, xmin, 0.0, True, False, eps)


@nb.njit(cache=True)
def clip_merged_to_right(L, R, xmax, eps=1e-9):    # (-inf, xmax]
    """Clip merged intervals to (-inf, xmax]."""
    return clip_merged_intervals(L, R, 0.0, xmax, False, True, eps)
