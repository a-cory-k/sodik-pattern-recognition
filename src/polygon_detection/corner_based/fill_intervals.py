
from numba import njit
import numpy as np


@njit(cache=True, fastmath=True)
def fill_intervals_random_anchor(U: np.ndarray, V: np.ndarray,
                                 alpha: float,
                                 anchor: float,
                                 L: np.ndarray, R: np.ndarray,
                                 offset: int,
                                 ):
    """Construct feasible intervals for a general anchor position.

    This generalizes the knot-anchored version by allowing `anchor` to be anywhere
    on the reference axis. We evaluate H(t) at interleaved U/V breakpoints and find
    the index (or segment) that contains the given anchor position. We then set
    c = H(anchor) and find zero-crossings of H - c to the left and right, which bound
    feasible X2 according to the same inequality H(anchor) - H(t) >= 0 (t > anchor)
    and H(t) - H(anchor) >= 0 (t < anchor).

    Args:
        U: float64 array of size m with left endpoints of merged coverage segments (strictly increasing).
        V: float64 array of size m with right endpoints of merged coverage segments (V[k] >= U[k]).
        alpha: Fill threshold in [0, 1].
        anchor: Anchor coordinate t on the reference axis (may lie in a segment or a gap).
        L: Output array for left endpoints of feasible intervals (preallocated).
        R: Output array for right endpoints of feasible intervals (preallocated).
        offset: Starting write index in L and R.

    Returns:
        int: Number of intervals written (i.e., the count of [L[i], R[i]] pairs).

    Notes:
        - If `anchor` lies exactly at a knot, behavior matches the knot-anchored variant.
        - Complexity O(m).
    """
    m = U.size
    if m == 0:
        return 0

    H = np.empty(2*m, U.dtype)

    f = 0.0
    y_pos = None
    c = None

    anchor_at_knot = False

    for i in range(H.size):

        # Inside segment
        if i % 2 == 0:
            t = U[i // 2]
            # y is inside
            if anchor == t:
                anchor_at_knot = True
                c = f - alpha * anchor
                y_pos = i
            elif anchor > t and anchor < V[i // 2]:
                c = (f + (anchor - t)) - alpha * anchor
                y_pos = i
        # Inside whitespace
        else:
            t = V[i // 2]
            f += t - U[i // 2]
            # y is inside this whitespace
            if anchor == t:
                anchor_at_knot = True
                c = f - alpha * anchor
                y_pos = i
            elif anchor > t and (i == H.size - 1 or anchor < U[i // 2 + 1]):
                c = f - alpha * anchor
                y_pos = i

        H[i] = f - alpha * t

    if anchor <= U[0]:
        c = -alpha * anchor
        y_pos = -1
    elif anchor >= V[-1]:
        c = f - alpha * anchor
        y_pos = H.size - 1

    if y_pos is None or c is None:
        # No feasible anchor location was identified
        return 0

    H_norm = H - c

    cnt = 0
    # ---- left ray root: H(x) = -alpha*x  ->  x = -c/alpha
    xL = -c / alpha

    if xL < U[0] and xL <= anchor and y_pos != -1:
        if (cnt % 2) == 0:
            L[offset + (cnt // 2)] = xL
        else:
            R[offset + (cnt // 2)] = xL
        cnt += 1

    i = 0

    while i < H.size - 1:
        # Skip the segment containing y, it's always zero there

        if y_pos == i and anchor_at_knot:
            # include
            if cnt % 2 == 0:
                L[offset + (cnt // 2)] = anchor
            else:
                R[offset + (cnt // 2)] = anchor
            cnt += 1
            i += 1
        elif y_pos == i:
            i += 1
            continue

        if (H_norm[i] <= 0.0 and H_norm[i+1] > 0.0) or (H_norm[i] >= 0.0 and H_norm[i+1] < 0.0):

            # slope is negative and is equal to -alpha
            if (i % 2) == 0:
                # segment [U[k], V[k]]: slope = (1 - alpha)
                s = 1.0 - alpha
                t0 = U[i // 2]
                bp = t0 - (H_norm[i] / s)
            else:
                # gap [V[k], U[k+1]]: slope = -alpha
                s = -alpha
                t0 = V[i // 2]
                bp = t0 - (H_norm[i] / s)

            if cnt % 2 == 0:
                L[offset + cnt // 2] = bp
            else:
                R[offset + cnt // 2] = bp
            cnt += 1
        i += 1

    if anchor_at_knot and y_pos == H.size - 1:
        if cnt % 2 == 0:
            L[offset + (cnt // 2)] = anchor
        else:
            R[offset + (cnt // 2)] = anchor
        cnt += 1

    # ---- right ray root: H(x) = f - alpha*x  ->  x = (f - c)/alpha
    xR = (f - c) / alpha
    if xR > V[-1] and xR >= anchor and y_pos != H.size - 1:
        if (cnt % 2) == 0:
            L[offset + (cnt // 2)] = xR
        else:
            R[offset + (cnt // 2)] = xR
        cnt += 1

    return cnt // 2


@njit(cache=True, fastmath=True)
def _process_windowed_h_segment(tA, tB, HA, HB, min_length, max_length,
                                in_int, cur_L, area, cnt, L, R, offset):
    """
    Evaluates a linear segment of H(t) strictly within [min_length, max_length].
    The true HA and HB are provided, ensuring the potential is uncorrupted.
    """
    if tB <= tA:
        return in_int, cur_L, area, cnt

    t_start = max(tA, min_length)
    t_end = min(tB, max_length)

    if t_start >= t_end:
        return in_int, cur_L, area, cnt

    # Interpolate exact H(t) at the windowed bounds
    s = (HB - HA) / (tB - tA)
    H_start = HA + s * (t_start - tA)
    H_end = HA + s * (t_end - tA)

    if H_start < 0.0 and H_end < 0.0:
        if in_int:
            write_idx = offset + cnt
            if write_idx >= L.size:
                raise AssertionError("LR interval output overflow.")
            L[write_idx] = cur_L
            R[write_idx] = t_start
            if R[write_idx] > L[write_idx] + 1e-9:
                cnt += 1
            in_int = False

    elif H_start >= 0.0 and H_end >= 0.0:
        if not in_int:
            cur_L = t_start
            in_int = True
        area += 0.5 * (H_start + H_end) * (t_end - t_start)

    elif H_start < 0.0 and H_end >= 0.0:
        t_root = t_start - H_start * (t_end - t_start) / (H_end - H_start)
        cur_L = t_root
        in_int = True
        area += 0.5 * H_end * (t_end - t_root)

    elif H_start >= 0.0 and H_end < 0.0:
        t_root = t_start - H_start * (t_end - t_start) / (H_end - H_start)
        # If we enter this branch without an open interval, the interval starts
        # exactly at the clamped window boundary t_start (not at stale cur_L).
        if not in_int:
            cur_L = t_start
            in_int = True
        write_idx = offset + cnt
        if write_idx >= L.size:
            raise AssertionError("LR interval output overflow.")
        L[write_idx] = cur_L
        R[write_idx] = t_root
        if R[write_idx] > L[write_idx] + 1e-9:
            cnt += 1
        in_int = False
        area += 0.5 * H_start * (t_root - t_start)

    return in_int, cur_L, area, cnt


@njit(cache=True, fastmath=True)
def extract_intervals_and_area(U: np.ndarray, V: np.ndarray,
                               alpha: float,
                               min_length: float, max_length: float,
                               L: np.ndarray, R: np.ndarray,
                               offset: int):
    """
    Constructs feasible bounded intervals with anchor at 0.0.
    Tracks global f(t) from 0, but only extracts intervals and area within [min_length, max_length].
    """
    m = U.size
    area = 0.0
    cnt = 0

    if m == 0:
        return cnt, area

    in_int = False
    cur_L = 0.0

    t_prev = 0.0
    f_prev = 0.0

    for i in range(m + 1):
        # 1. GAP EVALUATION
        if i < m:
            tA = t_prev
            tB = U[i]
        else:
            tA = t_prev
            tB = max_length

        HA = f_prev - alpha * tA
        HB = f_prev - alpha * tB

        in_int, cur_L, area, cnt = _process_windowed_h_segment(
            tA, tB, HA, HB, min_length, max_length,
            in_int, cur_L, area, cnt, L, R, offset
        )

        # 2. COVERAGE EVALUATION
        if i < m:
            tA = U[i]
            tB = V[i]
            fB = f_prev + (tB - tA)

            HA = f_prev - alpha * tA
            HB = fB - alpha * tB

            in_int, cur_L, area, cnt = _process_windowed_h_segment(
                tA, tB, HA, HB, min_length, max_length,
                in_int, cur_L, area, cnt, L, R, offset
            )

            t_prev = tB
            f_prev = fB

            if t_prev >= max_length:
                break

    if in_int:
        write_idx = offset + cnt
        if write_idx >= L.size:
            raise AssertionError("LR interval output overflow.")
        L[write_idx] = cur_L
        R[write_idx] = max_length
        if R[write_idx] > L[write_idx] + 1e-9:
            cnt += 1

    area = np.sqrt(area)  # Optional, root of area is better

    return cnt, area


@njit(cache=True, inline="always", fastmath=True)
def _append_or_extend_interval(
    Ltmp: np.ndarray,
    Rtmp: np.ndarray,
    cnt: int,
    l: float,
    r: float,
    eps: float,
) -> int:
    if r <= l + eps:
        return cnt

    if cnt > 0 and l <= Rtmp[cnt - 1] + eps:
        if r > Rtmp[cnt - 1]:
            Rtmp[cnt - 1] = r
    else:
        Ltmp[cnt] = l
        Rtmp[cnt] = r
        cnt += 1

    return cnt


@njit(cache=True, fastmath=True)
def first_intersection_viable_regions_main_segment_bounded(
    U: np.ndarray,
    V: np.ndarray,
    main_segment_idx: int,
    alpha: float,
    bound_pad: float,
):
    """
    Compute viable first-intersection regions using bounded min/max H witnesses.

    Assumes U,V are sorted, disjoint/merged coverage intervals.

    bound_pad = half_width + max_distance

    For main segment [a,b]:

        W = [a - bound_pad, b + bound_pad]

    We return p intervals inside W such that there exists some q inside W and
    [p,q] crosses at least one of the main anchors a or b.

    Conditions:

        p < a:
            q must be >= a
            valid iff H(p) < max H(q), q in W and q >= a

        a < p < b:
            valid iff H(p) > min H(q), q in W and q <= a
                  OR H(p) < max H(q), q in W and q >= b

        p > b:
            q must be <= b
            valid iff H(p) > min H(q), q in W and q <= b

    Returns:
        Ls, Rs arrays of already sorted and coalesced intervals.
    """
    n = U.size

    cap_b = 2 * n + 2
    B = np.empty(cap_b, U.dtype)
    H = np.empty(cap_b, U.dtype)

    cap_out = 4 * (2 * n + 4)
    Ltmp = np.empty(cap_out, U.dtype)
    Rtmp = np.empty(cap_out, U.dtype)

    if n == 0:
        return Ltmp[:0], Rtmp[:0]

    eps = 1e-12

    a = U[main_segment_idx]
    b = V[main_segment_idx]

    wL = a - bound_pad
    wR = b + bound_pad

    if wR <= wL + eps:
        return Ltmp[:0], Rtmp[:0]

    # ------------------------------------------------------------
    # Build sorted breakpoints inside W.
    # Since U,V are sorted/merged, this is already sorted.
    # ------------------------------------------------------------
    nb = 0
    B[nb] = wL
    nb += 1

    for i in range(n):
        ui = U[i]
        vi = V[i]

        if vi <= wL + eps:
            continue

        if ui >= wR - eps:
            break

        if ui > wL + eps and ui < wR - eps:
            B[nb] = ui
            nb += 1

        if vi > wL + eps and vi < wR - eps:
            B[nb] = vi
            nb += 1

    B[nb] = wR
    nb += 1

    if nb < 2:
        return Ltmp[:0], Rtmp[:0]

    # ------------------------------------------------------------
    # Compute H at breakpoints by one ordered sweep.
    #
    # H(x) = covered_length_up_to_x - alpha*x
    # ------------------------------------------------------------
    covered = 0.0
    interval_i = 0

    # Add intervals fully before wL.
    while interval_i < n and V[interval_i] <= wL:
        covered += V[interval_i] - U[interval_i]
        interval_i += 1

    # Add partial coverage if wL lies inside the current interval.
    if interval_i < n:
        if U[interval_i] < wL and wL < V[interval_i]:
            covered += wL - U[interval_i]

    H[0] = covered - alpha * wL

    for j in range(nb - 1):
        x0 = B[j]
        x1 = B[j + 1]

        if x1 <= x0 + eps:
            H[j + 1] = H[j]
            continue

        xm = 0.5 * (x0 + x1)

        while interval_i < n and V[interval_i] <= xm:
            interval_i += 1

        inside = False
        if interval_i < n:
            if U[interval_i] < xm and xm < V[interval_i]:
                inside = True

        if inside:
            slope = 1.0 - alpha
        else:
            slope = -alpha

        H[j + 1] = H[j] + slope * (x1 - x0)

    # ------------------------------------------------------------
    # Compute bounded second-point extrema.
    # ------------------------------------------------------------
    La = np.inf   # min H(q), q <= a
    Lb = np.inf   # min H(q), q <= b
    Ra = -np.inf  # max H(q), q >= a
    Rb = -np.inf  # max H(q), q >= b

    has_La = False
    has_Lb = False
    has_Ra = False
    has_Rb = False

    for i in range(nb):
        x = B[i]
        hx = H[i]

        if x <= a + eps:
            if hx < La:
                La = hx
            has_La = True

        if x <= b + eps:
            if hx < Lb:
                Lb = hx
            has_Lb = True

        if x >= a - eps:
            if hx > Ra:
                Ra = hx
            has_Ra = True

        if x >= b - eps:
            if hx > Rb:
                Rb = hx
            has_Rb = True

    # ------------------------------------------------------------
    # Sweep H pieces and solve threshold inequalities.
    # Since we append left-to-right and combine predicates before append,
    # intervals never overlap. _append_or_extend_interval coalesces adjacency.
    # ------------------------------------------------------------
    cnt = 0
    roots = np.empty(2, U.dtype)

    for j in range(nb - 1):
        x0 = B[j]
        x1 = B[j + 1]

        if x1 <= x0 + eps:
            continue

        h0 = H[j]
        h1 = H[j + 1]
        slope = (h1 - h0) / (x1 - x0)

        xm_piece = 0.5 * (x0 + x1)

        # Because a and b are U/V breakpoints, a piece should not cross them.
        #
        # case_id:
        #   0: p < a
        #   1: a < p < b
        #   2: p > b
        case_id = 1
        if xm_piece < a - eps:
            case_id = 0
        elif xm_piece > b + eps:
            case_id = 2

        nr = 0

        if abs(slope) > eps:
            if case_id == 0:
                # p < a: H(p) < Ra
                if has_Ra:
                    xr = x0 + (Ra - h0) / slope
                    if xr > x0 + eps and xr < x1 - eps:
                        roots[nr] = xr
                        nr += 1

            elif case_id == 1:
                # a < p < b:
                # H(p) > La OR H(p) < Rb
                if has_La:
                    xr = x0 + (La - h0) / slope
                    if xr > x0 + eps and xr < x1 - eps:
                        roots[nr] = xr
                        nr += 1

                if has_Rb:
                    xr = x0 + (Rb - h0) / slope
                    if xr > x0 + eps and xr < x1 - eps:
                        duplicate = False
                        for rr in range(nr):
                            if abs(roots[rr] - xr) <= eps:
                                duplicate = True
                                break

                        if not duplicate:
                            roots[nr] = xr
                            nr += 1

            else:
                # p > b: H(p) > Lb
                if has_Lb:
                    xr = x0 + (Lb - h0) / slope
                    if xr > x0 + eps and xr < x1 - eps:
                        roots[nr] = xr
                        nr += 1

        if nr == 2 and roots[1] < roots[0]:
            tmp = roots[0]
            roots[0] = roots[1]
            roots[1] = tmp

        seg_l = x0

        for r_idx in range(nr + 1):
            if r_idx == nr:
                seg_r = x1
            else:
                seg_r = roots[r_idx]

            if seg_r <= seg_l + eps:
                seg_l = seg_r
                continue

            xm = 0.5 * (seg_l + seg_r)
            hm = h0 + slope * (xm - x0)

            valid = False

            if case_id == 0:
                # p < a:
                # Need H(p) < Ra.
                if has_Ra and hm <= Ra + eps:
                    valid = True

            elif case_id == 1:
                # a < p < b:
                # Need H(p) > La OR H(p) < Rb.
                if has_La and hm >= La - eps:
                    valid = True

                if has_Rb and hm <= Rb + eps:
                    valid = True

            else:
                # p > b:
                # Need H(p) > Lb.
                if has_Lb and hm >= Lb - eps:
                    valid = True

            if valid:
                cnt = _append_or_extend_interval(
                    Ltmp,
                    Rtmp,
                    cnt,
                    seg_l,
                    seg_r,
                    eps,
                )

            seg_l = seg_r

    return Ltmp[:cnt], Rtmp[:cnt]


@njit(cache=True, inline="always", fastmath=True)
def _append_breakpoint_if_inside(
    S: np.ndarray,
    ns: int,
    x: float,
    wL: float,
    wR: float,
    eps: float,
) -> int:
    if x < wL - eps or x > wR + eps:
        return ns

    if x < wL:
        x = wL
    elif x > wR:
        x = wR

    S[ns] = x
    return ns + 1


@njit(cache=True, inline="always", fastmath=True)
def _eval_H_piecewise(
    x: float,
    B: np.ndarray,
    H: np.ndarray,
    nb: int,
) -> float:
    if x <= B[0]:
        return H[0]

    if x >= B[nb - 1]:
        return H[nb - 1]

    lo = 0
    hi = nb - 2

    while lo <= hi:
        mid = (lo + hi) // 2

        if x < B[mid]:
            hi = mid - 1
        elif x > B[mid + 1]:
            lo = mid + 1
        else:
            x0 = B[mid]
            x1 = B[mid + 1]
            h0 = H[mid]
            h1 = H[mid + 1]
            return h0 + (h1 - h0) * (x - x0) / (x1 - x0)

    return H[nb - 1]


@njit(cache=True, inline="always", fastmath=True)
def _eval_env_piecewise(
    y: float,
    E0: np.ndarray,
    E1: np.ndarray,
    Emode: np.ndarray,
    Econst: np.ndarray,
    Ebase_x: np.ndarray,
    Ebase_h: np.ndarray,
    Eslope: np.ndarray,
    ne: int,
) -> float:
    if y <= E0[0]:
        idx = 0
    elif y >= E1[ne - 1]:
        idx = ne - 1
    else:
        lo = 0
        hi = ne - 1
        idx = 0

        while lo <= hi:
            mid = (lo + hi) // 2

            if y < E0[mid]:
                hi = mid - 1
            elif y > E1[mid]:
                lo = mid + 1
            else:
                idx = mid
                break

    # mode 0: constant envelope
    # mode 1: equal to H(y) on this piece
    if Emode[idx] == 0:
        return Econst[idx]

    return Ebase_h[idx] + Eslope[idx] * (y - Ebase_x[idx])


@njit(cache=True, inline="always", fastmath=True)
def _g_right_witness_at_p(
    p: float,
    gate: float,
    min_distance: float,
    wR: float,
    eps: float,
    B: np.ndarray,
    H: np.ndarray,
    nb: int,
    R0: np.ndarray,
    R1: np.ndarray,
    Rmode: np.ndarray,
    Rconst: np.ndarray,
    Rbase_x: np.ndarray,
    Rbase_h: np.ndarray,
    Rslope: np.ndarray,
    nR: int,
):
    """
    Right witness:
        q >= gate
        q >= p + min_distance

    valid iff:
        H(p) < R(max(gate, p + min_distance))

    Returns:
        g = H(p) - R(y)
        active
    """
    y = gate
    pd = p + min_distance

    if pd > y:
        y = pd

    if y > wR + eps:
        return 0.0, False

    if y > wR:
        y = wR

    hp = _eval_H_piecewise(p, B, H, nb)
    ry = _eval_env_piecewise(
        y,
        R0,
        R1,
        Rmode,
        Rconst,
        Rbase_x,
        Rbase_h,
        Rslope,
        nR,
    )

    return hp - ry, True


@njit(cache=True, inline="always", fastmath=True)
def _g_left_witness_at_p(
    p: float,
    gate: float,
    min_distance: float,
    wL: float,
    eps: float,
    B: np.ndarray,
    H: np.ndarray,
    nb: int,
    L0: np.ndarray,
    L1: np.ndarray,
    Lmode: np.ndarray,
    Lconst: np.ndarray,
    Lbase_x: np.ndarray,
    Lbase_h: np.ndarray,
    Lslope: np.ndarray,
    nL: int,
):
    """
    Left witness:
        q <= gate
        q <= p - min_distance

    valid iff:
        H(p) > L(min(gate, p - min_distance))

    Returns:
        g = H(p) - L(y)
        active
    """
    y = gate
    pd = p - min_distance

    if pd < y:
        y = pd

    if y < wL - eps:
        return 0.0, False

    if y < wL:
        y = wL

    hp = _eval_H_piecewise(p, B, H, nb)
    ly = _eval_env_piecewise(
        y,
        L0,
        L1,
        Lmode,
        Lconst,
        Lbase_x,
        Lbase_h,
        Lslope,
        nL,
    )

    return hp - ly, True


@njit(cache=True, fastmath=True)
def first_intersection_viable_regions_main_segment_and_min_dist_bounded(
    U: np.ndarray,
    V: np.ndarray,
    main_segment_idx: int,
    alpha: float,
    bound_pad: float,
    min_distance: float,
    B: np.ndarray,
    H: np.ndarray,
    suffix_max: np.ndarray,
    L0: np.ndarray,
    L1: np.ndarray,
    Lmode: np.ndarray,
    Lconst: np.ndarray,
    Lbase_x: np.ndarray,
    Lbase_h: np.ndarray,
    Lslope: np.ndarray,
    R0: np.ndarray,
    R1: np.ndarray,
    Rmode: np.ndarray,
    Rconst: np.ndarray,
    Rbase_x: np.ndarray,
    Rbase_h: np.ndarray,
    Rslope: np.ndarray,
    S: np.ndarray,
    S_sorted: np.ndarray,
    Sd: np.ndarray,
    roots: np.ndarray,
    Ltmp: np.ndarray,
    Rtmp: np.ndarray,
):
    """
    Compute viable first-intersection regions with:
      - bounded local window
      - pair must cross at least one main anchor a or b
      - second point q must be at least min_distance away from first point p

    Assumes:
        U,V are sorted and merged coverage intervals.

    For main segment [a,b]:

        W = [a - bound_pad, b + bound_pad]

    Rules with min_distance d:

        p < a:
            q must be on/right of a and q >= p+d
            valid iff H(p) < max H(q), q >= max(a, p+d)

        a < p < b:
            left witness:
                q <= a and q <= p-d
                valid iff H(p) > min H(q), q <= min(a, p-d)

            right witness:
                q >= b and q >= p+d
                valid iff H(p) < max H(q), q >= max(b, p+d)

        p > b:
            q must be on/left of b and q <= p-d
            valid iff H(p) > min H(q), q <= min(b, p-d)

    Writes:
        Ltmp/Rtmp[0:return_value] sorted/coalesced viable intervals.

    Returns:
        Number of intervals written.
    """
    n = U.size

    if n == 0:
        return 0

    if main_segment_idx < 0 or main_segment_idx >= n:
        return 0

    eps = 1e-12

    d = min_distance
    if d < 0.0:
        d = 0.0

    a = U[main_segment_idx]
    b = V[main_segment_idx]

    wL = a - bound_pad
    wR = b + bound_pad

    if wR <= wL + eps:
        return 0

    # ------------------------------------------------------------
    # Build sorted H breakpoints inside W.
    # Since U,V are sorted/merged, no sort is needed here.
    # ------------------------------------------------------------
    nb = 0
    B[nb] = wL
    nb += 1

    for i in range(n):
        ui = U[i]
        vi = V[i]

        if vi <= wL + eps:
            continue

        if ui >= wR - eps:
            break

        if ui > wL + eps and ui < wR - eps:
            B[nb] = ui
            nb += 1

        if vi > wL + eps and vi < wR - eps:
            B[nb] = vi
            nb += 1

    B[nb] = wR
    nb += 1

    if nb < 2:
        return 0

    # ------------------------------------------------------------
    # Compute H at B breakpoints by one ordered sweep.
    #
    # H(x) = covered_length_up_to_x - alpha*x
    # ------------------------------------------------------------
    covered = 0.0
    interval_i = 0

    while interval_i < n and V[interval_i] <= wL:
        covered += V[interval_i] - U[interval_i]
        interval_i += 1

    if interval_i < n:
        if U[interval_i] < wL and wL < V[interval_i]:
            covered += wL - U[interval_i]

    H[0] = covered - alpha * wL

    for j in range(nb - 1):
        x0 = B[j]
        x1 = B[j + 1]

        if x1 <= x0 + eps:
            H[j + 1] = H[j]
            continue

        xm = 0.5 * (x0 + x1)

        while interval_i < n and V[interval_i] <= xm:
            interval_i += 1

        inside = False
        if interval_i < n:
            if U[interval_i] < xm and xm < V[interval_i]:
                inside = True

        if inside:
            slope = 1.0 - alpha
        else:
            slope = -alpha

        H[j + 1] = H[j] + slope * (x1 - x0)

    # ------------------------------------------------------------
    # Build prefix-min envelope L(y) = min H(q), q <= y.
    #
    # On each H piece, L(y) is either:
    #   - constant previous minimum
    #   - equal to H(y)
    #   - constant then H(y), split once
    # ------------------------------------------------------------
    nL = 0
    prefix_min = H[0]

    for j in range(nb - 1):
        x0 = B[j]
        x1 = B[j + 1]
        h0 = H[j]
        h1 = H[j + 1]

        if x1 <= x0 + eps:
            continue

        slope = (h1 - h0) / (x1 - x0)

        if slope < -eps:
            if h0 <= prefix_min + eps:
                # L(y) = H(y) on the whole piece.
                L0[nL] = x0
                L1[nL] = x1
                Lmode[nL] = 1
                Lconst[nL] = 0.0
                Lbase_x[nL] = x0
                Lbase_h[nL] = h0
                Lslope[nL] = slope
                nL += 1

            elif h1 >= prefix_min - eps:
                # L(y) = prefix_min on the whole piece.
                L0[nL] = x0
                L1[nL] = x1
                Lmode[nL] = 0
                Lconst[nL] = prefix_min
                Lbase_x[nL] = x0
                Lbase_h[nL] = h0
                Lslope[nL] = slope
                nL += 1

            else:
                # Split where H(y) reaches prefix_min.
                xs = x0 + (prefix_min - h0) / slope

                if xs > x0 + eps:
                    L0[nL] = x0
                    L1[nL] = xs
                    Lmode[nL] = 0
                    Lconst[nL] = prefix_min
                    Lbase_x[nL] = x0
                    Lbase_h[nL] = h0
                    Lslope[nL] = slope
                    nL += 1

                if x1 > xs + eps:
                    L0[nL] = xs
                    L1[nL] = x1
                    Lmode[nL] = 1
                    Lconst[nL] = 0.0
                    Lbase_x[nL] = x0
                    Lbase_h[nL] = h0
                    Lslope[nL] = slope
                    nL += 1

        else:
            # Increasing or flat H piece: prefix minimum is constant.
            L0[nL] = x0
            L1[nL] = x1
            Lmode[nL] = 0
            Lconst[nL] = prefix_min
            Lbase_x[nL] = x0
            Lbase_h[nL] = h0
            Lslope[nL] = slope
            nL += 1

        if h1 < prefix_min:
            prefix_min = h1

    # ------------------------------------------------------------
    # Build suffix-max envelope R(y) = max H(q), q >= y.
    #
    # First compute suffix max over H breakpoints.
    # ------------------------------------------------------------
    suffix_max[nb - 1] = H[nb - 1]

    for j in range(nb - 2, -1, -1):
        if H[j] > suffix_max[j + 1]:
            suffix_max[j] = H[j]
        else:
            suffix_max[j] = suffix_max[j + 1]

    nR = 0

    for j in range(nb - 1):
        x0 = B[j]
        x1 = B[j + 1]
        h0 = H[j]
        h1 = H[j + 1]

        if x1 <= x0 + eps:
            continue

        slope = (h1 - h0) / (x1 - x0)
        future_max = suffix_max[j + 1]

        if slope < -eps:
            if h1 >= future_max - eps:
                # R(y) = H(y) on the whole piece.
                R0[nR] = x0
                R1[nR] = x1
                Rmode[nR] = 1
                Rconst[nR] = 0.0
                Rbase_x[nR] = x0
                Rbase_h[nR] = h0
                Rslope[nR] = slope
                nR += 1

            elif h0 <= future_max + eps:
                # R(y) = future_max on the whole piece.
                R0[nR] = x0
                R1[nR] = x1
                Rmode[nR] = 0
                Rconst[nR] = future_max
                Rbase_x[nR] = x0
                Rbase_h[nR] = h0
                Rslope[nR] = slope
                nR += 1

            else:
                # Split where H(y) reaches future_max.
                xs = x0 + (future_max - h0) / slope

                if xs > x0 + eps:
                    R0[nR] = x0
                    R1[nR] = xs
                    Rmode[nR] = 1
                    Rconst[nR] = 0.0
                    Rbase_x[nR] = x0
                    Rbase_h[nR] = h0
                    Rslope[nR] = slope
                    nR += 1

                if x1 > xs + eps:
                    R0[nR] = xs
                    R1[nR] = x1
                    Rmode[nR] = 0
                    Rconst[nR] = future_max
                    Rbase_x[nR] = x0
                    Rbase_h[nR] = h0
                    Rslope[nR] = slope
                    nR += 1

        else:
            # Increasing or flat H piece: suffix maximum is constant.
            R0[nR] = x0
            R1[nR] = x1
            Rmode[nR] = 0
            Rconst[nR] = future_max
            Rbase_x[nR] = x0
            Rbase_h[nR] = h0
            Rslope[nR] = slope
            nR += 1

    if nL == 0 or nR == 0:
        return 0

    # ------------------------------------------------------------
    # Build p-sweep breakpoints.
    #
    # Need to split by:
    #   - H(p) breakpoints B
    #   - main anchors a,b
    #   - gate switches:
    #       max(a, p+d): p = a-d
    #       max(b, p+d): p = b-d
    #       min(a, p-d): p = a+d
    #       min(b, p-d): p = b+d
    #   - shifted envelope breakpoints:
    #       R(p+d): p = y_break - d
    #       L(p-d): p = y_break + d
    # ------------------------------------------------------------
    ns = 0

    for i in range(nb):
        ns = _append_breakpoint_if_inside(S, ns, B[i], wL, wR, eps)

    ns = _append_breakpoint_if_inside(S, ns, a, wL, wR, eps)
    ns = _append_breakpoint_if_inside(S, ns, b, wL, wR, eps)

    ns = _append_breakpoint_if_inside(S, ns, a - d, wL, wR, eps)
    ns = _append_breakpoint_if_inside(S, ns, b - d, wL, wR, eps)
    ns = _append_breakpoint_if_inside(S, ns, a + d, wL, wR, eps)
    ns = _append_breakpoint_if_inside(S, ns, b + d, wL, wR, eps)

    for i in range(nR):
        ns = _append_breakpoint_if_inside(S, ns, R0[i] - d, wL, wR, eps)
        ns = _append_breakpoint_if_inside(S, ns, R1[i] - d, wL, wR, eps)

    for i in range(nL):
        ns = _append_breakpoint_if_inside(S, ns, L0[i] + d, wL, wR, eps)
        ns = _append_breakpoint_if_inside(S, ns, L1[i] + d, wL, wR, eps)

    if ns < 2:
        return 0

    for i in range(ns):
        S_sorted[i] = S[i]
    S_sorted[:ns].sort()

    nd = 0

    last = S_sorted[0]
    Sd[nd] = last
    nd += 1

    for i in range(1, ns):
        x = S_sorted[i]
        if x > last + eps:
            Sd[nd] = x
            nd += 1
            last = x

    if nd < 2:
        return 0

    # ------------------------------------------------------------
    # Sweep p pieces.
    # On each piece, all relevant expressions are linear.
    # We collect roots of active predicates, split, midpoint-test,
    # and append/extend in order.
    # ------------------------------------------------------------
    cnt = 0

    for j in range(nd - 1):
        p0 = Sd[j]
        p1 = Sd[j + 1]

        if p1 <= p0 + eps:
            continue

        pm_piece = 0.5 * (p0 + p1)

        # case_id:
        #   0: p < a
        #   1: a < p < b
        #   2: p > b
        case_id = 1
        if pm_piece < a - eps:
            case_id = 0
        elif pm_piece > b + eps:
            case_id = 2

        nr = 0

        if case_id == 0:
            # p < a: right witness gated at a.
            g0, ok0 = _g_right_witness_at_p(
                p0, a, d, wR, eps,
                B, H, nb,
                R0, R1, Rmode, Rconst, Rbase_x, Rbase_h, Rslope, nR,
            )
            g1, ok1 = _g_right_witness_at_p(
                p1, a, d, wR, eps,
                B, H, nb,
                R0, R1, Rmode, Rconst, Rbase_x, Rbase_h, Rslope, nR,
            )

            if ok0 and ok1:
                if (g0 < -eps and g1 > eps) or (g0 > eps and g1 < -eps):
                    xr = p0 - g0 * (p1 - p0) / (g1 - g0)
                    if xr > p0 + eps and xr < p1 - eps:
                        roots[nr] = xr
                        nr += 1

        elif case_id == 1:
            # Inside main: left witness gated at a.
            g0, ok0 = _g_left_witness_at_p(
                p0, a, d, wL, eps,
                B, H, nb,
                L0, L1, Lmode, Lconst, Lbase_x, Lbase_h, Lslope, nL,
            )
            g1, ok1 = _g_left_witness_at_p(
                p1, a, d, wL, eps,
                B, H, nb,
                L0, L1, Lmode, Lconst, Lbase_x, Lbase_h, Lslope, nL,
            )

            if ok0 and ok1:
                if (g0 < -eps and g1 > eps) or (g0 > eps and g1 < -eps):
                    xr = p0 - g0 * (p1 - p0) / (g1 - g0)
                    if xr > p0 + eps and xr < p1 - eps:
                        roots[nr] = xr
                        nr += 1

            # Inside main: right witness gated at b.
            g0, ok0 = _g_right_witness_at_p(
                p0, b, d, wR, eps,
                B, H, nb,
                R0, R1, Rmode, Rconst, Rbase_x, Rbase_h, Rslope, nR,
            )
            g1, ok1 = _g_right_witness_at_p(
                p1, b, d, wR, eps,
                B, H, nb,
                R0, R1, Rmode, Rconst, Rbase_x, Rbase_h, Rslope, nR,
            )

            if ok0 and ok1:
                if (g0 < -eps and g1 > eps) or (g0 > eps and g1 < -eps):
                    xr = p0 - g0 * (p1 - p0) / (g1 - g0)
                    if xr > p0 + eps and xr < p1 - eps:
                        duplicate = False
                        for rr in range(nr):
                            if abs(roots[rr] - xr) <= eps:
                                duplicate = True
                                break

                        if not duplicate:
                            roots[nr] = xr
                            nr += 1

        else:
            # p > b: left witness gated at b.
            g0, ok0 = _g_left_witness_at_p(
                p0, b, d, wL, eps,
                B, H, nb,
                L0, L1, Lmode, Lconst, Lbase_x, Lbase_h, Lslope, nL,
            )
            g1, ok1 = _g_left_witness_at_p(
                p1, b, d, wL, eps,
                B, H, nb,
                L0, L1, Lmode, Lconst, Lbase_x, Lbase_h, Lslope, nL,
            )

            if ok0 and ok1:
                if (g0 < -eps and g1 > eps) or (g0 > eps and g1 < -eps):
                    xr = p0 - g0 * (p1 - p0) / (g1 - g0)
                    if xr > p0 + eps and xr < p1 - eps:
                        roots[nr] = xr
                        nr += 1

        if nr == 2 and roots[1] < roots[0]:
            tmp = roots[0]
            roots[0] = roots[1]
            roots[1] = tmp

        seg_l = p0

        for r_idx in range(nr + 1):
            if r_idx == nr:
                seg_r = p1
            else:
                seg_r = roots[r_idx]

            if seg_r <= seg_l + eps:
                seg_l = seg_r
                continue

            pm = 0.5 * (seg_l + seg_r)

            valid = False

            if case_id == 0:
                # p < a:
                # right witness, valid iff H(p) - R(y) <= 0
                g, ok = _g_right_witness_at_p(
                    pm, a, d, wR, eps,
                    B, H, nb,
                    R0, R1, Rmode, Rconst, Rbase_x, Rbase_h, Rslope, nR,
                )

                if ok and g <= eps:
                    valid = True

            elif case_id == 1:
                # Inside main:
                # left witness, valid iff H(p) - L(y) >= 0
                g, ok = _g_left_witness_at_p(
                    pm, a, d, wL, eps,
                    B, H, nb,
                    L0, L1, Lmode, Lconst, Lbase_x, Lbase_h, Lslope, nL,
                )

                if ok and g >= -eps:
                    valid = True

                # right witness, valid iff H(p) - R(y) <= 0
                g, ok = _g_right_witness_at_p(
                    pm, b, d, wR, eps,
                    B, H, nb,
                    R0, R1, Rmode, Rconst, Rbase_x, Rbase_h, Rslope, nR,
                )

                if ok and g <= eps:
                    valid = True

            else:
                # p > b:
                # left witness, valid iff H(p) - L(y) >= 0
                g, ok = _g_left_witness_at_p(
                    pm, b, d, wL, eps,
                    B, H, nb,
                    L0, L1, Lmode, Lconst, Lbase_x, Lbase_h, Lslope, nL,
                )

                if ok and g >= -eps:
                    valid = True

            if valid:
                cnt = _append_or_extend_interval(
                    Ltmp,
                    Rtmp,
                    cnt,
                    seg_l,
                    seg_r,
                    eps,
                )

            seg_l = seg_r

    return cnt


@njit(cache=True, fastmath=True)
def first_intersection_viable_regions_main_segment_and_min_dist_bounded_allocating(
    U: np.ndarray,
    V: np.ndarray,
    main_segment_idx: int,
    alpha: float,
    bound_pad: float,
    min_distance: float,
):
    """
    Compatibility wrapper that allocates scratch internally.

    Hot callers should use first_intersection_viable_regions_main_segment_and_min_dist_bounded
    and pass reusable scratch arrays.
    """
    n = U.size

    cap_b = 2 * n + 2
    cap_env = 4 * n + 8
    cap_s = 20 * n + 64
    cap_out = 4 * cap_s

    B = np.empty(cap_b, U.dtype)
    H = np.empty(cap_b, U.dtype)
    suffix_max = np.empty(cap_b, U.dtype)

    L0 = np.empty(cap_env, U.dtype)
    L1 = np.empty(cap_env, U.dtype)
    Lmode = np.empty(cap_env, np.int64)
    Lconst = np.empty(cap_env, U.dtype)
    Lbase_x = np.empty(cap_env, U.dtype)
    Lbase_h = np.empty(cap_env, U.dtype)
    Lslope = np.empty(cap_env, U.dtype)

    R0 = np.empty(cap_env, U.dtype)
    R1 = np.empty(cap_env, U.dtype)
    Rmode = np.empty(cap_env, np.int64)
    Rconst = np.empty(cap_env, U.dtype)
    Rbase_x = np.empty(cap_env, U.dtype)
    Rbase_h = np.empty(cap_env, U.dtype)
    Rslope = np.empty(cap_env, U.dtype)

    S = np.empty(cap_s, U.dtype)
    S_sorted = np.empty(cap_s, U.dtype)
    Sd = np.empty(cap_s, U.dtype)
    roots = np.empty(2, U.dtype)
    Ltmp = np.empty(cap_out, U.dtype)
    Rtmp = np.empty(cap_out, U.dtype)

    cnt = first_intersection_viable_regions_main_segment_and_min_dist_bounded(
        U,
        V,
        main_segment_idx,
        alpha,
        bound_pad,
        min_distance,
        B,
        H,
        suffix_max,
        L0,
        L1,
        Lmode,
        Lconst,
        Lbase_x,
        Lbase_h,
        Lslope,
        R0,
        R1,
        Rmode,
        Rconst,
        Rbase_x,
        Rbase_h,
        Rslope,
        S,
        S_sorted,
        Sd,
        roots,
        Ltmp,
        Rtmp,
    )

    return Ltmp[:cnt], Rtmp[:cnt]



import numpy as np
from numba import njit


@njit(cache=True)
def _upper_bound(a, x):
    lo = 0
    hi = a.size
    while lo < hi:
        mid = (lo + hi) // 2
        if a[mid] <= x:
            lo = mid + 1
        else:
            hi = mid
    return lo


@njit(cache=True)
def _lower_bound(a, x):
    lo = 0
    hi = a.size
    while lo < hi:
        mid = (lo + hi) // 2
        if a[mid] < x:
            lo = mid + 1
        else:
            hi = mid
    return lo


@njit(cache=True)
def _make_prefix(U, V):
    n = U.size
    pref = np.empty(n + 1, np.float64)
    pref[0] = 0.0

    s = 0.0
    for i in range(n):
        s += V[i] - U[i]
        pref[i + 1] = s

    return pref


@njit(cache=True)
def _h_scalar(x, U, V, prefix, alpha):
    # H(x) = covered_length_up_to_x - alpha*x
    i = _upper_bound(V, x)
    covered = prefix[i]

    if i < U.size:
        if x > U[i]:
            end = x
            if end > V[i]:
                end = V[i]
            if end > U[i]:
                covered += end - U[i]

    return covered - alpha * x


@njit(cache=True)
def _sort_unique_from_vals(vals, n, eps):
    a = vals[:n].copy()
    a.sort()

    if n == 0:
        return a

    out = np.empty(n, np.float64)
    m = 0

    last = a[0]
    out[m] = last
    m += 1

    for i in range(1, n):
        x = a[i]
        if x > last + eps:
            out[m] = x
            m += 1
            last = x

    return out[:m].copy()


@njit(cache=True)
def _build_T(U, V, q, w, eps):
    n = U.size
    vals = np.empty(2 * n + 2, np.float64)

    k = 0
    for i in range(n):
        vals[k] = U[i]
        k += 1
        vals[k] = V[i]
        k += 1

    vals[k] = q
    k += 1
    vals[k] = w
    k += 1

    return _sort_unique_from_vals(vals, k, eps)


@njit(cache=True)
def _eval_H_on_T(T, U, V, prefix, alpha):
    out = np.empty(T.size, np.float64)
    for i in range(T.size):
        out[i] = _h_scalar(T[i], U, V, prefix, alpha)
    return out


@njit(cache=True)
def _build_sparse_minmax(values):
    n = values.size

    logs = np.empty(n + 1, np.int64)
    logs[0] = 0
    if n >= 1:
        logs[1] = 0

    for i in range(2, n + 1):
        logs[i] = logs[i // 2] + 1

    K = logs[n] + 1

    st_min = np.empty((K, n), np.float64)
    st_max = np.empty((K, n), np.float64)

    for i in range(n):
        st_min[0, i] = values[i]
        st_max[0, i] = values[i]

    k = 1
    span = 2

    while k < K:
        half = span // 2
        limit = n - span + 1

        for i in range(limit):
            a = st_min[k - 1, i]
            b = st_min[k - 1, i + half]
            st_min[k, i] = a if a < b else b

            a2 = st_max[k - 1, i]
            b2 = st_max[k - 1, i + half]
            st_max[k, i] = a2 if a2 > b2 else b2

        for i in range(limit, n):
            st_min[k, i] = st_min[k - 1, i]
            st_max[k, i] = st_max[k - 1, i]

        k += 1
        span *= 2

    return logs, st_min, st_max


@njit(cache=True)
def _query_min(logs, st_min, l, r):
    # Half-open [l, r)
    if r <= l:
        return 0.0, False

    k = logs[r - l]
    step = 1 << k

    a = st_min[k, l]
    b = st_min[k, r - step]

    return (a if a < b else b), True


@njit(cache=True)
def _query_max(logs, st_max, l, r):
    # Half-open [l, r)
    if r <= l:
        return 0.0, False

    k = logs[r - l]
    step = 1 << k

    a = st_max[k, l]
    b = st_max[k, r - step]

    return (a if a > b else b), True


@njit(cache=True)
def _append_event(vals, k, x, lo, hi, eps):
    if x >= lo - eps and x <= hi + eps:
        vals[k] = x
        return k + 1
    return k


@njit(cache=True)
def _build_events_left(T, lo, hi, dmin, dmax, w, eps):
    vals = np.empty(2 + 1 + 3 * T.size, np.float64)

    k = 0
    vals[k] = lo
    k += 1
    vals[k] = hi
    k += 1

    # Branch point of B_L(x)=min(w, x-dmin)
    k = _append_event(vals, k, w + dmin, lo, hi, eps)

    for i in range(T.size):
        t = T[i]

        # H(x) breakpoint
        k = _append_event(vals, k, t, lo, hi, eps)

        # A_L(x)=x-dmax hits H breakpoint t
        k = _append_event(vals, k, t + dmax, lo, hi, eps)

        # B_L(x)=x-dmin hits H breakpoint t
        k = _append_event(vals, k, t + dmin, lo, hi, eps)

    return _sort_unique_from_vals(vals, k, eps)


@njit(cache=True)
def _build_events_right(T, lo, hi, dmin, dmax, q, eps):
    vals = np.empty(2 + 1 + 3 * T.size, np.float64)

    k = 0
    vals[k] = lo
    k += 1
    vals[k] = hi
    k += 1

    # Branch point of A_R(x)=max(q, x+dmin)
    k = _append_event(vals, k, q - dmin, lo, hi, eps)

    for i in range(T.size):
        t = T[i]

        # H(x) breakpoint
        k = _append_event(vals, k, t, lo, hi, eps)

        # A_R(x)=x+dmin hits H breakpoint t
        k = _append_event(vals, k, t - dmin, lo, hi, eps)

        # B_R(x)=x+dmax hits H breakpoint t
        k = _append_event(vals, k, t - dmax, lo, hi, eps)

    return _sort_unique_from_vals(vals, k, eps)


@njit(cache=True)
def _raw_add_le_zero(raw_l, raw_r, nr, x0, x1, d0, d1, eps):
    """
    Add interval subset of [x0,x1] where affine d(x) <= 0.
    d0 = d(x0), d1 = d(x1).
    """
    if x1 <= x0 + eps:
        return nr

    if d0 <= eps and d1 <= eps:
        raw_l[nr] = x0
        raw_r[nr] = x1
        return nr + 1

    if d0 > eps and d1 > eps:
        return nr

    den = d1 - d0

    if abs(den) <= eps:
        if d0 <= eps:
            raw_l[nr] = x0
            raw_r[nr] = x1
            return nr + 1
        return nr

    xr = x0 - d0 * (x1 - x0) / den

    if xr < x0:
        xr = x0
    elif xr > x1:
        xr = x1

    if d0 <= eps and d1 > eps:
        if xr > x0 + eps:
            raw_l[nr] = x0
            raw_r[nr] = xr
            nr += 1

    elif d0 > eps and d1 <= eps:
        if x1 > xr + eps:
            raw_l[nr] = xr
            raw_r[nr] = x1
            nr += 1

    return nr


@njit(cache=True)
def _append_or_extend(out_l, out_r, cnt, a, b, eps):
    if b <= a + eps:
        return cnt

    if cnt > 0 and a <= out_r[cnt - 1] + eps:
        if b > out_r[cnt - 1]:
            out_r[cnt - 1] = b
    else:
        out_l[cnt] = a
        out_r[cnt] = b
        cnt += 1

    return cnt


@njit(cache=True)
def _merge_raw_to_out(raw_l, raw_r, nr, out_l, out_r, cnt, eps):
    # Sort up to 3 local candidate intervals by left endpoint.
    for i in range(1, nr):
        l = raw_l[i]
        r = raw_r[i]

        j = i - 1
        while j >= 0 and raw_l[j] > l:
            raw_l[j + 1] = raw_l[j]
            raw_r[j + 1] = raw_r[j]
            j -= 1

        raw_l[j + 1] = l
        raw_r[j + 1] = r

    for i in range(nr):
        cnt = _append_or_extend(out_l, out_r, cnt, raw_l[i], raw_r[i], eps)

    return cnt


@njit(cache=False)
def compute_lr_bins_numba(
    U,
    V,
    alpha,
    q,
    w,
    dmin,
    dmax,
    left_l,
    left_r,
    right_l,
    right_r,
    eps=1e-10,
):
    """
    U,V:
        Sorted, merged coverage intervals.

    H(x):
        covered_length_up_to_x - alpha*x

    Main interval:
        [q,w], with w >= q

    Left bin:
        A_L(x) = x - dmax
        B_L(x) = min(w, x - dmin)
        N(x) = min H(t), t in [A_L(x), B_L(x)]

        Keep:
            x >= q
            A_L(x) <= B_L(x)
            N(x) <= H(x)

    Right bin:
        A_R(x) = max(q, x + dmin)
        B_R(x) = x + dmax
        M(x) = max H(t), t in [A_R(x), B_R(x)]

        Keep:
            x <= w
            A_R(x) <= B_R(x)
            M(x) >= H(x)

    Output:
        Writes left intervals into left_l/left_r and right intervals into
        right_l/right_r.

    Returns:
        n_left, n_right
    """
    if dmax < dmin or w < q:
        return 0, 0

    prefix = _make_prefix(U, V)

    T = _build_T(U, V, q, w, eps)
    HT = _eval_H_on_T(T, U, V, prefix, alpha)

    logs, st_min, st_max = _build_sparse_minmax(HT)

    # Conservative output capacity:
    # each event cell can emit at most 3 local intervals.
    max_out = 8 + 9 * T.size
    if (
        left_l.size < max_out
        or left_r.size < max_out
        or right_l.size < max_out
        or right_r.size < max_out
    ):
        raise AssertionError("LR output buffer too small")

    n_left = 0
    n_right = 0

    raw_l = np.empty(3, np.float64)
    raw_r = np.empty(3, np.float64)

    # ============================================================
    # LEFT SWEEP: N(x) <= H(x)
    # ============================================================
    left_lo = q
    left_hi = w + dmax

    if left_hi > left_lo + eps:
        E = _build_events_left(T, left_lo, left_hi, dmin, dmax, w, eps)

        for ei in range(E.size - 1):
            x0 = E[ei]
            x1 = E[ei + 1]

            if x1 <= x0 + eps:
                continue

            xm = 0.5 * (x0 + x1)

            Am = xm - dmax
            Bm_raw = xm - dmin
            Bm = Bm_raw if Bm_raw < w else w

            if Am > Bm + eps:
                continue

            A0 = x0 - dmax
            A1 = x1 - dmax

            B0_raw = x0 - dmin
            B1_raw = x1 - dmin

            B0 = B0_raw if B0_raw < w else w
            B1 = B1_raw if B1_raw < w else w

            Hx0 = _h_scalar(x0, U, V, prefix, alpha)
            Hx1 = _h_scalar(x1, U, V, prefix, alpha)

            HA0 = _h_scalar(A0, U, V, prefix, alpha)
            HA1 = _h_scalar(A1, U, V, prefix, alpha)

            HB0 = _h_scalar(B0, U, V, prefix, alpha)
            HB1 = _h_scalar(B1, U, V, prefix, alpha)

            nr = 0

            # Candidate 1:
            # H(A_L(x)) <= H(x)
            nr = _raw_add_le_zero(
                raw_l,
                raw_r,
                nr,
                x0,
                x1,
                HA0 - Hx0,
                HA1 - Hx1,
                eps,
            )

            # Candidate 2:
            # H(B_L(x)) <= H(x)
            nr = _raw_add_le_zero(
                raw_l,
                raw_r,
                nr,
                x0,
                x1,
                HB0 - Hx0,
                HB1 - Hx1,
                eps,
            )

            # Candidate 3:
            # min internal H-breakpoint <= H(x)
            i0 = _lower_bound(T, Am + eps)
            i1 = _upper_bound(T, Bm - eps)

            cmin, ok = _query_min(logs, st_min, i0, i1)
            if ok:
                nr = _raw_add_le_zero(
                    raw_l,
                    raw_r,
                    nr,
                    x0,
                    x1,
                    cmin - Hx0,
                    cmin - Hx1,
                    eps,
                )

            n_left = _merge_raw_to_out(
                raw_l,
                raw_r,
                nr,
                left_l,
                left_r,
                n_left,
                eps,
            )

    # ============================================================
    # RIGHT SWEEP: M(x) >= H(x)
    # ============================================================
    right_lo = q - dmax
    right_hi = w

    if right_hi > right_lo + eps:
        E = _build_events_right(T, right_lo, right_hi, dmin, dmax, q, eps)

        for ei in range(E.size - 1):
            x0 = E[ei]
            x1 = E[ei + 1]

            if x1 <= x0 + eps:
                continue

            xm = 0.5 * (x0 + x1)

            Am_raw = xm + dmin
            Am = Am_raw if Am_raw > q else q
            Bm = xm + dmax

            if Am > Bm + eps:
                continue

            A0_raw = x0 + dmin
            A1_raw = x1 + dmin

            A0 = A0_raw if A0_raw > q else q
            A1 = A1_raw if A1_raw > q else q

            B0 = x0 + dmax
            B1 = x1 + dmax

            Hx0 = _h_scalar(x0, U, V, prefix, alpha)
            Hx1 = _h_scalar(x1, U, V, prefix, alpha)

            HA0 = _h_scalar(A0, U, V, prefix, alpha)
            HA1 = _h_scalar(A1, U, V, prefix, alpha)

            HB0 = _h_scalar(B0, U, V, prefix, alpha)
            HB1 = _h_scalar(B1, U, V, prefix, alpha)

            nr = 0

            # Candidate 1:
            # H(A_R(x)) >= H(x)
            # equivalent: H(x)-H(A_R(x)) <= 0
            nr = _raw_add_le_zero(
                raw_l,
                raw_r,
                nr,
                x0,
                x1,
                Hx0 - HA0,
                Hx1 - HA1,
                eps,
            )

            # Candidate 2:
            # H(B_R(x)) >= H(x)
            nr = _raw_add_le_zero(
                raw_l,
                raw_r,
                nr,
                x0,
                x1,
                Hx0 - HB0,
                Hx1 - HB1,
                eps,
            )

            # Candidate 3:
            # max internal H-breakpoint >= H(x)
            # equivalent: H(x)-cmax <= 0
            i0 = _lower_bound(T, Am + eps)
            i1 = _upper_bound(T, Bm - eps)

            cmax, ok = _query_max(logs, st_max, i0, i1)
            if ok:
                nr = _raw_add_le_zero(
                    raw_l,
                    raw_r,
                    nr,
                    x0,
                    x1,
                    Hx0 - cmax,
                    Hx1 - cmax,
                    eps,
                )

            n_right = _merge_raw_to_out(
                raw_l,
                raw_r,
                nr,
                right_l,
                right_r,
                n_right,
                eps,
            )

    return n_left, n_right
