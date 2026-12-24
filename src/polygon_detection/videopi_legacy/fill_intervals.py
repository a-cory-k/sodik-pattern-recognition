"""
Interval construction for viable regions using tilted potential H(t) = F(t) - alpha*t.

Background (see documentation, Viable regions):
- Let f(t) be 1 on merged coverage C and 0 on gaps along a reference axis.
- The cumulative coverage is F(t) = ∫^t f(s) ds. The fill condition on [a, b] is
    F(b) - F(a) >= alpha * (b - a).
- Rearranging yields H(b) - H(a) >= 0 where H(t) := F(t) - alpha*t.
- H(t) is piecewise linear: slope 1 - alpha on covered segments, and -alpha on gaps.
- Boundaries of viable ranges occur at zero-crossings of H relative to an anchor value.

This module provides two Numba-compiled helpers that, given merged coverage breaks U and V
(with segments [U[k], V[k]]), construct feasible intervals for the second intersection X2
when either an anchor knot index/value is known, or a general anchor position is given.
The intervals are written to pre-allocated arrays L and R starting from a given offset,
and the number of [L, R] pairs written is returned.
"""

import numpy as np
import numba as nb


@nb.njit(cache=True, fastmath=True)
def fill_intervals_anchor_at_knot(U: np.ndarray, V: np.ndarray,
                                  alpha: float,
                                  anchor_idx: int,
                                  anchor_value: float,
                                  L: np.ndarray, R: np.ndarray,
                                  offset: int,
                                  ):
    """Construct feasible intervals when the anchor lies exactly at a knot.

    The function uses the tilted potential H(t) = F(t) - alpha*t, where F accumulates
    coverage (slope 1 on [U[k], V[k]]) and gaps (slope 0 elsewhere). H is computed over
    the interleaved breakpoints [U[0], V[0], U[1], V[1], ...].

    Given an anchor index `anchor_idx` (into the interleaved H-grid) and its coordinate
    value `anchor_value`, we find zero-crossings of H relative to the anchor level c = H(anchor)
    to the left and right of the anchor. Those crossings delimit feasible X2 positions that
    satisfy H(anchor) - H(t) >= 0 for t > anchor and H(t) - H(anchor) >= 0 for t < anchor.

    Args:
        U: float64 array of size m with left endpoints of merged coverage segments (strictly increasing).
        V: float64 array of size m with right endpoints of merged coverage segments (V[k] >= U[k]).
        alpha: Fill threshold in [0, 1].
        anchor_idx: Index in the interleaved sequence [U[0], V[0], U[1], V[1], ...] where anchor lies.
        anchor_value: Coordinate t of the anchor point X1 on the reference axis.
        L: Output array for left endpoints of feasible intervals (preallocated).
        R: Output array for right endpoints of feasible intervals (preallocated).
        offset: Starting write index in L and R.

    Returns:
        int: Number of intervals written (i.e., the count of [L[i], R[i]] pairs).

    Notes:
        - Complexity O(m). Uses monotone piecewise-linear structure of H.
        - Produces up to two semi-infinite rays when applicable (bounded by first/last knots).
    """
    m = U.size
    if m == 0:
        return 0

    H = np.empty(2*m, U.dtype)

    f = 0.0
    for i in range(H.size):
        if i % 2 == 0:
            t = U[i // 2]
        else:
            t = V[i // 2]
            f += t - U[i // 2]

        H[i] = f - alpha * t

    c = H[anchor_idx]
    H_norm = H - c

    cnt = 0

    xL = -c / alpha                   # left ray: H(x) = -alpha*x
    if xL < U[0] and xL <= anchor_value and anchor_idx != 0:
        if (cnt % 2) == 0:
            L[offset + (cnt // 2)] = xL
        else:
            R[offset + (cnt // 2)] = xL
        cnt += 1

    i = 0
    while i < H.size - 1:
        # Always include the anchor
        if i == anchor_idx:
            if cnt % 2 == 0:
                L[offset + (cnt // 2)] = anchor_value
            else:
                R[offset + (cnt // 2)] = anchor_value
            cnt += 1
            i += 1
            continue

        if (H_norm[i] <= 0.0 and H_norm[i+1] > 0.0) or (H_norm[i] >= 0.0 and H_norm[i+1] < 0.0):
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
                L[offset + (cnt // 2)] = bp
            else:
                R[offset + (cnt // 2)] = bp
            cnt += 1
        i += 1

    if anchor_idx == H.size - 1:
        if cnt % 2 == 0:
            L[offset + (cnt // 2)] = anchor_value
        else:
            R[offset + (cnt // 2)] = anchor_value
        cnt += 1

    xR = (f - c) / alpha              # right ray: H(x) = f - alpha*x
    if xR > V[-1] and xR >= anchor_value and anchor_idx != H.size - 1:
        if (cnt % 2) == 0:
            L[offset + (cnt // 2)] = xR
        else:
            R[offset + (cnt // 2)] = xR
        cnt += 1

    return cnt // 2


@nb.njit(cache=True, fastmath=True)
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
