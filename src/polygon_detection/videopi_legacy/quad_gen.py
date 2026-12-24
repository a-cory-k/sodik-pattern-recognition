import numpy as np
import numba as nb

from .interval_helpers import _t_in_intervals

@nb.njit(inline='always')
def _cross(ax, ay, bx, by):
    return ax*by - ay*bx

@nb.njit(inline='always')
def _dot(ax, ay, bx, by):
    return ax*bx + ay*by


@nb.njit(inline='always', cache=True)
def _line_intersection_point(ca, ua, cb, ub, eps=1e-12):
    """Intersection of lines ca+t*ua and cb+s*ub (if not nearly parallel)."""
    den = _cross(ua[0], ua[1], ub[0], ub[1])
    if -eps < den < eps:
        return False, np.zeros(2, np.float64)
    rx = cb[0] - ca[0]
    ry = cb[1] - ca[1]
    t = _cross(rx, ry, ub[0], ub[1]) / den
    X = np.empty(2, np.float64)
    X[0] = ca[0] + t*ua[0]
    X[1] = ca[1] + t*ua[1]
    return True, X


@nb.njit(inline='always')
def _seg_dist2(px, py, ax, ay, bx, by, eps=1e-12):
    """Squared distance from point P to segment [A,B]."""
    vx = bx - ax
    vy = by - ay
    wx = px - ax
    wy = py - ay
    vv = vx*vx + vy*vy
    if vv <= eps:
        # degenerate segment: distance to A
        return wx*wx + wy*wy
    t = _dot(wx, wy, vx, vy) / vv
    if t < 0.0:
        # closest to A
        dx = wx
        dy = wy
    elif t > 1.0:
        # closest to B
        dx = px - bx
        dy = py - by
    else:
        # closest to projection
        projx = ax + t*vx
        projy = ay + t*vy
        dx = px - projx
        dy = py - projy
    return dx*dx + dy*dy


@nb.njit(cache=True, fastmath=True)
def intersection_candidates_numba(
    i, j,
    ovi, ovj,
    points,              # (M, 2) float64
    X,                   # (2,)   float64
    t_min_i, t_max_i,    # floats along vi
    t_min_j, t_max_j,    # floats along vj
    centers,             # (N,2)
    dirs,                # (N,2) normalized directions
    cos_min, cos_max,    # cos(min_angle), cos(max_angle)
    max_side_length,     # float
    eps=1e-9
):
    """Candidates (k,l) for closing a quad with anchor pair (i,j) and X.

    Conditions:
    - Wedge condition: X_kl inside the oriented wedge of (i,j) at X.
    - Convex half-plane: X_kl on the convex side of the chord between the lower
      bounds (t_min) on i and j.
    - Angle gates at X_kl: vectors to lowers obey max-angle; vectors to uppers
      obey min-angle (cosL >= cos_max, cosU <= cos_min).
    - Distance bounds: distance from X_kl to each finite segment (i- and j-side
      ranges defined by [t_min, t_max]) does not exceed max_side_length.
    """
    vi0 = dirs[i, 0]
    vi1 = dirs[i, 1]
    vj0 = dirs[j, 0]
    vj1 = dirs[j, 1]
    ci0 = centers[i, 0]
    ci1 = centers[i, 1]
    cj0 = centers[j, 0]
    cj1 = centers[j, 1]

    # bounds (as points) on each line
    lbi0 = ci0 + t_min_i * vi0
    lbi1 = ci1 + t_min_i * vi1
    ubi0 = ci0 + t_max_i * vi0
    ubi1 = ci1 + t_max_i * vi1
    lbj0 = cj0 + t_min_j * vj0
    lbj1 = cj1 + t_min_j * vj1
    ubj0 = cj0 + t_max_j * vj0
    ubj1 = cj1 + t_max_j * vj1

    # convex half-plane normal from the chord (lower_i -> lower_j)
    ex = lbj0 - lbi0
    ey = lbj1 - lbi1
    nx = -ey
    ny = ex

    # reference signed distance of anchor from the chord
    sX = nx*(X[0] - lbi0) + ny*(X[1] - lbi1)

    max_side2 = max_side_length * max_side_length

    M = points.shape[0]
    out = np.empty(M, np.int64)
    cnt = 0

    for p in range(M):
        px = points[p, 0]
        py = points[p, 1]

        # 1) wedge test wrt oriented vi/vj at X
        PmX0 = px - X[0]
        PmX1 = py - X[1]
        c_vi = _cross(PmX0, PmX1, ovi[0], ovi[1])
        c_vj = _cross(PmX0, PmX1, ovj[0], ovj[1])
        if c_vi * c_vj > 0.0:
            continue  # outside wedge

        # 2) convex half-plane: X_kl and X must be on opposite sides of the chord
        sP = nx*(px - lbi0) + ny*(py - lbi1)
        if sP * sX > 0.0:
            continue

        # 3) angle gates at P using lower/upper bounds per documentation
        # Vectors from P to lowers/uppers:
        ai0 = lbi0 - px
        ai1 = lbi1 - py
        bj0 = lbj0 - px
        bj1 = lbj1 - py
        ci0 = ubi0 - px
        ci1 = ubi1 - py
        dj0 = ubj0 - px
        dj1 = ubj1 - py

        # cosL for lowers
        numL = _dot(ai0, ai1, bj0, bj1)
        na2 = _dot(ai0, ai1, ai0, ai1)
        nb2 = _dot(bj0, bj1, bj0, bj1)
        denL = (na2 * nb2) ** 0.5
        ok_low = True
        if denL > eps:
            cosL = numL / denL
            if cosL < (cos_max - 1e-12):
                ok_low = False
        # cosU for uppers
        numU = _dot(ci0, ci1, dj0, dj1)
        nc2 = _dot(ci0, ci1, ci0, ci1)
        nd2 = _dot(dj0, dj1, dj0, dj1)
        denU = (nc2 * nd2) ** 0.5
        ok_up = True
        if denU > eps:
            cosU = numU / denU
            if cosU > (cos_min + 1e-12):
                ok_up = False

        if not (ok_low and ok_up):
            continue

        # 4) distance to both finite segments <= max_side_length
        d2_i = _seg_dist2(px, py, lbi0, lbi1, ubi0, ubi1, eps)
        if d2_i > max_side2:
            continue
        d2_j = _seg_dist2(px, py, lbj0, lbj1, ubj0, ubj1, eps)
        if d2_j > max_side2:
            continue

        out[cnt] = p
        cnt += 1

    return out[:cnt]


@nb.njit(inline='always', cache=True)
def _angle_ok(P, Q, R, cos_min, cos_max, eps=1e-12):
    """Check angle at Q between QP and QR is within [min,max] via cos bounds."""
    u0 = P[0] - Q[0]
    u1 = P[1] - Q[1]
    v0 = R[0] - Q[0]
    v1 = R[1] - Q[1]
    du2 = u0*u0 + u1*u1
    dv2 = v0*v0 + v1*v1
    if du2 <= eps or dv2 <= eps:
        return False
    dot = u0*v0 + u1*v1
    den = (du2*dv2)**0.5
    c = dot / den
    if c > 1.0:
        c = 1.0
    if c < -1.0:
        c = -1.0
    return (c >= (cos_max - 1e-12)) and (c <= (cos_min + 1e-12))


@nb.njit(cache=True)
def generate_quads_kernel(
    pairs_i, pairs_j,
    T_lims_i, T_lims_j,
    Xs, Xti, Xtj,
    centers, dirs,
    Li, Ri, off_i,   # CSR for line-i viable regions (per pair index)
    Lj, Rj, off_j,   # CSR for line-j viable regions (per pair index)
    cos_min, cos_max,
    min_side_len, max_side_len,
    parallel_tol_cos, max_aspect_ratio,
    max_parallel_aspect_ratio,
    emit, out_quads,
):
    """Enumerate or emit quads.

    For each accepted pair (i,j) with anchor X1:
    - Build four orientation cases (RR, RL, LR, LL) from [t_min, t_max] on i and j.
    - Enumerate candidate neighbor anchors (k,l) via wedge, convex half-plane,
      angle and distance gates (intersection_candidates_numba).
    - Choose option A (i||k) or B (i||l): compute X2, X4 accordingly.
    - Verify angle bounds at Q1 and Q3; enforce length and viable-region membership.
    - Emit vertices (Q1,Q2,Q3,Q4) when emit=True.
    """
    M = pairs_i.size
    w = 0  # number of quads found

    for p_ij in range(M):

        i = pairs_i[p_ij]
        j = pairs_j[p_ij]
        Q1 = Xs[p_ij]
        vi = dirs[i]
        vj = dirs[j]
        ci = centers[i]
        cj = centers[j]

        # [t_max_L, t_min_L, t_min_R, t_max_R]
        t_max_L_i = T_lims_i[p_ij, 0]
        t_min_L_i = T_lims_i[p_ij, 1]
        t_min_R_i = T_lims_i[p_ij, 2]
        t_max_R_i = T_lims_i[p_ij, 3]

        t_max_L_j = T_lims_j[p_ij, 0]
        t_min_L_j = T_lims_j[p_ij, 1]
        t_min_R_j = T_lims_j[p_ij, 2]
        t_max_R_j = T_lims_j[p_ij, 3]

        # oriented directions

        # Build candidate ids for the four side-combos (RR, RL, LR, LL)
        if np.isfinite(t_min_R_i) and np.isfinite(t_min_R_j):
            RR = intersection_candidates_numba(
                i, j, vi, vj, Xs, Q1,
                t_min_R_i, t_max_R_i,
                t_min_R_j, t_max_R_j,
                centers, dirs, cos_min, cos_max, max_side_len)
        else:
            RR = np.empty(0, np.int64)

        if np.isfinite(t_min_R_i) and np.isfinite(t_min_L_j):
            RL = intersection_candidates_numba(
                i, j, vi, -vj, Xs, Q1,
                t_min_R_i, t_max_R_i,
                t_min_L_j, t_max_L_j,
                centers, dirs, cos_min, cos_max, max_side_len)
        else:
            RL = np.empty(0, np.int64)

        if np.isfinite(t_min_L_i) and np.isfinite(t_min_R_j):
            LR = intersection_candidates_numba(
                i, j, -vi, vj, Xs, Q1,
                t_min_L_i, t_max_L_i,
                t_min_R_j, t_max_R_j,
                centers, dirs, cos_min, cos_max, max_side_len)
        else:
            LR = np.empty(0, np.int64)

        if np.isfinite(t_min_L_i) and np.isfinite(t_min_L_j):
            LL = intersection_candidates_numba(
                i, j, -vi, -vj, Xs, Q1,
                t_min_L_i, t_max_L_i,
                t_min_L_j, t_max_L_j,
                centers, dirs, cos_min, cos_max, max_side_len)
        else:
            LL = np.empty(0, np.int64)

        # iterate candidates without concatenation
        for which in range(4):
            if which == 0:
                cand = RR
            elif which == 1:
                cand = RL
            elif which == 2:
                cand = LR
            else:
                cand = LL

            for idx in range(cand.size):
                p_kl = int(cand[idx])

                if p_kl < p_ij:
                    continue

                k = pairs_i[p_kl]
                l = pairs_j[p_kl]
                if i == k or i == l or j == k or j == l:
                    continue

                vk = dirs[k]
                vl = dirs[l]
                ck = centers[k]
                cl = centers[l]

                opt_used = -1
                Q3 = Xs[p_kl]

                # choose the nearly-parallel option to form Q2 and Q4
                if abs(vi[0]*vk[0] + vi[1]*vk[1]) >= parallel_tol_cos:
                    # Check the other two sides are also sufficiently parallel
                    if abs(vj[0]*vl[0] + vj[1]*vl[1]) < parallel_tol_cos:
                        continue
                    ok1, Q2 = _line_intersection_point(cj, vj, ck, vk)
                    ok2, Q4 = _line_intersection_point(ci, vi, cl, vl)
                    if not ok1 or not ok2:
                        continue

                    opt_used = 0

                elif abs(vi[0]*vl[0] + vi[1]*vl[1]) >= parallel_tol_cos:
                    if abs(vj[0]*vk[0] + vj[1]*vk[1]) < parallel_tol_cos:
                        continue
                    ok3, Q2 = _line_intersection_point(cj, vj, cl, vl)
                    ok4, Q4 = _line_intersection_point(ci, vi, ck, vk)
                    if not ok3 or not ok4:
                        continue

                    opt_used = 1

                if opt_used < 0:
                    continue

                # angle checks at anchors (Q1 and Q3) as in documentation
                angle_ok1 = _angle_ok(Q1, Q2, Q3, cos_min, cos_max)
                angle_ok2 = _angle_ok(Q1, Q4, Q3, cos_min, cos_max)

                if not angle_ok1 or not angle_ok2:
                    continue

                # convex order consistency via signed areas
                s2 = _cross(Q1[0]-Q2[0], Q1[1]-Q2[1], Q3[0]-Q2[0], Q3[1]-Q2[1])
                s4 = _cross(Q3[0]-Q4[0], Q3[1]-Q4[1], Q1[0]-Q4[0], Q1[1]-Q4[1])
                if s2 * s4 < 0:
                    continue

                # Signed params from line centers
                if opt_used == 0:
                    t_j = (Q2[0]-cj[0])*vj[0] + (Q2[1]-cj[1])*vj[1]
                    t_k = (Q2[0]-ck[0])*vk[0] + (Q2[1]-ck[1])*vk[1]
                    t_i = (Q4[0]-ci[0])*vi[0] + (Q4[1]-ci[1])*vi[1]
                    t_l = (Q4[0]-cl[0])*vl[0] + (Q4[1]-cl[1])*vl[1]
                else:
                    t_j = (Q2[0]-cj[0])*vj[0] + (Q2[1]-cj[1])*vj[1]
                    t_l = (Q2[0]-cl[0])*vl[0] + (Q2[1]-cl[1])*vl[1]
                    t_i = (Q4[0]-ci[0])*vi[0] + (Q4[1]-ci[1])*vi[1]
                    t_k = (Q4[0]-ck[0])*vk[0] + (Q4[1]-ck[1])*vk[1]

                # side-length bounds relative to anchors
                t_iX = t_i - Xti[p_ij]
                t_jX = t_j - Xtj[p_ij]
                t_kX = t_k - Xti[p_kl]
                t_lX = t_l - Xtj[p_kl]

                if not (min_side_len <= abs(t_iX) <= max_side_len):
                    continue
                if not (min_side_len <= abs(t_jX) <= max_side_len):
                    continue
                if not (min_side_len <= abs(t_kX) <= max_side_len):
                    continue
                if not (min_side_len <= abs(t_lX) <= max_side_len):
                    continue

                # opposite-side balance and aspect constraints
                if opt_used == 0:
                    # a, c are opposite, b, d are opposite
                    a, b, c, d = abs(t_iX), abs(t_jX), abs(t_kX), abs(t_lX)
                else:
                    a, b, c, d = abs(t_iX), abs(t_jX), abs(t_lX), abs(t_kX)

                if max(a, c) / min(a, c) > max_parallel_aspect_ratio:
                    continue

                if max(b, d) / min(b, d) > max_parallel_aspect_ratio:
                    continue

                side1 = a + c
                side2 = b + d
                if max(side1, side2) / min(side1, side2) > max_aspect_ratio:
                    continue

                # viable-region membership at absolute parameters
                if not _t_in_intervals(Li, Ri, off_i[p_ij], off_i[p_ij+1], t_i, 1e-9):
                    continue
                if not _t_in_intervals(Lj, Rj, off_j[p_ij], off_j[p_ij+1], t_j, 1e-9):
                    continue
                if not _t_in_intervals(Li, Ri, off_i[p_kl], off_i[p_kl+1], t_k, 1e-9):
                    continue
                if not _t_in_intervals(Lj, Rj, off_j[p_kl], off_j[p_kl+1], t_l, 1e-9):
                    continue

                if emit:
                    out_quads[w, 0, 0] = Q1[0]
                    out_quads[w, 0, 1] = Q1[1]
                    out_quads[w, 1, 0] = Q2[0]
                    out_quads[w, 1, 1] = Q2[1]
                    out_quads[w, 2, 0] = Q3[0]
                    out_quads[w, 2, 1] = Q3[1]
                    out_quads[w, 3, 0] = Q4[0]
                    out_quads[w, 3, 1] = Q4[1]
                w += 1

    return w


@nb.njit(cache=True)
def generate_quads(pairs_i, pairs_j,
                   T_lims_i, T_lims_j,
                   Xs, Xti, Xtj,
                   centers, dirs,
                   Li, Ri, off_i,
                   Lj, Rj, off_j,
                   min_angle, max_angle,
                   min_side_len, max_side_len,
                   parallel_tolerance, max_aspect_ratio, max_parallel_aspect_ratio):
    """Driver: compute cos bounds and run the kernel twice to size-then-fill output."""

    cos_min = np.cos(min_angle)
    cos_max = np.cos(max_angle)
    parallel_tol_cos = np.cos(parallel_tolerance)

    empty_quads = np.empty((0, 4, 2), np.float64)
    cnt = generate_quads_kernel(
        pairs_i, pairs_j,
        T_lims_i, T_lims_j,
        Xs, Xti, Xtj,
        centers, dirs,
        Li, Ri, off_i, Lj, Rj, off_j,
        cos_min, cos_max,
        min_side_len, max_side_len,
        parallel_tol_cos,
        max_aspect_ratio,
        max_parallel_aspect_ratio,
        False, empty_quads,
    )

    out_quads = np.empty((cnt, 4, 2), np.float64)

    w = generate_quads_kernel(
        pairs_i, pairs_j,
        T_lims_i, T_lims_j,
        Xs, Xti, Xtj,
        centers, dirs,
        Li, Ri, off_i, Lj, Rj, off_j,
        cos_min, cos_max,
        min_side_len, max_side_len,
        parallel_tol_cos,
        max_aspect_ratio,
        max_parallel_aspect_ratio,
        True, out_quads,
    )

    return out_quads
