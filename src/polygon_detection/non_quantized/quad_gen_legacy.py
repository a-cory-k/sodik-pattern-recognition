import cv2
import numpy as np
import numba as nb
from line_profiler import profile
from functools import partial
from .pairs import _t_in_intervals


def _draw_quad(image, quad):
    if image.ndim == 2:
        canvas = cv2.cvtColor(image.copy(), cv2.COLOR_GRAY2BGR)
    else:
        canvas = image.copy()

    for i in range(4):
        p1 = quad[i]
        p2 = quad[(i + 1) % 4]
        cv2.line(canvas, (int(p1[0]), int(p1[1])),
                 (int(p2[0]), int(p2[1])), (0, 255, 0), 1)

    return canvas


@nb.njit(cache=True, inline='always')
def _cross(ax, ay, bx, by):
    return ax*by - ay*bx


@nb.njit(cache=True, inline='always')
def _atan2(y, x):
    """Return atan2(y, x) numba compiled."""
    return np.arctan2(y, x)


@nb.njit(cache=True, inline='always')
def _norm(ax, ay):
    """Euclidean norm of a 2D vector."""
    return (ax*ax + ay*ay) ** 0.5


@nb.njit(cache=True, inline='always')
def _pt_line_dist(px, py, cx, cy, dx, dy):
    # distance from point P to infinite line (C + t*D)
    # |(P-C) x D| / |D|
    vx = px - cx
    vy = py - cy
    cross = abs(vx*dy - vy*dx)
    n2 = dx*dx + dy*dy
    if n2 == 0.0:
        return 1e300
    return cross / (n2 ** 0.5)


@nb.njit(cache=True)
def _order_points_ccw(P: np.ndarray) -> np.ndarray:
    """Return the 4 points ordered counter-clockwise around their centroid.

    Args:
        P: Array of shape (4, 2) with points.

    Returns:
        Array of shape (4, 2) with points ordered CCW.
    """
    cx = 0.25 * (P[0, 0] + P[1, 0] + P[2, 0] + P[3, 0])
    cy = 0.25 * (P[0, 1] + P[1, 1] + P[2, 1] + P[3, 1])

    angles = np.empty(4, np.float64)
    idxs = np.empty(4, np.int64)
    for i in range(4):
        angles[i] = _atan2(P[i, 1] - cy, P[i, 0] - cx)
        idxs[i] = i

    # insertion sort for 4 elements by angle
    for i in range(1, 4):
        key_a = angles[i]
        key_i = idxs[i]
        j = i - 1
        while j >= 0 and angles[j] > key_a:
            angles[j + 1] = angles[j]
            idxs[j + 1] = idxs[j]
            j -= 1
        angles[j + 1] = key_a
        idxs[j + 1] = key_i

    out = np.empty((4, 2), np.float64)
    for i in range(4):
        out[i, 0] = P[idxs[i], 0]
        out[i, 1] = P[idxs[i], 1]
    return out


@nb.njit(cache=True)
def _quad_ok_from_points(
    Q_in: np.ndarray,
    parallel_tol_cos: float,
    max_aspect_ratio: float,
    max_parallel_aspect_ratio: float,
    max_area: float,
    eps: float = 1e-12
) -> bool:
    """Check opposite-side parallelism and aspect constraints for a quad.

    Args:
        Q_in: Unordered quad points, shape (4,2).
        parallel_tol_cos: cos(parallel_tolerance) threshold.
        max_aspect_ratio: Overall aspect bound of opposite-side sums.
        max_parallel_aspect_ratio: Bound for opposite-side length ratio.
        eps: Numerical tolerance.

    Returns:
        True if quad passes all checks, else False.
    """
    Q = _order_points_ccw(Q_in)

    # area check (shoelace), skip if area is larger than threshold
    a = (
        Q[0, 0]*Q[1, 1] - Q[0, 1]*Q[1, 0]
        + Q[1, 0]*Q[2, 1] - Q[1, 1]*Q[2, 0]
        + Q[2, 0]*Q[3, 1] - Q[2, 1]*Q[3, 0]
        + Q[3, 0]*Q[0, 1] - Q[3, 1]*Q[0, 0]
    )
    area = 0.5 * abs(a)
    if area > max_area:
        return False

    # side vectors (q0->q1, q1->q2, q2->q3, q3->q0)
    s0x = Q[1, 0] - Q[0, 0]
    s0y = Q[1, 1] - Q[0, 1]
    s1x = Q[2, 0] - Q[1, 0]
    s1y = Q[2, 1] - Q[1, 1]
    s2x = Q[3, 0] - Q[2, 0]
    s2y = Q[3, 1] - Q[2, 1]
    s3x = Q[0, 0] - Q[3, 0]
    s3y = Q[0, 1] - Q[3, 1]

    l0 = _norm(s0x, s0y)
    l1 = _norm(s1x, s1y)
    l2 = _norm(s2x, s2y)
    l3 = _norm(s3x, s3y)

    if l0 <= eps or l1 <= eps or l2 <= eps or l3 <= eps:
        return False

    # opposite sides length similarity
    m02 = l0 if l0 < l2 else l2
    M02 = l2 if l0 < l2 else l0
    if m02 <= eps or (M02 / m02) > max_parallel_aspect_ratio:
        return False

    m13 = l1 if l1 < l3 else l3
    M13 = l3 if l1 < l3 else l1
    if m13 <= eps or (M13 / m13) > max_parallel_aspect_ratio:
        return False

    # overall aspect ratio using sums of opposite sides
    sideA = l0 + l2
    sideB = l1 + l3
    m = sideA if sideA < sideB else sideB
    M = sideB if sideA < sideB else sideA
    if m <= eps or (M / m) > max_aspect_ratio:
        return False

    return True


@nb.njit(cache=True)
def _filter_quads_points(
    quads: np.ndarray,
    parallel_tol_cos: float,
    max_aspect_ratio: float,
    max_parallel_aspect_ratio: float,
    max_area: float
) -> np.ndarray:
    """Filter an array of quads (N,4,2) by parallel and aspect constraints.

    Returns a new array (K,4,2) with only the quads that pass.
    """
    n = quads.shape[0]
    cnt = 0
    for i in range(n):
        if _quad_ok_from_points(quads[i], parallel_tol_cos, max_aspect_ratio, max_parallel_aspect_ratio, max_area):
            cnt += 1

    out = np.empty((cnt, 4, 2), np.float64)
    w = 0
    for i in range(n):
        if _quad_ok_from_points(quads[i], parallel_tol_cos, max_aspect_ratio, max_parallel_aspect_ratio, max_area):
            out[w] = quads[i]
            w += 1
    return out


@nb.njit(cache=True, inline='always')
def _nid(p, side):  # side: 0='i', 1='j'
    return (p << 1) | side


@nb.njit(cache=True, inline='always')
def _covered_fraction_between(U_cov, V_cov, cov_offsets,
                              line_idx: int, t0: float, t1: float,
                              eps: float = 1e-9) -> float:
    if t1 < t0:
        t0, t1 = t1, t0
    span = t1 - t0
    if span <= eps:
        return 0.0

    covered = 0.0
    start = cov_offsets[line_idx]
    stop = cov_offsets[line_idx + 1]
    for idx in range(start, stop):
        u = U_cov[idx]
        v = V_cov[idx]
        if v <= t0 or u >= t1:
            continue
        a = u if u > t0 else t0
        b = v if v < t1 else t1
        if b > a:
            covered += (b - a)
    return covered / (span + eps)


@nb.njit(cache=True, inline='always')
def _normalize_vec(x: float, y: float) -> tuple[float, float, float]:
    n = (x * x + y * y) ** 0.5
    if n <= 1e-12:
        return 0.0, 0.0, n
    return x / n, y / n, n


@nb.njit(cache=True, inline='always')
def _angle_region(theta: float) -> int:
    half_pi = 0.5 * np.pi
    if theta >= 0.0:
        if theta <= half_pi:
            return 1
        return 2
    else:
        if theta >= -half_pi:
            return 3
        return 4


@nb.njit(cache=True, inline='always')
def _regions_opposite(r0: int, r1: int) -> bool:
    if r0 == r1:
        return r0 == 1 or r0 == 3
    if (r0 == 1 and r1 == 4) or (r0 == 4 and r1 == 1):
        return True
    if (r0 == 2 and r1 == 3) or (r0 == 3 and r1 == 2):
        return True
    return False


@nb.njit(cache=True)
def _alignment_score_ok(
    comm_k_center, comm_k_dir,
    comm_q_center, comm_q_dir,
    Xk_x: float, Xk_y: float,
    Xq_x: float, Xq_y: float,
    delta_unit_x: float, delta_unit_y: float,
    score_limit: float,
    eps: float = 1e-9,
):
    mid_x = 0.5 * (Xk_x + Xq_x)
    mid_y = 0.5 * (Xk_y + Xq_y)

    n_x = -delta_unit_y
    n_y = delta_unit_x

    den_k = _cross(comm_k_dir[0], comm_k_dir[1], n_x, n_y)
    if abs(den_k) <= eps:
        return False, True
    den_q = _cross(comm_q_dir[0], comm_q_dir[1], n_x, n_y)
    if abs(den_q) <= eps:
        return False, True

    diff_k_x = mid_x - comm_k_center[0]
    diff_k_y = mid_y - comm_k_center[1]
    diff_q_x = mid_x - comm_q_center[0]
    diff_q_y = mid_y - comm_q_center[1]

    num_k = _cross(diff_k_x, diff_k_y, n_x, n_y)
    num_q = _cross(diff_q_x, diff_q_y, n_x, n_y)

    t_k = num_k / den_k
    t_q = num_q / den_q

    vk_x = comm_k_center[0] + t_k * comm_k_dir[0]
    vk_y = comm_k_center[1] + t_k * comm_k_dir[1]
    vq_x = comm_q_center[0] + t_q * comm_q_dir[0]
    vq_y = comm_q_center[1] + t_q * comm_q_dir[1]

    dk = (vk_x - Xk_x) * n_x + (vk_y - Xk_y) * n_y
    dq = (vq_x - Xk_x) * n_x + (vq_y - Xk_y) * n_y

    same_actual = True
    if abs(dk) > eps and abs(dq) > eps:
        same_actual = (dk > 0.0 and dq > 0.0) or (dk < 0.0 and dq < 0.0)

    abs_dk = abs(dk)
    abs_dq = abs(dq)
    if same_actual:
        score = 0.5 * (abs_dk + abs_dq)
    else:
        score = abs_dk + abs_dq

    if score > (score_limit + eps):
        return False, same_actual

    return True, same_actual


@nb.njit(cache=True, inline='always')
def _edges_connected(comm_k_dir, comm_k_center,
                     comm_q_dir, comm_q_center,
                     opp_k_dir, opp_k_center,
                     opp_q_dir, opp_q_center,
                     U_cov, V_cov, off_UV,
                     line_comm_k, t_anchor_comm_k,
                     line_comm_q, t_anchor_comm_q,
                     L_comm_k, R_comm_k, off_LR_comm_k, k,
                     L_comm_q, R_comm_q, off_LR_comm_q, q,
                     parallel_tol_cos, eps=1e-6) -> tuple[bool, float]:
    # parallel check for opposite sides
    if abs(opp_k_dir[0]*opp_q_dir[0] + opp_k_dir[1]*opp_q_dir[1]) >= parallel_tol_cos:
        # logger.debug("Opposite sides are parallel enough")
        # check if intersections are in their respective intervals
        # intersections are comm_k x opp_q, opp_k x comm_q
        den1 = _cross(comm_k_dir[0], comm_k_dir[1], opp_q_dir[0], opp_q_dir[1])
        den2 = _cross(opp_k_dir[0], opp_k_dir[1], comm_q_dir[0], comm_q_dir[1])
        if abs(den1) > eps and abs(den2) > eps:
            # projection to the common direction (cross with the opposite)
            num1 = _cross(opp_q_center[0] - comm_k_center[0],
                          opp_q_center[1] - comm_k_center[1], opp_q_dir[0], opp_q_dir[1])
            num2 = _cross(comm_q_center[0] - opp_k_center[0],
                          comm_q_center[1] - opp_k_center[1], opp_k_dir[0], opp_k_dir[1])
            t_comm_k_opp_q = num1 / den1
            t_opp_k_comm_q = num2 / den2
            # check if projections are in the viable region intervals
            if _t_in_intervals(L_comm_k, R_comm_k, off_LR_comm_k[k], off_LR_comm_k[k+1], t_comm_k_opp_q, eps) and \
                    _t_in_intervals(L_comm_q, R_comm_q, off_LR_comm_q[q], off_LR_comm_q[q+1], t_opp_k_comm_q, eps):
                # logger.debug("Opposite sides intersection in viable regions")
                fill_k = _covered_fraction_between(U_cov, V_cov, off_UV,
                                                   line_comm_k, t_anchor_comm_k, t_comm_k_opp_q)
                fill_q = _covered_fraction_between(U_cov, V_cov, off_UV,
                                                   line_comm_q, t_anchor_comm_q, t_opp_k_comm_q)

                return True, 0.5 * (fill_k + fill_q)
    return False, 0.0


@nb.njit(cache=True)
def _edge_candidate(
    k: int,
    q: int,
    pairs_i, pairs_j,
    Xs, Xti, Xtj,
    centers, dirs,
    U_cov, V_cov, off_UV,
    Li, Ri, off_LR_i,
    Lj, Rj, off_LR_j,
    band_half_width: float,
    parallel_tol_cos: float,
    min_side_length: float,
    max_side_length: float,
    similarity_fraction: float,
    same_side_angle_limit: float,
    opposite_side_angle_limit: float,
):
    # logger.debug(
    #     f"Evaluating edge candidate ({pairs_i[k]}, {pairs_j[k]}) <-> ({pairs_i[q]}, {pairs_j[q]})")
    connected = False
    fill = 0.0
    kc_idx = 0
    qc_idx = 0

    Xk = Xs[k]
    Xq = Xs[q]

    dx = Xq[0] - Xk[0]
    dy = Xq[1] - Xk[1]
    dist = _norm(dx, dy)
    if dist < min_side_length or dist > max_side_length:
        # logger.debug("Distance check failed")
        return connected, fill, kc_idx, qc_idx

    inv_dist = 1.0 / dist
    delta_unit_x = dx * inv_dist
    delta_unit_y = dy * inv_dist

    li_k = pairs_i[k]
    lj_k = pairs_j[k]
    dir_k0 = dirs[li_k]
    dir_k1 = dirs[lj_k]

    li_q = pairs_i[q]
    lj_q = pairs_j[q]
    dir_q0 = dirs[li_q]
    dir_q1 = dirs[lj_q]
    shared = False
    shared_k_idx = 0
    shared_q_idx = 0
    if li_k == li_q:
        shared = True
    elif li_k == lj_q:
        shared = True
        shared_q_idx = 1
    elif lj_k == li_q:
        shared = True
        shared_k_idx = 1
    elif lj_k == lj_q:
        shared = True
        shared_k_idx = 1
        shared_q_idx = 1

    if shared:
        kc_idx = shared_k_idx
        qc_idx = shared_q_idx

        if kc_idx == 0:
            comm_dir_k = dir_k0
            comm_center_k = centers[li_k]
            opp_dir_k = dir_k1
            opp_center_k = centers[lj_k]
        else:
            comm_dir_k = dir_k1
            comm_center_k = centers[lj_k]
            opp_dir_k = dir_k0
            opp_center_k = centers[li_k]

        if qc_idx == 0:
            comm_dir_q = dir_q0
            comm_center_q = centers[li_q]
            opp_dir_q = dir_q1
            opp_center_q = centers[lj_q]
        else:
            comm_dir_q = dir_q1
            comm_center_q = centers[lj_q]
            opp_dir_q = dir_q0
            opp_center_q = centers[li_q]
    else:
        dot0 = abs(dir_k0[0] * delta_unit_x + dir_k0[1] * delta_unit_y)
        dot1 = abs(dir_k1[0] * delta_unit_x + dir_k1[1] * delta_unit_y)

        if dot1 > dot0:
            kc_idx = 1
            comm_dir_k = dir_k1
            comm_center_k = centers[lj_k]
            opp_dir_k = dir_k0
            opp_center_k = centers[li_k]
        else:
            kc_idx = 0
            comm_dir_k = dir_k0
            comm_center_k = centers[li_k]
            opp_dir_k = dir_k1
            opp_center_k = centers[lj_k]

        dotq0 = abs(dir_q0[0] * delta_unit_x + dir_q0[1] * delta_unit_y)
        dotq1 = abs(dir_q1[0] * delta_unit_x + dir_q1[1] * delta_unit_y)

        if dotq1 > dotq0:
            qc_idx = 1
            comm_dir_q = dir_q1
            comm_center_q = centers[lj_q]
            opp_dir_q = dir_q0
            opp_center_q = centers[li_q]
        else:
            qc_idx = 0
            comm_dir_q = dir_q0
            comm_center_q = centers[li_q]
            opp_dir_q = dir_q1
            opp_center_q = centers[lj_q]

        det_k = comm_dir_k[0] * delta_unit_y - comm_dir_k[1] * delta_unit_x
        dot_k = comm_dir_k[0] * delta_unit_x + comm_dir_k[1] * delta_unit_y
        theta_k = _atan2(det_k, dot_k)
        normalized_theta_k = abs(theta_k)
        if normalized_theta_k > 0.5 * np.pi:
            normalized_theta_k = np.pi - normalized_theta_k

        det_q = comm_dir_q[0] * delta_unit_y - comm_dir_q[1] * delta_unit_x
        dot_q = comm_dir_q[0] * delta_unit_x + comm_dir_q[1] * delta_unit_y
        theta_q = _atan2(det_q, dot_q)
        normalized_theta_q = abs(theta_q)
        if normalized_theta_q > 0.5 * np.pi:
            normalized_theta_q = np.pi - normalized_theta_q

        region_k = _angle_region(theta_k)
        region_q = _angle_region(theta_q)
        pred_same_side = not _regions_opposite(region_k, region_q)

        angle_limit_pred = same_side_angle_limit if pred_same_side else opposite_side_angle_limit
        if normalized_theta_k > angle_limit_pred or normalized_theta_q > angle_limit_pred:
            # logger.debug("Angle check failed (pred)")
            # logger.debug(
            #     f"heta_k: {theta_k}, abs_theta_q: {theta_q}, theta_k_norm: {normalized_theta_k}, "
            #     f"theta_q_norm: {normalized_theta_q}, limit: {angle_limit_pred}, same side: {pred_same_side}")
            return connected, fill, kc_idx, qc_idx

        alignment_eps = similarity_fraction if similarity_fraction >= 0.0 else -similarity_fraction
        score_limit = alignment_eps * dist

        alignment_ok, same_actual = _alignment_score_ok(
            comm_center_k, comm_dir_k,
            comm_center_q, comm_dir_q,
            Xk[0], Xk[1],
            Xq[0], Xq[1],
            delta_unit_x, delta_unit_y,
            score_limit,
        )
        if not alignment_ok:
            # logger.debug("Alignment check failed")
            return connected, fill, kc_idx, qc_idx

    if kc_idx == 0:
        L_comm_k = Li
        R_comm_k = Ri
        off_comm_k = off_LR_i
        line_comm_k = li_k
        t_anchor_comm_k = Xti[k]
    else:
        L_comm_k = Lj
        R_comm_k = Rj
        off_comm_k = off_LR_j
        line_comm_k = lj_k
        t_anchor_comm_k = Xtj[k]

    if qc_idx == 0:
        L_comm_q = Li
        R_comm_q = Ri
        off_comm_q = off_LR_i
        line_comm_q = li_q
        t_anchor_comm_q = Xti[q]
    else:
        L_comm_q = Lj
        R_comm_q = Rj
        off_comm_q = off_LR_j
        line_comm_q = lj_q
        t_anchor_comm_q = Xtj[q]

    # logger.debug("Checking intervals")

    connected, fill = _edges_connected(
        comm_dir_k, comm_center_k,
        comm_dir_q, comm_center_q,
        opp_dir_k, opp_center_k,
        opp_dir_q, opp_center_q,
        U_cov, V_cov, off_UV,
        line_comm_k, t_anchor_comm_k,
        line_comm_q, t_anchor_comm_q,
        L_comm_k, R_comm_k, off_comm_k, k,
        L_comm_q, R_comm_q, off_comm_q, q,
        parallel_tol_cos,
    )

    return connected, fill, kc_idx, qc_idx


@nb.njit(cache=True)
def build_edges(
    pairs_i, pairs_j,
    # (L,2) line geometry (intersections, centers and directions)
    Xs, Xti, Xtj,
    centers, dirs,
    U_cov, V_cov, off_UV,
    Li, Ri, off_LR_i,             # CSR intervals for side i (per pair p)
    Lj, Rj, off_LR_j,             # CSR intervals for side j (per pair p)
    band_half_width,           # float: max perpendicular distance to accept a point for a line
    parallel_tol_cos,
    min_side_length,
    max_side_length,
    similarity_fraction,
):
    """Build inter-pair edges that satisfy geometric similarity constraints."""
    P = pairs_i.size
    total = 0

    alignment_eps = similarity_fraction if similarity_fraction >= 0.0 else -similarity_fraction
    if alignment_eps > 0.0:
        same_side_angle_limit = np.arctan(2.0 * alignment_eps)
        opposite_side_angle_limit = np.arctan(alignment_eps)
    else:
        same_side_angle_limit = 0.0
        opposite_side_angle_limit = 0.0

    for k in range(P):
        for q in range(k + 1, P):
            connected, _, _, _ = _edge_candidate(
                k, q,
                pairs_i, pairs_j,
                Xs, Xti, Xtj,
                centers, dirs,
                U_cov, V_cov, off_UV,
                Li, Ri, off_LR_i,
                Lj, Rj, off_LR_j,
                band_half_width,
                parallel_tol_cos,
                min_side_length,
                max_side_length,
                similarity_fraction,
                same_side_angle_limit,
                opposite_side_angle_limit,
            )
            if connected:
                total += 1

    E = np.empty((total, 2), np.int32)
    E_fill = np.empty(total, np.float32)
    w = 0

    for k in range(P):
        for q in range(k + 1, P):
            connected, fill, kc_idx, qc_idx = _edge_candidate(
                k, q,
                pairs_i, pairs_j,
                Xs, Xti, Xtj,
                centers, dirs,
                U_cov, V_cov, off_UV,
                Li, Ri, off_LR_i,
                Lj, Rj, off_LR_j,
                band_half_width,
                parallel_tol_cos,
                min_side_length,
                max_side_length,
                similarity_fraction,
                same_side_angle_limit,
                opposite_side_angle_limit,
            )
            if connected:
                ua = _nid(k, kc_idx)
                ub = _nid(q, qc_idx)
                if ua < ub:
                    E[w, 0] = ua
                    E[w, 1] = ub
                else:
                    E[w, 0] = ub
                    E[w, 1] = ua
                E_fill[w] = fill
                w += 1
    return E, E_fill


def pair_of(u: int) -> int:
    return u >> 1


def other_side(u: int) -> int:
    return u ^ 1  # toggle LSB: (p,'i') <-> (p,'j')


def canonical_pairs(p0, p1, p2, p3):
    t = [p0, p1, p2, p3]
    rots = [tuple(t[k:] + t[:k]) for k in range(4)]
    rots_rev = [tuple(reversed(r)) for r in rots]
    return min(rots + rots_rev)

# --- new: build inter-neighborhoods directly from node-id edges ----------


def _build_inter_neighbors(num_pairs: int, inter_edges_uv) -> list[set]:
    """
    inter_edges_uv: iterable / array of (u, v) node-ids (u and v are ints),
                    typically canonicalized with u < v.
    Returns N_inter: list of length 2*num_pairs; N_inter[u] is a set of 'inter' neighbors of u.
    Any intra edges (within the same pair) are ignored here because intra is implicit
    via other_side(u).
    """
    n = 2 * num_pairs
    N_inter = [set() for _ in range(n)]
    for u, v in inter_edges_uv:
        u = int(u)
        v = int(v)
        if u == v:
            continue
        if pair_of(u) == pair_of(v):
            # intra edges aren't needed here; alternation uses other_side(u)
            continue
        N_inter[u].add(v)
        N_inter[v].add(u)
    return N_inter

# --- quad finder working on node-id edges --------------------------------


def find_quads_from_edges(num_pairs: int, inter_edges_uv, inter_edges_fill, average_side_fill):
    """
    Input:
      - num_pairs: number of (i,j) pairs, nodes are 0..2P-1 (2*p -> 'i', 2*p+1 -> 'j')
      - inter_edges_uv: (E,2) iterable/ndarray of node-id edges (undirected)

    Output:
      list of dicts:
        { 'pairs': (p0,p1,p2,p3) canonical,
          # 8 node-ids in order
          'cycle_nodes': [u, a, a_, b, b_, c, c_, u_other] }
    """
    n = 2 * num_pairs
    N_inter = _build_inter_neighbors(num_pairs, inter_edges_uv)

    # map each undirected edge to its side-fill score for quick lookup
    edge_fill = {}
    for idx in range(len(inter_edges_uv)):
        u = int(inter_edges_uv[idx][0])
        v = int(inter_edges_uv[idx][1])
        if u == v:
            continue
        key = (u, v) if u < v else (v, u)
        edge_fill[key] = float(inter_edges_fill[idx])

    quad_best_fill = {}

    for u in range(n):
        pu = pair_of(u)
        Nu = N_inter[u]
        if not Nu:
            continue

        u_other = other_side(u)
        # set of inter neighbors of u's opposite side
        Nu_other = N_inter[u_other]

        # u --inter--> a
        for a in Nu:
            pa = pair_of(a)
            if pa == pu:
                continue
            a_ = other_side(a)  # intra flip at pair pa

            # a' --inter--> b
            for b in N_inter[a_]:
                pb = pair_of(b)
                if pb == pu or pb == pa:
                    continue
                b_ = other_side(b)  # intra flip at pair pb

                # b' --inter--> c, and then c' = other_side(c) --inter--> u_other
                for c in N_inter[b_]:
                    pc = pair_of(c)
                    if pc == pu or pc == pa or pc == pb:
                        continue
                    c_ = other_side(c)
                    if c_ in Nu_other:
                        key = canonical_pairs(pu, pa, pb, pc)

                        cycle_edges = (
                            (u, a),
                            (a_, b),
                            (b_, c),
                            (c_, u_other),
                        )
                        total_fill = 0.0
                        valid_edges = True
                        # logger.debug(f"Candidate quad {key}")
                        for e0, e1 in cycle_edges:
                            edge_key = (e0, e1) if e0 < e1 else (e1, e0)
                            if edge_key not in edge_fill:
                                valid_edges = False
                                break
                            # logger.debug(
                            #     f"  Edge {edge_key} fill: {edge_fill[edge_key]}")
                            total_fill += edge_fill[edge_key]
                        if not valid_edges:
                            continue

                        avg_fill = total_fill * 0.25
                        prev_fill = quad_best_fill.get(key)
                        if prev_fill is None or avg_fill > prev_fill:
                            quad_best_fill[key] = avg_fill

    quads = []
    for key, avg_fill in quad_best_fill.items():
        if avg_fill < average_side_fill:
            # logger.debug(
            #     f"Quad {key} rejected due to low average side fill: {avg_fill} < {average_side_fill}")
            continue
        quads.append(key)

    return quads


@profile
def generate_quads(pairs_i, pairs_j,
                   Xs, Xti, Xtj,
                   centers, dirs,
                   U_cov, V_cov, off_UV,
                   Li, Ri, off_i,
                   Lj, Rj, off_j,
                   min_side_length, max_side_length, edge_similarity_fraction,
                   band_half_width, parallel_tolerance, average_side_fill,
                   max_aspect_ratio, max_parallel_aspect_ratio,
                   max_quad_area):

    parallel_tol_cos = np.cos(parallel_tolerance)

    edges, edges_fill = build_edges(
        pairs_i, pairs_j,
        Xs, Xti, Xtj,
        centers, dirs,
        U_cov, V_cov, off_UV,
        Li, Ri, off_i,
        Lj, Rj, off_j,
        band_half_width,
        parallel_tol_cos,
        min_side_length,
        max_side_length,
        edge_similarity_fraction,
    )

    # logger.debug(f"Edges:")
    # for edge in edges:
    #     pair1_idx = pair_of(edge[0])
    #     pair2_idx = pair_of(edge[1])
    # logger.debug(
    #     f"Edge: [{pairs_i[pair1_idx]}, {pairs_j[pair1_idx]}] <-> [{pairs_i[pair2_idx]}, {pairs_j[pair2_idx]}]")

    quads_ids = find_quads_from_edges(
        pairs_i.size, edges, edges_fill, average_side_fill)

    for quad_id in quads_ids:
        quad_str = ""
        for pair_id in quad_id:
            quad_str += f"[{pairs_i[pair_id]}, {pairs_j[pair_id]}] "
        # logger.debug(f"Found quad: {quad_str}")

    quads = np.empty((len(quads_ids), 4, 2), np.float64)

    for k, quad_id in enumerate(quads_ids):
        quad = np.array([Xs[quad_id[0]], Xs[quad_id[1]],
                         Xs[quad_id[2]], Xs[quad_id[3]]])
        quads[k] = _order_points_ccw(quad)
        # name = ""
        # for pair_id in quad_id:
        #     name += f"[{pairs_i[pair_id]}, {pairs_j[pair_id]}] "
        # log.bind(viz=True,
        #          stage=name[:-1] + "_quad",
        #          subdir="quads",
        #          frame_folder=True,
        #          use_binded_image=True,
        #          render=partial(_draw_quad,
        #                         quad=quad)
        #          ).debug(f"Saving visualization for quad {name[:-1]}")

    # filter by parallelism and aspect constraints
    quads = _filter_quads_points(
        quads, parallel_tol_cos, max_aspect_ratio, max_parallel_aspect_ratio, max_quad_area)

    return quads
