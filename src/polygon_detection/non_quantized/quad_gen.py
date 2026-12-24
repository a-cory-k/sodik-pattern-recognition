import numba as nb
import numpy as np
from scipy.sparse import csr_matrix
from line_profiler import profile
from loguru import logger
from .pairs import _t_in_intervals


@nb.njit(cache=True, inline='always')
def _nid(p, side):  # side: 0='i', 1='j'
    return (p << 1) | side


@nb.njit(cache=True, inline='always')
def _norm(ax, ay):
    """Euclidean norm of a 2D vector."""
    return (ax*ax + ay*ay) ** 0.5


@nb.njit(cache=True, inline='always')
def _atan2(y, x):
    """Return atan2(y, x) numba compiled."""
    return np.arctan2(y, x)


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
def _project_point_to_line(px, py, cx, cy, dx, dy):
    """
    Returns the parametric t-value of point P projected onto the infinite line C + t*D.
    Assumes direction vector (dx, dy) is normalized.
    """
    return (px - cx) * dx + (py - cy) * dy


@nb.njit(cache=True)
def build_edges(
    mutual_rows, mutual_cols,          # Passed from Step 1 (SciPy Mutuals)
    inv_offs, inv_pair_ids, inv_side_ids,  # Passed from Step 2 (Inverse Index)
    pairs_i, pairs_j,
    Xs, Xti, Xtj,
    centers, dirs,
    U_cov, V_cov, off_UV,
    Li, Ri, off_LR_i,
    Lj, Rj, off_LR_j,
    min_side_length,
    max_side_length,
):
    """
    Builds inter-pair edges strictly between mutually supporting segments,
    verifying geometric intervals and computing coverage fill.
    """
    M = len(mutual_rows)

    # ==========================================
    # PASS 1: Count valid connections
    # ==========================================
    total_edges = 0
    # reject_self = 0
    # reject_dist = 0
    # reject_u = 0
    # reject_v = 0
    for m in range(M):
        u = mutual_rows[m]
        v = mutual_cols[m]

        su = inv_offs[u]
        eu = inv_offs[u+1]
        sv = inv_offs[v]
        ev = inv_offs[v+1]

        for idx_u in range(su, eu):
            p1 = inv_pair_ids[idx_u]
            side1 = inv_side_ids[idx_u]
            C1_x = Xs[p1, 0]
            C1_y = Xs[p1, 1]

            for idx_v in range(sv, ev):
                # For self-rows (u == v), avoid processing both (a,b) and (b,a).
                # This prevents identical node-edges from being generated twice.
                if u == v and idx_v <= idx_u:
                    continue

                p2 = inv_pair_ids[idx_v]
                side2 = inv_side_ids[idx_v]

                if p1 == p2:
                    # reject_self += 1
                    continue  # Do not connect a pair to itself

                C2_x = Xs[p2, 0]
                C2_y = Xs[p2, 1]

                # Fast distance check
                dist = _norm(C1_x - C2_x, C1_y - C2_y)
                if dist < min_side_length or dist > max_side_length:
                    # reject_dist += 1
                    continue

                # Project corners onto the opposite segments
                t_proj_u = _project_point_to_line(
                    C2_x, C2_y, centers[u, 0], centers[u, 1], dirs[u, 0], dirs[u, 1])
                t_proj_v = _project_point_to_line(
                    C1_x, C1_y, centers[v, 0], centers[v, 1], dirs[v, 0], dirs[v, 1])

                # Viable region check for segment u (belonging to Pair 1)
                if side1 == 0:
                    valid_u = _t_in_intervals(
                        Li, Ri, off_LR_i[p1], off_LR_i[p1+1], t_proj_u, 1e-9)
                else:
                    valid_u = _t_in_intervals(
                        Lj, Rj, off_LR_j[p1], off_LR_j[p1+1], t_proj_u, 1e-9)

                if not valid_u:
                    # reject_u += 1
                    continue

                # Viable region check for segment v (belonging to Pair 2)
                if side2 == 0:
                    valid_v = _t_in_intervals(
                        Li, Ri, off_LR_i[p2], off_LR_i[p2+1], t_proj_v, 1e-9)
                else:
                    valid_v = _t_in_intervals(
                        Lj, Rj, off_LR_j[p2], off_LR_j[p2+1], t_proj_v, 1e-9)

                if valid_v:
                    total_edges += 1
                # else:
                #     reject_v += 1

    # ==========================================
    # ALLOCATE ARRAYS
    # ==========================================
    E = np.empty((total_edges, 2), dtype=np.int32)
    E_fill = np.empty(total_edges, dtype=np.float32)

    # ==========================================
    # PASS 2: Compute Fill and Write Edges
    # ==========================================
    w = 0
    for m in range(M):
        u = mutual_rows[m]
        v = mutual_cols[m]

        su = inv_offs[u]
        eu = inv_offs[u+1]
        sv = inv_offs[v]
        ev = inv_offs[v+1]

        for idx_u in range(su, eu):
            p1 = inv_pair_ids[idx_u]
            side1 = inv_side_ids[idx_u]
            C1_x = Xs[p1, 0]
            C1_y = Xs[p1, 1]
            t_anchor_u = Xti[p1] if side1 == 0 else Xtj[p1]

            for idx_v in range(sv, ev):
                # Mirror pass1 logic exactly to keep total_edges and writes aligned.
                if u == v and idx_v <= idx_u:
                    continue

                p2 = inv_pair_ids[idx_v]
                side2 = inv_side_ids[idx_v]

                if p1 == p2:
                    continue

                C2_x = Xs[p2, 0]
                C2_y = Xs[p2, 1]

                dist = _norm(C1_x - C2_x, C1_y - C2_y)
                if dist < min_side_length or dist > max_side_length:
                    continue

                t_proj_u = _project_point_to_line(
                    C2_x, C2_y, centers[u, 0], centers[u, 1], dirs[u, 0], dirs[u, 1])
                t_proj_v = _project_point_to_line(
                    C1_x, C1_y, centers[v, 0], centers[v, 1], dirs[v, 0], dirs[v, 1])

                if side1 == 0:
                    valid_u = _t_in_intervals(
                        Li, Ri, off_LR_i[p1], off_LR_i[p1+1], t_proj_u, 1e-9)
                else:
                    valid_u = _t_in_intervals(
                        Lj, Rj, off_LR_j[p1], off_LR_j[p1+1], t_proj_u, 1e-9)

                if not valid_u:
                    continue

                if side2 == 0:
                    valid_v = _t_in_intervals(
                        Li, Ri, off_LR_i[p2], off_LR_i[p2+1], t_proj_v, 1e-9)
                else:
                    valid_v = _t_in_intervals(
                        Lj, Rj, off_LR_j[p2], off_LR_j[p2+1], t_proj_v, 1e-9)

                if valid_v:
                    # Connection validated! Compute fills.
                    t_anchor_v = Xti[p2] if side2 == 0 else Xtj[p2]

                    fill_u = _covered_fraction_between(
                        U_cov, V_cov, off_UV, u, t_anchor_u, t_proj_u)
                    fill_v = _covered_fraction_between(
                        U_cov, V_cov, off_UV, v, t_anchor_v, t_proj_v)

                    # Graph node format required by your find_quads_from_edges function
                    ua = _nid(p1, side1)
                    ub = _nid(p2, side2)

                    # Canonicalize edge orientation
                    if ua < ub:
                        E[w, 0] = ua
                        E[w, 1] = ub
                    else:
                        E[w, 0] = ub
                        E[w, 1] = ua

                    E_fill[w] = 0.5 * (fill_u + fill_v)
                    w += 1

    # pass1_stats = np.empty(5, dtype=np.int64)
    # pass1_stats[0] = total_edges
    # pass1_stats[1] = reject_self
    # pass1_stats[2] = reject_dist
    # pass1_stats[3] = reject_u
    # pass1_stats[4] = reject_v

    return E, E_fill


@nb.njit(cache=True)
def build_csr_graph(E, E_fill, num_pairs):
    """Converts the edge list into an undirected CSR adjacency list."""
    num_nodes = 2 * num_pairs
    degrees = np.zeros(num_nodes, dtype=np.int32)

    # Edges are undirected, so we count both ways
    for i in range(E.shape[0]):
        degrees[E[i, 0]] += 1
        degrees[E[i, 1]] += 1

    indptr = np.zeros(num_nodes + 1, dtype=np.int32)
    for i in range(num_nodes):
        indptr[i+1] = indptr[i] + degrees[i]

    indices = np.empty(indptr[-1], dtype=np.int32)
    fills = np.empty(indptr[-1], dtype=np.float32)

    pos = indptr[:-1].copy()
    for i in range(E.shape[0]):
        u = E[i, 0]
        v = E[i, 1]
        f = E_fill[i]

        p_u = pos[u]
        indices[p_u] = v
        fills[p_u] = f
        pos[u] += 1

        p_v = pos[v]
        indices[p_v] = u
        fills[p_v] = f
        pos[v] += 1

    return indptr, indices, fills


# --- 2. Ultra-Fast Cycle Finding (Numba) ---

@nb.njit(cache=True)
def find_4_cycles_numba(indptr, indices, edge_fills, num_pairs, average_side_fill):
    """
    Finds length-4 cycles alternating between inter-pair edges and intra-pair jumps.
    Uses a 2-pass (count then fill) approach for zero dynamic memory allocation.
    """
    num_nodes = 2 * num_pairs

    # ==========================================
    # PASS 1: Count exact number of valid quads
    # ==========================================
    count = 0
    for u in range(num_nodes):
        pu = u >> 1
        u_other = u ^ 1  # The opposite side of Pair U

        for i in range(indptr[u], indptr[u+1]):
            a = indices[i]
            pa = a >> 1
            if pa <= pu:
                continue  # Symmetry breaker 1: pu must be the absolute minimum pair ID

            a_ = a ^ 1
            fill_ua = edge_fills[i]

            for j in range(indptr[a_], indptr[a_+1]):
                b = indices[j]
                pb = b >> 1
                if pb == pu or pb == pa:
                    continue

                b_ = b ^ 1
                fill_ab = edge_fills[j]

                for k in range(indptr[b_], indptr[b_+1]):
                    c = indices[k]
                    pc = c >> 1
                    # Symmetry breaker 2: pa < pc ensures we don't traverse the same quad backwards
                    if pc <= pa or pc == pb:
                        continue

                    c_ = c ^ 1
                    fill_bc = edge_fills[k]

                    # Look for the final closing edge: c_ -> u_other
                    found = False
                    fill_cu = 0.0
                    for m in range(indptr[c_], indptr[c_+1]):
                        if indices[m] == u_other:
                            found = True
                            fill_cu = edge_fills[m]
                            break

                    if found:
                        avg_fill = (fill_ua + fill_ab +
                                    fill_bc + fill_cu) * 0.25
                        if avg_fill >= average_side_fill:
                            count += 1

    # ==========================================
    # ALLOCATE: Exact memory for quads
    # ==========================================
    out_quads = np.empty((count, 4), dtype=np.int32)
    out_fills = np.empty(count, dtype=np.float32)

    if count == 0:
        return out_quads, out_fills

    # ==========================================
    # PASS 2: Fill arrays
    # ==========================================
    idx = 0
    for u in range(num_nodes):
        pu = u >> 1
        u_other = u ^ 1

        for i in range(indptr[u], indptr[u+1]):
            a = indices[i]
            pa = a >> 1
            if pa <= pu:
                continue

            a_ = a ^ 1
            fill_ua = edge_fills[i]

            for j in range(indptr[a_], indptr[a_+1]):
                b = indices[j]
                pb = b >> 1
                if pb == pu or pb == pa:
                    continue

                b_ = b ^ 1
                fill_ab = edge_fills[j]

                for k in range(indptr[b_], indptr[b_+1]):
                    c = indices[k]
                    pc = c >> 1
                    if pc <= pa or pc == pb:
                        continue

                    c_ = c ^ 1
                    fill_bc = edge_fills[k]

                    found = False
                    fill_cu = 0.0
                    for m in range(indptr[c_], indptr[c_+1]):
                        if indices[m] == u_other:
                            found = True
                            fill_cu = edge_fills[m]
                            break

                    if found:
                        avg_fill = (fill_ua + fill_ab +
                                    fill_bc + fill_cu) * 0.25
                        if avg_fill >= average_side_fill:
                            # Save the 4 pairs making up the quad
                            out_quads[idx, 0] = pu
                            out_quads[idx, 1] = pa
                            out_quads[idx, 2] = pb
                            out_quads[idx, 3] = pc
                            out_fills[idx] = avg_fill
                            idx += 1

    return out_quads, out_fills


# --- 3. Matrix Pruning (SciPy) ---

def prune_similar_quads(quads, quad_fills, pairs_i, pairs_j, num_total_segments, min_shared_to_drop=8):
    """
    Builds an indicator matrix mapping quads to their segment IDs. 
    Uses matrix multiplication to rapidly find and drop overlapping quads.
    """
    Q = quads.shape[0]
    if Q <= 1:
        return np.arange(Q)

    # Extract all 8 segment IDs for each quad (4 from side 'i', 4 from side 'j')
    seg_i = pairs_i[quads]  # Shape: (Q, 4)
    seg_j = pairs_j[quads]  # Shape: (Q, 4)
    all_segs = np.hstack([seg_i, seg_j])  # Shape: (Q, 8)

    # We flatten this to build the Q x N sparse matrix
    rows = np.repeat(np.arange(Q), 8)
    cols = all_segs.flatten()
    data = np.ones(len(rows), dtype=np.int8)

    # A is a Boolean indicator: A[q, seg] = 1 if segment belongs to quad q
    # We use max pooling basically, dropping duplicates so if a segment appears twice in a quad, it counts once
    A = csr_matrix((data, (rows, cols)), shape=(Q, num_total_segments))
    A.data = np.ones_like(A.data)  # Binarize

    # Overlap Matrix C: C[i, j] = number of shared segments between Quad i and Quad j
    C = A.dot(A.T).toarray()

    # Non-Maximum Suppression
    order = np.argsort(quad_fills)[::-1]  # Sort by fill descending
    keep = []

    while order.size > 0:
        i = order[0]
        keep.append(i)

        # Find any remaining quads that share >= `min_shared_to_drop` segments with the current best
        overlapping_indices = np.where(C[i, order] >= min_shared_to_drop)[0]
        order = np.delete(order, overlapping_indices)

    return np.array(keep, dtype=np.int32)


# --- 4. Main Orchestrator ---

# @profile
# @nb.njit(cache=True)
def generate_quads(
    mutual_rows, mutual_cols,
    inv_offs, inv_pair_ids, inv_side_ids,
    pairs_i, pairs_j,
    Xs, Xti, Xtj,
    centers, dirs,
    U_cov, V_cov, off_UV,
    Li, Ri, off_i,
    Lj, Rj, off_j,
    num_total_segments,
    min_side_length, max_side_length,
    average_side_fill
):
    num_pairs = pairs_i.size

    # 1. Build specific pair-to-pair connections
    E, E_fill = build_edges(
        mutual_rows, mutual_cols,
        inv_offs, inv_pair_ids, inv_side_ids,
        pairs_i, pairs_j,
        Xs, Xti, Xtj,
        centers, dirs,
        U_cov, V_cov, off_UV,
        Li, Ri, off_i,
        Lj, Rj, off_j,
        min_side_length, max_side_length
    )

    logger.debug(
        f"Found {E.shape[0]} valid inter-pair edges after geometric checks")
    # logger.debug(
    #     "build_edges pass1: accepted={} reject_self={} reject_distance={} reject_invalid_u={} reject_invalid_v={}",
    #     int(pass1_stats[0]),
    #     int(pass1_stats[1]),
    #     int(pass1_stats[2]),
    #     int(pass1_stats[3]),
    #     int(pass1_stats[4]),
    # )
    # logger.debug("Pair-to-pair edges generated: {}", E.shape[0])
    # for e_idx in range(E.shape[0]):
    #     node_u = int(E[e_idx, 0])
    #     node_v = int(E[e_idx, 1])
    #     pair_u = node_u >> 1
    #     pair_v = node_v >> 1
    #     logger.debug(
    #         "Pair edge: ({}, {}) -- ({}, {}) (fill={:.6f})",
    #         int(pairs_i[pair_u]),
    #         int(pairs_j[pair_u]),
    #         int(pairs_i[pair_v]),
    #         int(pairs_j[pair_v]),
    #         float(E_fill[e_idx]),
    #     )

    # logger.debug("Converting edge list to CSR format for cycle finding")
    # 2. Build fast CSR Graph
    indptr, indices, edge_fills = build_csr_graph(E, E_fill, num_pairs)

    logger.debug(
        f"CSR graph built with {indptr.size - 1} nodes and {indices.size} edges")
    # 3. Find exactly length-4 cycles (The Quads)
    quad_corners, quad_fills = find_4_cycles_numba(
        indptr, indices, edge_fills, num_pairs, average_side_fill
    )

    # 4. Filter near-duplicates via Matrix Multiplication NMS
    # (If quads share 4+ unique segment IDs, keep only the highest fill)
    # kept_indices = prune_similar_quads(
    #     quad_corners, quad_fills, pairs_i, pairs_j, num_total_segments, min_shared_to_drop=6
    # )

    # final_quad_corners = quad_corners[kept_indices]
    final_quad_corners = quad_corners

    # 5. Extract 2D Coordinates and order CCW
    final_count = final_quad_corners.shape[0]
    quads_points = np.empty((final_count, 4, 2), np.float64)

    for k in range(final_count):
        # Extract the coordinate for each of the 4 corners (pairs)
        quad = np.empty((4, 2), np.float64)
        i0 = final_quad_corners[k, 0]
        i1 = final_quad_corners[k, 1]
        i2 = final_quad_corners[k, 2]
        i3 = final_quad_corners[k, 3]

        quad[0, 0] = Xs[i0, 0]
        quad[0, 1] = Xs[i0, 1]
        quad[1, 0] = Xs[i1, 0]
        quad[1, 1] = Xs[i1, 1]
        quad[2, 0] = Xs[i2, 0]
        quad[2, 1] = Xs[i2, 1]
        quad[3, 0] = Xs[i3, 0]
        quad[3, 1] = Xs[i3, 1]
        quads_points[k] = _order_points_ccw(quad)

    return quads_points, quad_corners
