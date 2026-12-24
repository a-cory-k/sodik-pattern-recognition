import numpy as np
import numba as nb

from loguru import logger

DEBUG_LOG = True
DEBUGGED_I = 0


@nb.njit(cache=True, fastmath=False)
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


@nb.njit(cache=True, inline="always")
def _find_edge(i, j, ids_offsets, ids_all):
    # binary search in sorted row ids_all[lo:hi)
    lo = ids_offsets[i]
    hi = ids_offsets[i+1]
    left, right = lo, hi
    while left < right:
        mid = (left + right) // 2
        v = ids_all[mid]
        if v < j:
            left = mid + 1
        else:
            right = mid
    if left < hi and ids_all[left] == j:
        return left
    return -1


@nb.njit(cache=True, inline="always")
def triu_index(a, b, N):
    if a > b:
        t = a
        a = b
        b = t
    # k = sum_{r=0}^{a-1} (N-1-r) + (b-a-1)
    return a * (2*N - a - 1) // 2 + (b - a - 1)


@nb.njit(cache=True, fastmath=False)
def _gather_candidates_for_i(
    i: int, p1s: np.ndarray, p2s: np.ndarray,
    # centers (N,2), unit dirs (N,2)
    centers: np.ndarray, dirs: np.ndarray, normals: np.ndarray,
    offsets_intervals: np.ndarray, L_all: np.ndarray, R_all: np.ndarray,
    cos_max: float, cos_min: float
):
    """
    Candidates (i, j) must:
      1) pass the angle gate: cos_max <= |dot(U[i], U[j])| <= cos_min
      2) have intersection (ti, tj) inside precomputed coverage intervals of i and j.

    Returns: cand_idx, ti_list, tj_list  (length K)
    """
    N = centers.shape[0]
    dir_i = dirs[i]
    center_i = centers[i]
    normal_i = normals[i]

    cand_idx = np.empty(N-1, np.int32)
    cand_dist = np.empty(N-1, np.float64)
    ti_list = np.empty(N-1, np.float64)
    tj_list = np.empty(N-1, np.float64)
    cnt = 0

    for j in range(N):
        if j == i:
            continue

        dir_j = dirs[j]
        center_j = centers[j]

        # angle gate (exactly like your earlier code)
        d = dir_i[0]*dir_j[0] + dir_i[1]*dir_j[1]
        ad = d if d >= 0.0 else -d
        if not (ad >= cos_max and ad <= cos_min):
            continue

        # intersection of infinite lines through centers
        den = dir_i[0]*dir_j[1] - dir_i[1]*dir_j[0]  # cross(U[i], U[j])

        rx = center_j[0] - center_i[0]
        ry = center_j[1] - center_i[1]
        ti = (rx*dir_j[1] - ry*dir_j[0]) / den   # cross(r, U[j]) / den
        tj = (rx*dir_i[1] - ry*dir_i[0]) / den   # cross(r, U[i]) / den

        # membership in coverage intervals (CSR)
        ai = offsets_intervals[i]
        bi = offsets_intervals[i+1]
        aj = offsets_intervals[j]
        bj = offsets_intervals[j+1]

        if not _t_in_intervals(L_all, R_all, ai, bi, ti, 1e-6):
            continue
        if not _t_in_intervals(L_all, R_all, aj, bj, tj, 1e-6):
            continue
        # distance from p1[j] to line of i
        d1 = p1s[j] - center_i
        d2 = p2s[j] - center_i
        s1 = d1[0]*normal_i[0] + d1[1]*normal_i[1]
        s2 = d2[0]*normal_i[0] + d2[1]*normal_i[1]

        # points are on the opposite sides of the line -> segment crosses the line
        # distance is zero (unsigned)
        if s1 * s2 < 0.0:
            distance = 0.0
        else:
            # keep the sign of the side: positive if both projections > 0,
            # negative if both < 0. Use the smaller absolute projection (closest
            # end to the line) but preserve sign so we can tell which side the
            # segment lies on. If both are exactly zero, distance will be 0.0.

            # If one point is on the line (0.0), push it slightly to the side of the other point
            eps = 1e-9
            if abs(s1) < 1e-12:
                if s2 > 0:
                    distance = eps
                elif s2 < 0:
                    distance = -eps
                else:
                    distance = 0.0
            elif abs(s2) < 1e-12:
                if s1 > 0:
                    distance = eps
                elif s1 < 0:
                    distance = -eps
                else:
                    distance = 0.0
            elif s1 > 0.0:
                distance = min(abs(s1), abs(s2))
            else:
                # s1 < 0.0
                distance = -min(abs(s1), abs(s2))

        cand_idx[cnt] = j
        cand_dist[cnt] = distance
        ti_list[cnt] = ti
        tj_list[cnt] = tj
        cnt += 1

    return cand_idx[:cnt], cand_dist[:cnt], ti_list[:cnt], tj_list[:cnt]


@nb.njit(cache=True, fastmath=False)
def _build_blocking_graph_for_i_on_j_axis(
    cand_idx: np.ndarray, cand_dist: np.ndarray, lens: np.ndarray,
    support_offsets: np.ndarray, support_indices: np.ndarray,
    parent_ids: np.ndarray, debug_log: bool = False
):
    """
    Returns CSR_in for the per-i candidate graph over nodes 0..K-1.
    Edge a <- b  iff  candidate k=idx[b] blocks j=idx[a] measured on j's axis.
    """
    K = cand_idx.shape[0]
    outdeg = np.zeros(K, np.int32)
    indeg = np.zeros(K, np.int32)

    # Pass 1: count outdegrees
    for b in range(K):  # k
        k = cand_idx[b]
        parent_k = parent_ids[k]
        dist_k = cand_dist[b]
        # if debug_log:
        #     logger.debug(f"Evaluating blocker k={k}, dist={dist_k}")

        for a in range(K):  # j
            if a == b:
                continue

            j = cand_idx[a]
            parent_j = parent_ids[j]
            dist_j = cand_dist[a]

            # Virtual siblings never block each other.
            if parent_k == parent_j:
                continue
            # if debug_log:
            #     logger.debug(
            #         f"   Evaluating blockee j={j}, dist={dist_j:.3f}")

            # 1. If k is on the opposite side of the line from j (and neither is
            # zero), it cannot block.
            if (abs(dist_k) > 1e-9 and abs(dist_j) > 1e-9) and (dist_k * dist_j < 0.0):
                continue

            # 2. If k is strictly further (by absolute distance), it cannot block
            if abs(dist_k) > abs(dist_j) + 1e-9:
                continue

            # 3. If absolute distances are equal (within epsilon), check lengths
            if abs(abs(dist_k) - abs(dist_j)) <= 1e-9:
                if lens[k] <= lens[j]:
                    # k is not longer, so it doesn't block j
                    continue

            # Check mutual support
            # k in S(j)?
            if _find_edge(j, parent_k, support_offsets, support_indices) == -1:
                # if debug_log:
                #     logger.debug(
                #         f".    Support check failed: parent(k)={parent_k} not in S(j={j})")
                continue
            # j in S(k)?
            if _find_edge(k, parent_j, support_offsets, support_indices) == -1:
                # if debug_log:
                #     logger.debug(
                #         f".    Support check failed: parent(j)={parent_j} not in S(k={k})")
                continue
            # if debug_log:
            #     logger.debug(f".    Blocked j={j}")

            outdeg[b] += 1
    # build CSR_out
    rowptr_out = np.empty(K+1, np.int32)
    rowptr_out[0] = 0
    for u in range(K):
        rowptr_out[u+1] = rowptr_out[u] + outdeg[u]
    col_out = np.empty(rowptr_out[K], np.int32)

    cur = rowptr_out[:-1].copy()

    # Pass 2: fill edges
    for b in range(K):  # k
        k = cand_idx[b]
        parent_k = parent_ids[k]
        dist_k = cand_dist[b]

        for a in range(K):  # j
            if a == b:
                continue

            j = cand_idx[a]
            parent_j = parent_ids[j]
            dist_j = cand_dist[a]

            # Virtual siblings never block each other.
            if parent_k == parent_j:
                continue

            # 1. If k is on the opposite side of the line from j (and neither is
            # zero), it cannot block.
            if (abs(dist_k) > 1e-9 and abs(dist_j) > 1e-9) and (dist_k * dist_j < 0.0):
                continue

            # 2. If k is strictly further (by absolute distance), it cannot block
            if abs(dist_k) > abs(dist_j) + 1e-9:
                continue

            # 3. If absolute distances are equal (within epsilon), check lengths
            if abs(abs(dist_k) - abs(dist_j)) <= 1e-9:
                if lens[k] <= lens[j]:
                    continue

            if _find_edge(j, parent_k, support_offsets, support_indices) == -1:
                continue
            if _find_edge(k, parent_j, support_offsets, support_indices) == -1:
                continue

            # Edge k -> j (k blocks j)
            pos = cur[b]
            col_out[pos] = a
            cur[b] += 1
            indeg[a] += 1

    # if debug_log:
    #     logger.debug("Generated edges (k blocks j) (k -> j):")
    #     for b in range(K):
    #         k = cand_idx[b]
    #         for idx in range(rowptr_out[b], rowptr_out[b+1]):
    #             a = col_out[idx]
    #             j = cand_idx[a]
    #             logger.debug(f"{k} -> {j}")

    return rowptr_out, col_out, indeg


UNKNOWN, ACC, REJ = 0, 1, 2
EV_ACCEPT, EV_REJECT = 1, 2


@nb.njit(cache=True, fastmath=False)
def _kernel_per_i_using_out(rowptr_out: np.ndarray, col_out: np.ndarray, remain: np.ndarray):
    K = remain.shape[0]
    state = np.zeros(K, np.int8)
    qn = np.empty(2*K, np.int32)
    qt = np.empty(2*K, np.int8)
    h = 0
    t = 0

    # seed: no blockers → ACCEPT
    for v in range(K):
        if remain[v] == 0:
            state[v] = ACC
            qn[t] = v
            qt[t] = EV_ACCEPT
            t += 1

    while h < t:
        v = qn[h]
        ev = qt[h]
        h += 1
        s = rowptr_out[v]
        e = rowptr_out[v+1]

        if ev == EV_ACCEPT:
            # accepting v rejects everyone v blocks (out-neighbors)
            for idx in range(s, e):
                y = col_out[idx]
                if state[y] == UNKNOWN:
                    state[y] = REJ
                    qn[t] = y
                    qt[t] = EV_REJECT
                    t += 1
        else:
            # rejecting v removes its blocking effect on its blockees
            for idx in range(s, e):
                x = col_out[idx]
                if state[x] == UNKNOWN:
                    remain[x] -= 1
                    if remain[x] == 0:
                        state[x] = ACC
                        qn[t] = x
                        qt[t] = EV_ACCEPT
                        t += 1

    return state


# ---- Top-level: per-i accepted set symmetry later ----
@nb.njit(parallel=True, cache=True, fastmath=False)
def accepted_for_all_i(p1s: np.ndarray, p2s: np.ndarray,
                       centers: np.ndarray, dirs: np.ndarray, normals: np.ndarray, lens: np.ndarray,
                       support_indices: np.ndarray, support_offsets: np.ndarray,
                       L_all: np.ndarray, R_all: np.ndarray, offsets_intervals: np.ndarray,
                       parent_ids: np.ndarray,
                       band_half_width: float,
                       support_angle_tol: float,
                       max_angle: float,
                       min_angle: float
                       ):
    """
    For each i:
      - build candidates j with your angle+band test (relative to i),
      - build blockers graph using your blockage predicate,
      - run kernel to get A_i.
    Returns a CSR of accepted j for each i: (rowptr_acc, cols_acc),
    plus aligned ti/tj for each (i,j) that was accepted.
    """
    N = centers.shape[0]

    # Pass 1: count accepted per i (we’ll build then fill; to avoid 2x kernel runs,
    # we do a compact fill in-place per i, not fully parallel-friendly – but we keep prange at i-level.)
    counts = np.zeros(N, np.int32)

    cos_max = np.cos(max_angle)
    cos_min = np.cos(min_angle)

    # First run: only counts (to size the CSR)
    for i in nb.prange(N):
        # gather candidates
        # if i == DEBUGGED_I:
        #     logger.debug(f"Gathering candidates for i={i}")
        cand_idx, cand_dist, ti_list, tj_list = _gather_candidates_for_i(
            i, p1s, p2s,
            centers, dirs, normals,
            offsets_intervals, L_all, R_all,
            cos_max, cos_min
        )
        K = cand_idx.shape[0]
        if K == 0:
            continue

        # candidates = ""
        # for idx in cand_idx:
        #     candidates += f"{idx} "
        # if i == DEBUGGED_I:
        #     logger.debug(f"Candidates: {K} [{candidates[:-1]}]")

        # blockers graph per i
        rowptr_in, col_in, remain = _build_blocking_graph_for_i_on_j_axis(
            cand_idx, cand_dist, lens,
            support_offsets, support_indices, parent_ids, i == DEBUGGED_I
        )

        state = _kernel_per_i_using_out(rowptr_in, col_in, remain)

        # count accepted
        c = 0
        for u in range(K):
            if state[u] == ACC:
                c += 1
        counts[i] = c

    # Build CSR
    rowptr_acc = np.empty(N+1, np.int32)
    rowptr_acc[0] = 0
    for i in range(N):
        rowptr_acc[i+1] = rowptr_acc[i] + counts[i]

    Ktot = int(rowptr_acc[N])
    cols_acc = np.empty(Ktot, np.int32)
    ti_acc = np.empty(Ktot, np.float64)
    tj_acc = np.empty(Ktot, np.float64)

    # Second run: fill CSR
    write_ptr = rowptr_acc[:-1].copy()

    for i in nb.prange(N):
        cand_idx, cand_dist, ti_list, tj_list = _gather_candidates_for_i(
            i, p1s, p2s, centers, dirs, normals,
            offsets_intervals, L_all, R_all,
            cos_max, cos_min
        )
        K = cand_idx.shape[0]
        if K == 0:
            continue

        rowptr_in, col_in, remain = _build_blocking_graph_for_i_on_j_axis(
            cand_idx, cand_dist, lens,
            support_offsets, support_indices, parent_ids
        )
        state = _kernel_per_i_using_out(rowptr_in, col_in, remain)

        wp = write_ptr[i]
        for u in range(K):
            if state[u] == ACC:
                cols_acc[wp] = cand_idx[u]   # accepted j for i
                ti_acc[wp] = ti_list[u]
                tj_acc[wp] = tj_list[u]
                wp += 1
        write_ptr[i] = wp

    return rowptr_acc, cols_acc, ti_acc, tj_acc


@nb.njit(cache=True)
def symmetric_pairs_from_Ai(rowptr_acc, cols_acc, ti_acc, tj_acc):
    N = rowptr_acc.shape[0] - 1

    # counts[i] counts pairs where segment i is the FIRST segment (i < j)
    counts = np.zeros(N, np.int32)

    # NEW: seg_pair_counts[k] counts TOTAL pairs segment k belongs to (either as i or j)
    seg_pair_counts = np.zeros(N, np.int32)

    # ==========================================
    # PASS 1: Count symmetric pairs & segment degrees
    # ==========================================
    for i in range(N):
        a = rowptr_acc[i]
        b = rowptr_acc[i+1]
        for p in range(a, b):
            j = cols_acc[p]
            if i < j:
                # scan A_j row to see if i is there
                aj = rowptr_acc[j]
                bj = rowptr_acc[j+1]
                present = False
                for q in range(aj, bj):
                    if cols_acc[q] == i:
                        present = True
                        break
                if present:
                    counts[i] += 1
                    # NEW: Both segments i and j are part of this new pair
                    seg_pair_counts[i] += 1
                    seg_pair_counts[j] += 1

    # ==========================================
    # ALLOCATE: Exact memory for both outputs
    # ==========================================
    offs = np.empty(N+1, np.int32)
    offs[0] = 0
    for i in range(N):
        offs[i+1] = offs[i] + counts[i]

    P = offs[N]
    pairs_i = np.empty(P, np.int32)
    pairs_j = np.empty(P, np.int32)
    t_i = np.empty(P, np.float64)
    t_j = np.empty(P, np.float64)

    # NEW: Allocate Inverse Index Arrays
    inv_offs = np.empty(N+1, np.int32)
    inv_offs[0] = 0
    for i in range(N):
        inv_offs[i+1] = inv_offs[i] + seg_pair_counts[i]

    # Total items in inverse index is exactly 2 * P
    inv_pair_ids = np.empty(P * 2, np.int32)
    inv_side_ids = np.empty(P * 2, np.int8)

    # ==========================================
    # PASS 2: Fill both structures simultaneously
    # ==========================================
    cur = offs[:-1].copy()
    inv_cur = inv_offs[:-1].copy()

    for i in range(N):
        a = rowptr_acc[i]
        b = rowptr_acc[i+1]
        for p in range(a, b):
            j = cols_acc[p]
            if i < j:
                aj = rowptr_acc[j]
                bj = rowptr_acc[j+1]
                qfound = -1
                for q in range(aj, bj):
                    if cols_acc[q] == i:
                        qfound = q
                        break
                if qfound >= 0:
                    pos = cur[i]
                    pairs_i[pos] = i
                    pairs_j[pos] = j
                    t_i[pos] = ti_acc[p]
                    t_j[pos] = tj_acc[p]
                    cur[i] += 1

                    # NEW: Fill Inverse Index for Segment i
                    # segment i is side 0 ('i') of pair `pos`
                    idx_i = inv_cur[i]
                    inv_pair_ids[idx_i] = pos
                    inv_side_ids[idx_i] = 0
                    inv_cur[i] += 1

                    # NEW: Fill Inverse Index for Segment j
                    # segment j is side 1 ('j') of pair `pos`
                    idx_j = inv_cur[j]
                    inv_pair_ids[idx_j] = pos
                    inv_side_ids[idx_j] = 1
                    inv_cur[j] += 1

    return pairs_i, pairs_j, t_i, t_j, inv_offs, inv_pair_ids, inv_side_ids
