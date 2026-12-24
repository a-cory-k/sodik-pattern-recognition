import numpy as np
import numba as nb 

@nb.njit(cache=True)
def seed_competition(isd_offsets, ids_all):
    """Mark supporter edges that are mutually supporting (seed mask).

    For each segment index, scan its CSR row (supporters) and set True for an
    edge e=(segment_idx -> supporting_id) iff the reverse (supporting_id -> segment_idx)
    also exists. Used to limit candidates to “corner” seed segments.

    Args:
        isd_offsets: (N+1,) CSR row offsets over ids_all.
        ids_all: Concatenated supporter indices.

    Returns:
        seed_mask: Boolean mask over ids_all of length ids_all.size.
    """
    N = isd_offsets.shape[0] - 1
    seed_mask = np.zeros(ids_all.shape[0], dtype=np.bool_)
    for segment_idx in range(N):
        for supporting_idx in range(isd_offsets[segment_idx], isd_offsets[segment_idx+1]):
            supporting_id = ids_all[supporting_idx]
            for k in range(isd_offsets[supporting_id], isd_offsets[supporting_id+1]):
                if ids_all[k] == segment_idx:
                    seed_mask[supporting_idx] = True
                    break
    return seed_mask

@nb.njit(cache=True)
def compact_by_mask(mask, a0, a1, a2, a3, a4):
    """Compact arrays by boolean mask; preserves relative order.

    Args:
        mask: Boolean array; True rows are kept.
        a{0..3}: 1D arrays of equal length.
        a4: 2D array with matching first dimension.

    Returns:
        Tuple of compacted arrays (b0..b4) matching inputs.
    """
    # first pass: count
    n = 0
    for i in range(mask.size):
        if mask[i]:
            n += 1

    # allocate outputs
    b0 = np.empty(n, a0.dtype)
    b1 = np.empty(n, a1.dtype)
    b2 = np.empty(n, a2.dtype)
    b3 = np.empty(n, a3.dtype)
    b4 = np.empty((n, a4.shape[1]), a4.dtype)  # (n, 2)

    # second pass: fill
    j = 0
    for i in range(mask.size):
        if mask[i]:
            b0[j] = a0[i]
            b1[j] = a1[i]
            b2[j] = a2[i]
            b3[j] = a3[i]
            b4[j] = a4[i]
            j += 1
    return b0, b1, b2, b3, b4


@nb.njit(cache=True)
def compact_intersection_csr_nb(
    keep_mask: np.ndarray,                       # bool (N,)
    pairs_i: np.ndarray, pairs_j: np.ndarray,    # (N,)
    # X: (N, Dxy), Xti/Xtj: (N,)
    X: np.ndarray, Xti: np.ndarray, Xtj: np.ndarray,
    offs_i: np.ndarray, L_i_all: np.ndarray, R_i_all: np.ndarray,  # CSR for i-side
    offs_j: np.ndarray, L_j_all: np.ndarray, R_j_all: np.ndarray,  # CSR for j-side
    T_lims_i: np.ndarray, T_lims_j: np.ndarray   # (N, Di), (N, Dj) e.g. (N,4)
):
    """Compact per-pair data and two CSRs to kept rows; Numba version.

    Args:
        keep_mask: Boolean (N,) per-pair keep flags.
        pairs_i, pairs_j: Pair indices.
        X, Xti, Xtj: Per-pair geometry arrays.
        offs_i, L_i_all, R_i_all: CSR for i-side.
        offs_j, L_j_all, R_j_all: CSR for j-side.
        T_lims_i, T_lims_j: Per-pair limits.

    Returns:
        Compacted tuples (pairs_i, pairs_j, X, Xti, Xtj, L_i, R_i, offs_i,
        L_j, R_j, offs_j, T_lims_i, T_lims_j) with only kept pairs.
    """
    N = keep_mask.shape[0]
    # ---------- pass 1: count kept items and total CSR lengths ----------
    new_M = 0
    total_i = 0
    total_j = 0
    for p in range(N):
        if keep_mask[p]:
            new_M += 1
            total_i += (offs_i[p+1] - offs_i[p])
            total_j += (offs_j[p+1] - offs_j[p])

    # ---------- allocate compact outputs ----------
    pairs_i_new = np.empty(new_M, pairs_i.dtype)
    pairs_j_new = np.empty(new_M, pairs_j.dtype)

    # X may be 1D or 2D; in your code it's typically (N,2)
    if X.ndim == 2:
        X_new = np.empty((new_M, X.shape[1]), X.dtype)
    else:
        X_new = np.empty(new_M, X.dtype)

    Xti_new = np.empty(new_M, Xti.dtype)
    Xtj_new = np.empty(new_M, Xtj.dtype)

    T_lims_i_new = np.empty((new_M, T_lims_i.shape[1]), T_lims_i.dtype)
    T_lims_j_new = np.empty((new_M, T_lims_j.shape[1]), T_lims_j.dtype)

    # counts per kept row (for prefix sums)
    counts_i = np.empty(new_M, np.int32)
    counts_j = np.empty(new_M, np.int32)

    # ---------- pass 2: fill 1: per-row values + counts ----------
    k = 0  # index in new (compacted) arrays
    for p in range(N):
        if keep_mask[p]:
            pairs_i_new[k] = pairs_i[p]
            pairs_j_new[k] = pairs_j[p]
            if X.ndim == 2:
                X_new[k, :] = X[p, :]
            else:
                X_new[k] = X[p]
            Xti_new[k] = Xti[p]
            Xtj_new[k] = Xtj[p]
            T_lims_i_new[k, :] = T_lims_i[p, :]
            T_lims_j_new[k, :] = T_lims_j[p, :]

            counts_i[k] = offs_i[p+1] - offs_i[p]
            counts_j[k] = offs_j[p+1] - offs_j[p]
            k += 1

    # ---------- build CSR offsets by prefix sums ----------
    offs_i_new = np.empty(new_M + 1, np.int32)
    offs_j_new = np.empty(new_M + 1, np.int32)
    offs_i_new[0] = 0
    offs_j_new[0] = 0
    for t in range(new_M):
        offs_i_new[t+1] = offs_i_new[t] + counts_i[t]
        offs_j_new[t+1] = offs_j_new[t] + counts_j[t]

    # Sanity: total lengths match
    # (Numba has no asserts in nopython; we trust our counters)

    L_i_new = np.empty(offs_i_new[-1], L_i_all.dtype)
    R_i_new = np.empty(offs_i_new[-1], R_i_all.dtype)
    L_j_new = np.empty(offs_j_new[-1], L_j_all.dtype)
    R_j_new = np.empty(offs_j_new[-1], R_j_all.dtype)

    # ---------- pass 3: fill 2: copy CSR payloads ----------
    write_i = 0
    write_j = 0
    k = 0
    for p in range(N):
        if keep_mask[p]:
            # i-side copy
            a = offs_i[p]
            b = offs_i[p+1]
            n = b - a
            for u in range(n):
                L_i_new[write_i + u] = L_i_all[a + u]
                R_i_new[write_i + u] = R_i_all[a + u]
            write_i += n

            # j-side copy
            a2 = offs_j[p]
            b2 = offs_j[p+1]
            n2 = b2 - a2
            for u in range(n2):
                L_j_new[write_j + u] = L_j_all[a2 + u]
                R_j_new[write_j + u] = R_j_all[a2 + u]
            write_j += n2

            k += 1

    return (pairs_i_new, pairs_j_new,
            X_new, Xti_new, Xtj_new,
            L_i_new, R_i_new, offs_i_new,
            L_j_new, R_j_new, offs_j_new,
            T_lims_i_new, T_lims_j_new)
