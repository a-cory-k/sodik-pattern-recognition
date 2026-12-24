from collections import deque
from numba import njit, prange
import numpy as np
from loguru import logger
from line_profiler import profile

from .fill_intervals import extract_intervals_and_area
from .interval_helpers import merge_sorted_intervals


@njit(cache=True)
def _intersect_1d(s1, e1, s2, e2):
    s = max(s1, s2)
    e = min(e1, e2)
    if s <= e:
        return True, s, e
    return False, 0.0, 0.0


@njit(cache=True)
def apply_event_to_bins(interval_idx, kind, bin_counts, start_bins, end_bins):
    """
    Applies +1 (ENTRY) or -1 (EXIT) to the atomic bins.
    Returns True if the macroscopic U/V coverage changed shape.
    """
    coverage_changed = False
    start_idx = start_bins[interval_idx]
    end_idx = end_bins[interval_idx]

    for j in range(start_idx, end_idx):
        old_val = bin_counts[j]
        bin_counts[j] += kind
        if (old_val == 0 and bin_counts[j] > 0) or (old_val > 0 and bin_counts[j] == 0):
            coverage_changed = True

    return coverage_changed


@njit(cache=True)
def extract_uv_coverage(bin_counts, atomic_edges, U_out, V_out, M):
    """
    Scans the atomic bins to extract contiguous geometric segments.
    Uses explicit bounds M to avoid processing the whole hoisted buffer.
    """
    in_coverage = False
    uv_count = 0

    for j in range(M):
        if bin_counts[j] > 0 and not in_coverage:
            U_out[uv_count] = atomic_edges[j]
            in_coverage = True
        elif bin_counts[j] == 0 and in_coverage:
            V_out[uv_count] = atomic_edges[j]
            in_coverage = False
            uv_count += 1

    if in_coverage:
        V_out[uv_count] = atomic_edges[M]
        uv_count += 1

    return uv_count


@njit(cache=True)
def _emit_events(start_ang, end_ang, seg_idx, interval_idx,
                 event_phi, event_kind, event_inv_idx, ev_cnt):
    """
    Normalizes a valid 1D interval back to [-pi, pi], splits if crossing seam.
    Now binds to an interval_idx pointer rather than duplicating smin/smax.
    """
    while start_ang > np.pi:
        start_ang -= 2 * np.pi
        end_ang -= 2 * np.pi
    while start_ang < -np.pi:
        start_ang += 2 * np.pi
        end_ang += 2 * np.pi

    if end_ang > np.pi:
        event_phi[ev_cnt] = start_ang
        event_kind[ev_cnt] = 1
        event_inv_idx[ev_cnt] = interval_idx
        ev_cnt += 1
        event_phi[ev_cnt] = np.pi
        event_kind[ev_cnt] = -1
        event_inv_idx[ev_cnt] = interval_idx
        ev_cnt += 1
        event_phi[ev_cnt] = -np.pi
        event_kind[ev_cnt] = 1
        event_inv_idx[ev_cnt] = interval_idx
        ev_cnt += 1
        event_phi[ev_cnt] = end_ang - 2*np.pi
        event_kind[ev_cnt] = -1
        event_inv_idx[ev_cnt] = interval_idx
        ev_cnt += 1
    else:
        event_phi[ev_cnt] = start_ang
        event_kind[ev_cnt] = 1
        event_inv_idx[ev_cnt] = interval_idx
        ev_cnt += 1
        event_phi[ev_cnt] = end_ang
        event_kind[ev_cnt] = -1
        event_inv_idx[ev_cnt] = interval_idx
        ev_cnt += 1

    return ev_cnt


@njit(cache=True)
def build_cell_sweep_events(
    cell_center,
    p1s,
    p2s,
    dirs,
    normals,
    band_half_width,
    max_distance,
    angle_tol,
    min_angular_span,
    # debug=False
):
    N = p1s.shape[0]
    max_dist_sq = max_distance * max_distance

    # A single segment can generate up to 2 intervals (straddle/dual sweep),
    # and each interval can be split at the seam. That's 4 pairs -> 8 events per segment max.
    max_events = N * 8
    event_phi = np.empty(max_events, dtype=np.float64)
    # 1 for ENTRY, -1 for EXIT
    event_kind = np.empty(max_events, dtype=np.int8)
    # Tracks which segment
    event_sidx = np.empty(max_events, dtype=np.int32)
    # Inverse mapping to the original interval index for quick access to U/V bounds without duplication
    # Pointer to spatial interval
    event_inv_idx = np.empty(max_events, dtype=np.int32)

    # Registry for unique physical intervals
    max_intervals = N * 2
    inv_smin = np.empty(max_intervals, dtype=np.float64)
    inv_smax = np.empty(max_intervals, dtype=np.float64)

    ev_cnt = 0
    inv_cnt = 0

    for i in range(N):
        # 1. Translate points relative to cell center
        v1_x = p1s[i, 0] - cell_center[0]
        v1_y = p1s[i, 1] - cell_center[1]
        v2_x = p2s[i, 0] - cell_center[0]
        v2_y = p2s[i, 1] - cell_center[1]

        # Quick bounding box check to skip segments that are too far from the cell center.
        if min(v1_x, v2_x) > max_distance or max(v1_x, v2_x) < -max_distance:
            continue
        if min(v1_y, v2_y) > max_distance or max(v1_y, v2_y) < -max_distance:
            continue

        # 2. Perpendicular distance check (using precomputed normal)
        d = abs(v1_x * normals[i, 0] + v1_y * normals[i, 1])
        if d > max_distance:
            continue

        # 3. Parametric Circle Clipping
        v_x = v2_x - v1_x
        v_y = v2_y - v1_y

        a = v_x*v_x + v_y*v_y

        # We assume that segments have non-zero length, this is not needed and
        # that assumption should be mentioned in the docs
        # if a < 1e-12:  # Degenerate point segment
        #     continue

        b = 2.0 * (v1_x*v_x + v1_y*v_y)
        c = (v1_x*v1_x + v1_y*v1_y) - max_dist_sq

        discriminant = b*b - 4*a*c
        # If the discriminant is negative, the line does not intersect the circle, so we skip it.
        if discriminant < 0:
            continue

        sqrt_disc = np.sqrt(discriminant)
        t1 = (-b - sqrt_disc) / (2*a)
        t2 = (-b + sqrt_disc) / (2*a)

        t_start = max(0.0, t1)
        t_end = min(1.0, t2)
        if t_start > t_end:
            continue

        # Apply clipping bounds
        cv1_x = v1_x + t_start * v_x
        cv1_y = v1_y + t_start * v_y
        cv2_x = v1_x + t_end * v_x
        cv2_y = v1_y + t_end * v_y

        # 4. Straddle Check
        is_straddling = False
        if d <= band_half_width:
            # Are endpoints on different sides of the center projection?
            dot1 = cv1_x * dirs[i, 0] + cv1_y * dirs[i, 1]
            dot2 = cv2_x * dirs[i, 0] + cv2_y * dirs[i, 1]
            if dot1 * dot2 <= 0.0:
                is_straddling = True

        # 5. Base Angles & Interval Widths
        dist1 = np.sqrt(cv1_x*cv1_x + cv1_y*cv1_y)
        dist2 = np.sqrt(cv2_x*cv2_x + cv2_y*cv2_y)

        th1 = np.pi / \
            2.0 if dist1 <= band_half_width else np.arcsin(
                band_half_width / dist1)
        th2 = np.pi / \
            2.0 if dist2 <= band_half_width else np.arcsin(
                band_half_width / dist2)

        # 6. The "Unrolled" Angles Setup
        ang1 = np.arctan2(cv1_y, cv1_x)
        ang2 = np.arctan2(cv2_y, cv2_x)

        # Wrap ang2 to be adjacent to ang1
        diff = ang2 - ang1
        if diff > np.pi:
            ang2 -= 2*np.pi
        elif diff < -np.pi:
            ang2 += 2*np.pi

        # if not straddling we would look for intersection,
        # but if thetas aren't enough to connect them, we can skip right away
        if not is_straddling and abs(ang2 - ang1) > (th1 + th2 + 1e-9):
            continue

        p1_s, p1_e = ang1 - th1, ang1 + th1
        p2_s, p2_e = ang2 - th2, ang2 + th2

        # Segment orientation psi (wrapped to be near ang1)
        psi = np.arctan2(dirs[i, 1], dirs[i, 0])
        while psi - ang1 > np.pi:
            psi -= 2*np.pi
        while psi - ang1 < -np.pi:
            psi += 2*np.pi

        # 7. Intersections & Event Emission
        # We loop k from -2 to 2 to test all potential overlapping orientation lobes
        # (psi + k*pi) in the unrolled 1D space without needing to wrap the P intervals.

        # if debug:
        #     logger.debug(
        #         f"Segment {i} was admitted: d={d:.2f}, ang1={np.rad2deg(ang1):.2f}, ang2={np.rad2deg(ang2):.2f}, th1={np.rad2deg(th1):.2f}, th2={np.rad2deg(th2):.2f}, psi={np.rad2deg(psi):.2f}, beta={np.rad2deg(angle_tol):.2f}, straddling={is_straddling}")

        if is_straddling:
            # Register spatial intervals ONCE before evaluating multiple phi hits
            idx_1 = inv_cnt
            inv_smin[idx_1] = 0.0
            inv_smax[idx_1] = dist1
            inv_cnt += 1
            idx_2 = inv_cnt
            inv_smin[idx_2] = 0.0
            inv_smax[idx_2] = dist2
            inv_cnt += 1

            for k in range(-2, 3):
                psi_k = psi + k * np.pi
                psi_s = psi_k - angle_tol
                psi_e = psi_k + angle_tol

                hit1, s1, e1 = _intersect_1d(p1_s, p1_e, psi_s, psi_e)
                # if hit1 and (e1 - s1) >= min_angular_span:
                if hit1:
                    ev_cnt = _emit_events(
                        s1, e1, i, idx_1, event_phi, event_kind, event_inv_idx, ev_cnt)

                hit2, s2, e2 = _intersect_1d(p2_s, p2_e, psi_s, psi_e)
                # if hit2 and (e2 - s2) >= min_angular_span:
                if hit2:
                    ev_cnt = _emit_events(
                        s2, e2, i, idx_2, event_phi, event_kind, event_inv_idx, ev_cnt)
        else:
            hit_p, p_s, p_e = _intersect_1d(p1_s, p1_e, p2_s, p2_e)
            if hit_p:
                idx_p = inv_cnt
                inv_smin[idx_p] = min(dist1, dist2)
                inv_smax[idx_p] = max(dist1, dist2)
                inv_cnt += 1

                for k in range(-2, 3):
                    psi_k = psi + k * np.pi
                    psi_s = psi_k - angle_tol
                    psi_e = psi_k + angle_tol

                    hit_final, s_final, e_final = _intersect_1d(
                        p_s, p_e, psi_s, psi_e)
                    # if hit_final and (e_final - s_final) >= min_angular_span:
                    if hit_final:
                        # if debug:
                        #     logger.debug(
                        #         f"  Hit at psi_k={np.rad2deg(psi_k):.2f} with interval [{np.rad2deg(s_final):.2f}, {np.rad2deg(e_final):.2f}] for segment {i}")
                        ev_cnt = _emit_events(
                            s_final, e_final, i, idx_p, event_phi, event_kind, event_inv_idx, ev_cnt)

    return (event_phi[:ev_cnt],
            event_kind[:ev_cnt],
            event_sidx[:ev_cnt],
            event_inv_idx[:ev_cnt],
            inv_smin[:inv_cnt],
            inv_smax[:inv_cnt])


@njit(cache=True)
def extract_top_k_peaks(
    cell_phis,
    cell_scores,
    num_plateaus,
    top_k,
    min_angular_dist,
    out_phis,
    out_scores,
    cell_idx,
):
    if num_plateaus == 0:
        return 0

    # Max possible peaks is num_plateaus
    peak_indices = np.empty(num_plateaus, dtype=np.int32)
    peak_count = 0

    # 1. Find all local maxima
    if num_plateaus == 1:
        if cell_scores[0] > 1e-9:
            peak_indices[0] = 0
            peak_count = 1
    else:
        for p in range(num_plateaus):
            prev_p = (p - 1 + num_plateaus) % num_plateaus
            next_p = (p + 1) % num_plateaus

            val = cell_scores[p]
            # Must be > 0 and a local maxima
            # Strict > for prev and >= for next safely handles flat adjacent ties
            if val > 1e-9 and val > cell_scores[prev_p] and val >= cell_scores[next_p]:
                peak_indices[peak_count] = p
                peak_count += 1

        # Fallback: if no distinct peaks found (perfectly flat circular coverage)
        if peak_count == 0:
            best_flat_idx = np.argmax(cell_scores[:num_plateaus])
            if cell_scores[best_flat_idx] > 1e-9:
                peak_indices[0] = best_flat_idx
                peak_count = 1

    if peak_count == 0:
        return 0

    # 2. Extract and sort peaks descending
    p_scores = np.empty(peak_count, dtype=np.float64)
    for j in range(peak_count):
        p_scores[j] = cell_scores[peak_indices[j]]

    sort_idx = np.argsort(p_scores)

    # 3. Non-Maximum Suppression (NMS) Selection
    selected_count = 0

    for j in range(peak_count):
        if selected_count >= top_k:
            break

        # Read from end of sort_idx to get descending max values
        best_idx = peak_indices[sort_idx[peak_count - 1 - j]]
        cand_phi = cell_phis[best_idx]
        cand_score = cell_scores[best_idx]

        # Check against already selected peaks (Circular distance)
        suppressed = False
        for s in range(selected_count):
            sel_phi = out_phis[cell_idx, s]
            diff = abs(cand_phi - sel_phi)
            if diff > np.pi:
                diff = 2.0 * np.pi - diff

            if diff < min_angular_dist:
                suppressed = True
                break

        if not suppressed:
            out_phis[cell_idx, selected_count] = cand_phi
            out_scores[cell_idx, selected_count] = cand_score
            selected_count += 1

    return selected_count


@njit(cache=True, parallel=True)
def process_sweep_grid(w: int, h: int, quantization_step: float, p1s: np.ndarray, p2s: np.ndarray, dirs: np.ndarray, normals: np.ndarray, band_half_width: float, min_distance: float, max_distance: float, angle_tol: float, alpha: float, top_k: int, min_angular_dist: float, min_angular_span: float):
    """Main entry for the sweep grid processing.

    Args:
        w (int): Width of the grid (image width).
        h (int): Height of the grid (image height).
        quantization_step (int): Step size in pixels for quantizing the grid.
        p1s (np.ndarray): Array of shape (N, 2) with start points of line segments.
        p2s (np.ndarray): Array of shape (N, 2) with end points of line segments.
        dirs (np.ndarray): Array of shape (N, 2) with direction vectors of line segments.
        normals (np.ndarray): Array of shape (N, 2) with normal vectors of line segments.
        band_half_width (float): Half width of the band around each line segment.
        min_distance (float): Minimum side length.
        max_distance (float): Maximum side length.
        angle_tol (float): Tolerance for angle comparisons in radians.
        alpha (float): Required side fill percentage.
        top_k (int): Number of top peaks to extract.
        min_angular_dist (float): Minimum angular distance between selected peaks in radians.
        min_angular_span (float): Minimum angular span for considering an event in radians.

    Returns:
        out_phis (np.ndarray): Array of shape (num_cells, top_k) with angles of detected corners.
        out_scores (np.ndarray): Array of shape (num_cells, top_k) with scores of detected corners.
        out_counts (np.ndarray): Array of shape (num_cells,) with the count of valid corners detected in each cell.
    """

    n_x = int(round(w / quantization_step))
    n_y = int(round(h / quantization_step))
    n_cells = n_x * n_y

    N = p1s.shape[0]

    out_phis = np.zeros((n_cells, top_k), dtype=np.float64)
    out_scores = np.zeros((n_cells, top_k), dtype=np.float64)
    out_counts = np.zeros(n_cells, dtype=np.int32)
    event_counts = np.zeros(n_cells, dtype=np.int32)

    # We only need 3 buffers for the raw sweep, and 2 for the final peaks!
    max_cell_plateaus = N * 8 + 2
    # Pre-allocate atomic bin sweep buffers using maximum possible sizes
    max_intervals = N * 2
    max_atomic_edges = max_intervals * 2
    max_uv = (max_atomic_edges // 2) + 1

    for cell_idx in prange(n_cells):
        L_buf = np.empty(N, dtype=np.float64)
        R_buf = np.empty(N, dtype=np.float64)

        plat_starts = np.empty(max_cell_plateaus, dtype=np.float64)
        plat_ends = np.empty(max_cell_plateaus, dtype=np.float64)
        plat_scores = np.empty(max_cell_plateaus, dtype=np.float64)

        cell_phis = np.empty(max_cell_plateaus, dtype=np.float64)
        cell_scores = np.empty(max_cell_plateaus, dtype=np.float64)

        all_edges_buf = np.empty(max_atomic_edges, dtype=np.float64)
        bin_counts = np.empty(max_atomic_edges, dtype=np.int32)

        U_buf = np.empty(max_uv, dtype=np.float64)
        V_buf = np.empty(max_uv, dtype=np.float64)

        yi = cell_idx // n_x
        xi = cell_idx - yi * n_x
        x = (xi + 0.5) * quantization_step
        y = (yi + 0.5) * quantization_step
        cell_center = np.array([x, y], np.float64)

        # 1. Extract Events
        ev_phi, ev_kind, ev_sidx, ev_inv_idx, inv_smin, inv_smax = build_cell_sweep_events(
            cell_center, p1s, p2s, dirs, normals, band_half_width, max_distance, angle_tol, min_angular_span,
        )

        num_events = len(ev_phi)
        event_counts[cell_idx] = num_events
        if num_events == 0:
            continue

        # 2. Sort Events
        sort_idx = np.argsort(ev_phi)
        ev_phi = ev_phi[sort_idx]
        ev_kind = ev_kind[sort_idx]
        ev_inv_idx = ev_inv_idx[sort_idx]

        # 3. Setup Atomic Bins
        all_edges_buf[:len(inv_smin)] = inv_smin
        all_edges_buf[len(inv_smin):len(inv_smin)*2] = inv_smax
        atomic_edges = np.unique(all_edges_buf[:len(inv_smin)*2])

        M = len(atomic_edges) - 1
        start_bins = np.searchsorted(atomic_edges, inv_smin)
        end_bins = np.searchsorted(atomic_edges, inv_smax)

        bin_counts[:M] = 0

        # 4. Sweep Execution
        phi_start = -np.pi
        # Initial state is 0.0 (no segments active before first event)
        current_score = 0.0
        num_plats = 0
        i = 0

        while i < num_events:
            curr_phi = ev_phi[i]
            changed_in_cluster = False

            # Group simultaneous events
            while i < num_events and ev_phi[i] == curr_phi:
                idx = ev_inv_idx[i]
                kind = ev_kind[i]
                changed = apply_event_to_bins(
                    idx, kind, bin_counts, start_bins, end_bins)
                if changed:
                    changed_in_cluster = True
                i += 1

            # 5. Evaluate and Record ALL Plateaus
            if changed_in_cluster:

                new_uv_count = extract_uv_coverage(
                    bin_counts, atomic_edges, U_buf, V_buf, M)

                new_score = 0.0
                new_lr_count = 0
                if new_uv_count > 0:
                    new_lr_count, area = extract_intervals_and_area(
                        U_buf[:new_uv_count], V_buf[:new_uv_count], alpha, min_distance, max_distance, L_buf, R_buf, 0
                    )
                    new_score = area

                if abs(new_score - current_score) > 1e-9:
                    # Record EVERY change, regardless of width
                    if curr_phi > phi_start + 1e-9:
                        plat_starts[num_plats] = phi_start
                        plat_ends[num_plats] = curr_phi
                        plat_scores[num_plats] = current_score
                        num_plats += 1

                    phi_start = curr_phi
                    current_score = new_score

        # =====================================================================
        # 6.5 TOP-DOWN MOUNTAIN SHAVING (Preserves Zeros and Topology)
        # =====================================================================
        if num_plats > 1:
            # --- A. In-Place Compression ---
            write_idx = 1
            for p in range(1, num_plats):
                if abs(plat_scores[p] - plat_scores[write_idx - 1]) <= 1e-9:
                    # Same score -> extend the previous plateau's end
                    plat_ends[write_idx - 1] = plat_ends[p]
                else:
                    # Different score -> write to the next slot
                    plat_starts[write_idx] = plat_starts[p]
                    plat_ends[write_idx] = plat_ends[p]
                    plat_scores[write_idx] = plat_scores[p]
                    write_idx += 1
            num_plats = write_idx

            # --- B. Seam Merge (Wrap-around) ---
            if num_plats > 1 and abs(plat_scores[0] - plat_scores[num_plats - 1]) <= 1e-9:
                span_0 = plat_ends[0] - plat_starts[0]
                plat_ends[num_plats - 1] += span_0

                # Shift array left to absorb the seam
                for p in range(1, num_plats):
                    plat_starts[p - 1] = plat_starts[p]
                    plat_ends[p - 1] = plat_ends[p]
                    plat_scores[p - 1] = plat_scores[p]
                num_plats -= 1

        # --- E. Write FULL Topology to Final Cell Buffers ---
        num_plateaus = 0
        for p in range(num_plats):
            phi_mid = (plat_starts[p] + plat_ends[p]) / 2.0

            # Normalize back to [-pi, pi]
            if phi_mid > np.pi:
                phi_mid -= 2 * np.pi
            elif phi_mid <= -np.pi:
                phi_mid += 2 * np.pi

            cell_phis[num_plateaus] = phi_mid
            cell_scores[num_plateaus] = plat_scores[p]
            num_plateaus += 1
        # 7. Local Maxima Extraction with NMS
        out_counts[cell_idx] = extract_top_k_peaks(
            cell_phis, cell_scores, num_plateaus,
            top_k, min_angular_dist,
            out_phis, out_scores, cell_idx
        )

    return (
        out_phis,
        out_scores,
        out_counts,
        np.mean(event_counts),
        np.min(event_counts),
        np.max(event_counts),
        np.median(event_counts),
    )


@njit(cache=True)
def extract_valid_peak_pairs(phis, scores, counts, min_angle_rad, max_angle_rad):
    """
    Extract valid same-cell peak pairs and compress participating directions.

    Returns:
        out_dir_phis: (D,) flat array of angles.
        out_dir_scores: (D,) flat array of scores.
        out_dir_cell_ids: (D,) flat array mapping each direction to its original cell_id.
        out_dir_offsets: (C+1,) CSR offsets (kept just in case you need per-cell grouping).
        out_pair_idx: (P, 2) array of global indices into out_dir_phis/scores.
    """
    n_cells = phis.shape[0]
    top_k = phis.shape[1]

    max_pairs_per_cell = (top_k * (top_k - 1)) // 2
    max_total_pairs = n_cells * max_pairs_per_cell

    # CHANGE 1: Pair array is now just shape (P, 2)
    out_pair_idx = np.empty((max_total_pairs, 2), dtype=np.int32)

    used_directions = np.zeros((n_cells, top_k), dtype=np.uint8)

    for c in range(n_cells):
        k = counts[c]
        if k < 2:
            continue

        for i in range(k):
            phi_i = phis[c, i]
            for j in range(i + 1, k):
                phi_j = phis[c, j]
                diff = abs(phi_i - phi_j)
                if diff > np.pi:
                    diff = 2.0 * np.pi - diff

                if min_angle_rad <= diff <= max_angle_rad:
                    used_directions[c, i] = 1
                    used_directions[c, j] = 1

    cell_ids = np.empty(n_cells, dtype=np.int32)
    out_counts = np.zeros(n_cells, dtype=np.int32)
    cell_row_of_orig = np.full(n_cells, -1, dtype=np.int32)
    cell_cnt = 0

    remap = np.full((n_cells, top_k), -1, dtype=np.int32)
    for c in range(n_cells):
        k = counts[c]
        write = 0
        for i in range(k):
            if used_directions[c, i] == 1:
                remap[c, i] = write
                write += 1
        if write > 0:
            out_counts[cell_cnt] = write
            cell_ids[cell_cnt] = c
            cell_row_of_orig[c] = cell_cnt
            cell_cnt += 1

    out_dir_offsets = np.empty(cell_cnt + 1, dtype=np.int32)
    out_dir_offsets[0] = 0
    for r in range(cell_cnt):
        out_dir_offsets[r + 1] = out_dir_offsets[r] + out_counts[r]

    dir_total = out_dir_offsets[cell_cnt]
    out_dir_phis = np.empty(dir_total, dtype=np.float64)
    out_dir_scores = np.empty(dir_total, dtype=np.float64)

    # CHANGE 2: cell_ids is now shape (D,) mapping every flat direction directly
    out_dir_cell_ids = np.empty(dir_total, dtype=np.int32)

    for c in range(n_cells):
        row = cell_row_of_orig[c]
        if row < 0:
            continue
        base = out_dir_offsets[row]
        k = counts[c]
        for i in range(k):
            j = remap[c, i]
            if j >= 0:
                out_dir_phis[base + j] = phis[c, i]
                out_dir_scores[base + j] = scores[c, i]
                # Directly store original cell ID
                out_dir_cell_ids[base + j] = c

    write_pair = 0
    for c in range(n_cells):
        row = cell_row_of_orig[c]
        if row < 0:
            continue
        base = out_dir_offsets[row]
        k = counts[c]
        if k < 2:
            continue

        for i in range(k):
            if remap[c, i] < 0:
                continue
            phi_i = phis[c, i]
            for j in range(i + 1, k):
                if remap[c, j] < 0:
                    continue

                phi_j = phis[c, j]
                diff = abs(phi_i - phi_j)
                if diff > np.pi:
                    diff = 2.0 * np.pi - diff

                if min_angle_rad <= diff <= max_angle_rad:
                    # CHANGE 3: Store absolute flat indices!
                    out_pair_idx[write_pair, 0] = base + remap[c, i]
                    out_pair_idx[write_pair, 1] = base + remap[c, j]
                    write_pair += 1

    return (
        out_dir_phis,
        out_dir_scores,
        out_dir_offsets,
        out_dir_cell_ids,
        out_pair_idx[:write_pair],
    )


@njit(cache=True, fastmath=True)
def circular_dist(a, b):
    """Unsigned circular distance between 0 and pi."""
    d = np.abs((a - b + np.pi) % (2 * np.pi) - np.pi)
    return d


@njit(cache=True, fastmath=True)
def signed_circular_diff(target, source):
    """Signed circular difference. Positive means target is counter-clockwise from source."""
    return (target - source + np.pi) % (2 * np.pi) - np.pi


@njit(cache=True, fastmath=True)
def cluster_peak_pairs(
    phis: np.ndarray,
    scores: np.ndarray,
    cell_ids: np.ndarray,
    pair_indices: np.ndarray,
    n_x: int,
    n_y: int,
    qs: float,
    d_min: float,
    d_max: float,
    # ~2 degrees to absorb grid quantization noise
    base_tolerance_rad: float = np.deg2rad(2.0),
    score_ratio: float = 0.8,
    score_noise_margin: float = 0.1,
    lut_bins: int = 360  # 1-degree resolution for the precomputed table
):
    n_pairs = pair_indices.shape[0]
    n_cells = n_x * n_y

    if n_pairs == 0:
        return (
            np.empty(0, dtype=np.int32),
            np.empty((0, 2), dtype=np.float64),
            np.empty((0, 2), dtype=np.float64)
        )

    # ==========================================
    # 0. Precompute Arctan Intervals (The LUT)
    # ==========================================
    # lut_min/max dimensions: [Angle Bin, dr offset (0..2), dc offset (0..2)]
    lut_min = np.empty((lut_bins, 3, 3), dtype=np.float64)
    lut_max = np.empty((lut_bins, 3, 3), dtype=np.float64)

    # The absolute upper bound across any step (using max diagonal step q * sqrt(2))
    max_step_dist = qs * np.sqrt(2)
    global_max_dev = np.arctan(max_step_dist / d_min) + base_tolerance_rad

    for b in range(lut_bins):
        theta = (b / lut_bins) * 2.0 * np.pi
        sin_t = np.sin(theta)
        cos_t = np.cos(theta)

        for r_offset in (-1, 0, 1):
            for c_offset in (-1, 0, 1):
                if r_offset == 0 and c_offset == 0:
                    lut_min[b, 1, 1] = 0.0
                    lut_max[b, 1, 1] = 0.0
                    continue

                dx = c_offset * qs
                dy = r_offset * qs

                # Normal vector rotated by -pi/2 is (sin(theta), -cos(theta))
                # Projection = dot product of (dx, dy) and (sin, -cos)
                xp = dx * sin_t - dy * cos_t

                v1 = np.arctan(xp / d_max)
                v2 = np.arctan(xp / d_min)

                # Include the safety base margin directly in the LUT
                lut_min[b, r_offset+1, c_offset +
                        1] = min(v1, v2) - base_tolerance_rad
                lut_max[b, r_offset+1, c_offset +
                        1] = max(v1, v2) + base_tolerance_rad

    # ==========================================
    # 1. Prepare Pair Data & Sorting
    # ==========================================
    pair_scores = np.empty(n_pairs, dtype=np.float64)
    pair_cell_ids = np.empty(n_pairs, dtype=np.int32)
    for i in range(n_pairs):
        idx1 = pair_indices[i, 0]
        idx2 = pair_indices[i, 1]
        pair_scores[i] = scores[idx1] + scores[idx2]
        pair_cell_ids[i] = cell_ids[idx1]

    sorted_indices = np.argsort(-pair_scores)

    # 2. Build Spatial Lookup (Array-based Linked List)
    head = np.full(n_cells, -1, dtype=np.int32)
    next_idx = np.full(n_pairs, -1, dtype=np.int32)
    for i in range(n_pairs):
        c_id = pair_cell_ids[i]
        next_idx[i] = head[c_id]
        head[c_id] = i

    # 3. Clustering Setup
    visited = np.zeros(n_pairs, dtype=np.bool_)
    cluster_labels = np.full(n_pairs, -1, dtype=np.int32)
    cluster_seed_scores = np.zeros(n_pairs, dtype=np.float64)
    seed_phi1_arr = np.zeros(n_pairs, dtype=np.float64)
    seed_phi2_arr = np.zeros(n_pairs, dtype=np.float64)
    cluster_cell_labels = np.full(n_cells, -1, dtype=np.int32)

    queue = np.empty(n_pairs, dtype=np.int32)
    cluster_id = 0

    # 4. BFS Expansion
    for i in range(n_pairs):
        seed_idx = sorted_indices[i]
        if visited[seed_idx]:
            continue

        visited[seed_idx] = True
        cluster_labels[seed_idx] = cluster_id
        cluster_cell_labels[pair_cell_ids[seed_idx]] = cluster_id

        seed_score = pair_scores[seed_idx]
        cluster_seed_scores[cluster_id] = seed_score

        seed_phi1 = phis[pair_indices[seed_idx, 0]]
        seed_phi2 = phis[pair_indices[seed_idx, 1]]
        seed_phi1_arr[cluster_id] = seed_phi1
        seed_phi2_arr[cluster_id] = seed_phi2

        q_head = 0
        q_tail = 0
        queue[q_tail] = seed_idx
        q_tail += 1

        while q_head < q_tail:
            curr_idx = queue[q_head]
            q_head += 1

            curr_cell = pair_cell_ids[curr_idx]
            r = curr_cell // n_x
            c = curr_cell - r * n_x

            curr_phi1 = phis[pair_indices[curr_idx, 0]]
            curr_phi2 = phis[pair_indices[curr_idx, 1]]
            curr_score = pair_scores[curr_idx]

            # Discretize current angles into bins for LUT lookup
            # Using absolute value mapping to handle negative angles correctly
            bin_1 = int(((curr_phi1 % (2 * np.pi)) / (2 * np.pi))
                        * lut_bins) % lut_bins
            bin_2 = int(((curr_phi2 % (2 * np.pi)) / (2 * np.pi))
                        * lut_bins) % lut_bins

            # 8-Neighborhood Search
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    nr = r + dr
                    nc = c + dc

                    if 0 <= nr < n_y and 0 <= nc < n_x:
                        n_cell_id = nr * n_x + nc
                        if cluster_cell_labels[n_cell_id] == cluster_id:
                            continue

                        # Pre-fetch bounds for this exact neighbor direction
                        min_b1 = lut_min[bin_1, dr+1, dc+1]
                        max_b1 = lut_max[bin_1, dr+1, dc+1]
                        min_b2 = lut_min[bin_2, dr+1, dc+1]
                        max_b2 = lut_max[bin_2, dr+1, dc+1]

                        best_idx = -1
                        best_angle_dist = 1e30
                        n_idx = head[n_cell_id]
                        while n_idx != -1:
                            if not visited[n_idx]:
                                n_score = pair_scores[n_idx]

                                if n_score <= curr_score * (1.0 + score_noise_margin):
                                    phi1 = phis[pair_indices[n_idx, 0]]
                                    phi2 = phis[pair_indices[n_idx, 1]]

                                    # Compute signed diffs for both permutations
                                    # Compute signed diffs for all combinations
                                    d11 = signed_circular_diff(phi1, curr_phi1)
                                    d22 = signed_circular_diff(phi2, curr_phi2)

                                    d12 = signed_circular_diff(phi2, curr_phi1)
                                    d21 = signed_circular_diff(phi1, curr_phi2)

                                    # 1. Choose the BEST permutation (minimize total absolute angular distance)
                                    dist1 = abs(d11) + abs(d22)
                                    dist2 = abs(d12) + abs(d21)

                                    if dist1 <= dist2:
                                        diff_a = d11
                                        diff_b = d22
                                    else:
                                        diff_a = d12
                                        diff_b = d21

                                    # 2. Fast global bound rejection check
                                    if abs(diff_a) <= global_max_dev and abs(diff_b) <= global_max_dev:

                                        # 3. Exact mathematical bounds check via LUT
                                        # Note: diff_a is always relative to curr_phi1 (bin_1 bounds),
                                        # and diff_b is always relative to curr_phi2 (bin_2 bounds).
                                        if (min_b1 <= diff_a <= max_b1) and (min_b2 <= diff_b <= max_b2):
                                            angle_dist = min(dist1, dist2)
                                            if angle_dist < best_angle_dist:
                                                best_angle_dist = angle_dist
                                                best_idx = n_idx

                            n_idx = next_idx[n_idx]

                        if best_idx != -1:
                            visited[best_idx] = True
                            cluster_labels[best_idx] = cluster_id
                            cluster_cell_labels[n_cell_id] = cluster_id
                            queue[q_tail] = best_idx
                            q_tail += 1

        cluster_id += 1

    # ==========================================
    # 5. Averaging & Extracting Active Plateaus
    # ==========================================
    active_labels = np.full(n_pairs, -1, dtype=np.int32)
    sum_x = np.zeros(cluster_id, dtype=np.float64)
    sum_y = np.zeros(cluster_id, dtype=np.float64)
    sum_sin1 = np.zeros(cluster_id, dtype=np.float64)
    sum_cos1 = np.zeros(cluster_id, dtype=np.float64)
    sum_sin2 = np.zeros(cluster_id, dtype=np.float64)
    sum_cos2 = np.zeros(cluster_id, dtype=np.float64)
    active_counts = np.zeros(cluster_id, dtype=np.int32)

    for i in range(n_pairs):
        c_id = cluster_labels[i]
        if c_id == -1:
            continue

        if pair_scores[i] >= cluster_seed_scores[c_id] * score_ratio:
            active_labels[i] = c_id
            active_counts[c_id] += 1

            cell = pair_cell_ids[i]
            r = cell // n_x
            c = cell - r * n_x

            sum_x[c_id] += (c + 0.5) * qs
            sum_y[c_id] += (r + 0.5) * qs

            s_phi1 = seed_phi1_arr[c_id]
            s_phi2 = seed_phi2_arr[c_id]
            p_phi1 = phis[pair_indices[i, 0]]
            p_phi2 = phis[pair_indices[i, 1]]

            dist1 = circular_dist(s_phi1, p_phi1) + \
                circular_dist(s_phi2, p_phi2)
            dist2 = circular_dist(s_phi1, p_phi2) + \
                circular_dist(s_phi2, p_phi1)

            if dist1 <= dist2:
                align1, align2 = p_phi1, p_phi2
            else:
                align1, align2 = p_phi2, p_phi1

            sum_sin1[c_id] += np.sin(align1)
            sum_cos1[c_id] += np.cos(align1)
            sum_sin2[c_id] += np.sin(align2)
            sum_cos2[c_id] += np.cos(align2)

    # ==========================================
    # 6. Final Outputs
    # ==========================================
    cluster_centers = np.zeros((cluster_id, 2), dtype=np.float64)
    cluster_dirs = np.zeros((cluster_id, 2), dtype=np.float64)

    for c in range(cluster_id):
        if active_counts[c] > 0:
            cluster_centers[c, 0] = sum_x[c] / active_counts[c]
            cluster_centers[c, 1] = sum_y[c] / active_counts[c]
            cluster_dirs[c, 0] = np.arctan2(sum_sin1[c], sum_cos1[c])
            cluster_dirs[c, 1] = np.arctan2(sum_sin2[c], sum_cos2[c])

    return active_labels, cluster_centers, cluster_dirs
