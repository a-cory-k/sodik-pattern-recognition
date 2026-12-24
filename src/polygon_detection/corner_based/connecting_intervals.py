import numpy as np
from numba import njit, prange

from .fill_intervals import extract_intervals_and_area
from .interval_helpers import merge_sorted_intervals_global


@njit(cache=True)
def clip_to_band(x0, y0, x1, y1, max_len, half_width):
    """
    Clips a line segment to the bounding box:
    X in [0, max_len]
    Y in [-half_width, half_width]

    Returns (True, cx0, cx1) if it intersects, where cx0 and cx1 are the 
    projected intervals on the X axis. Returns (False, 0.0, 0.0) if completely outside.
    """
    t0 = 0.0
    t1 = 1.0
    dx = x1 - x0
    dy = y1 - y0

    # The 4 edges of the band: Left, Right, Bottom, Top
    edges = (
        (-dx, x0),                  # x >= 0
        (dx, max_len - x0),        # x <= max_len
        (-dy, y0 + half_width),     # y >= -half_width
        (dy, half_width - y0)      # y <= half_width
    )

    for p, q in edges:
        if p == 0:
            if q < 0:
                return False, 0.0, 0.0  # Parallel and outside
        else:
            t = q / p
            if p < 0:
                if t > t1:
                    return False, 0.0, 0.0
                if t > t0:
                    t0 = t
            else:
                if t < t0:
                    return False, 0.0, 0.0
                if t < t1:
                    t1 = t

    if t0 > t1:
        return False, 0.0, 0.0

    # Calculate the exact clipped X coordinates (which is our projection)
    cx0 = x0 + t0 * dx
    cx1 = x0 + t1 * dx

    return True, min(cx0, cx1), max(cx0, cx1)


@njit(cache=True, parallel=False)
def build_uv_lr_intervals(
    p1s, p2s, dirs, phis, phi_centers, band_half_width, min_segment_length,
    min_side_length, max_side_length, angle_tol, alpha
):
    phi_count = phis.shape[0]
    n_segments = p1s.shape[0]

    cos_tol = np.cos(angle_tol)
    L_proj = min_segment_length * cos_tol

    extraction_window = max_side_length - min_side_length
    uv_max_per_phi = int(np.ceil(extraction_window / L_proj)
                         ) * 2 + 2  # +2 for edge safety

    lr_max_per_phi = uv_max_per_phi * 2 + 2
    raw_max_per_phi = uv_max_per_phi * 5

    # 1. Global Loose Buffers
    raw_u_loose = np.empty(phi_count * raw_max_per_phi, dtype=np.float64)
    raw_v_loose = np.empty(phi_count * raw_max_per_phi, dtype=np.float64)
    uv_u_loose = np.empty(phi_count * uv_max_per_phi, dtype=np.float64)
    uv_v_loose = np.empty(phi_count * uv_max_per_phi, dtype=np.float64)
    lr_l_loose = np.empty(phi_count * lr_max_per_phi, dtype=np.float64)
    lr_r_loose = np.empty(phi_count * lr_max_per_phi, dtype=np.float64)

    per_dir_raw_counts = np.zeros(phi_count, dtype=np.int32)
    per_dir_uv_counts = np.zeros(phi_count, dtype=np.int32)
    per_dir_lr_counts = np.zeros(phi_count, dtype=np.int32)

    # 2. PARALLEL PASS
    for phi_id in prange(phi_count):
        # Strict structural offsets instead of thread contexts
        uv_start = phi_id * uv_max_per_phi
        lr_start = phi_id * lr_max_per_phi
        raw_start = phi_id * raw_max_per_phi

        cx, cy = phi_centers[phi_id]
        phi = phis[phi_id]
        v_x = np.cos(phi)
        v_y = np.sin(phi)

        raw_cnt = 0
        for s in range(n_segments):
            align = np.abs(dirs[s, 0] * v_x + dirs[s, 1] * v_y)
            if align < cos_tol:
                continue

            p1x = p1s[s, 0] - cx
            p1y = p1s[s, 1] - cy
            p2x = p2s[s, 0] - cx
            p2y = p2s[s, 1] - cy

            local_x1 = p1x * v_x + p1y * v_y
            local_y1 = p1x * -v_y + p1y * v_x
            local_x2 = p2x * v_x + p2y * v_y
            local_y2 = p2x * -v_y + p2y * v_x

            valid, lo, hi = clip_to_band(
                local_x1, local_y1, local_x2, local_y2,
                max_side_length, band_half_width
            )

            if valid and hi > lo + 1e-9:
                if raw_cnt >= raw_max_per_phi:
                    raise AssertionError("Raw interval loose buffer overflow.")
                raw_u_loose[raw_start + raw_cnt] = lo
                raw_v_loose[raw_start + raw_cnt] = hi
                raw_cnt += 1

        merged_cnt = 0
        if raw_cnt > 0:
            order = np.argsort(raw_u_loose[raw_start: raw_start + raw_cnt])

            # Pass global arrays and offsets to merge function directly
            merged_cnt = merge_sorted_intervals_global(
                raw_u_loose[raw_start: raw_start + raw_cnt],
                raw_v_loose[raw_start: raw_start + raw_cnt],
                order,
                uv_u_loose,
                uv_v_loose,
                uv_start
            )
            if merged_cnt > uv_max_per_phi:
                raise AssertionError("Merged UV loose buffer overflow.")

        per_dir_uv_counts[phi_id] = merged_cnt

        lr_cnt = 0
        if merged_cnt > 0:
            # Write directly to global loose buffers
            lr_cnt, _ = extract_intervals_and_area(
                uv_u_loose[uv_start: uv_start + merged_cnt],
                uv_v_loose[uv_start: uv_start + merged_cnt],
                alpha, min_side_length, max_side_length,
                lr_l_loose, lr_r_loose, lr_start
            )
            if lr_cnt > lr_max_per_phi:
                raise AssertionError("Extracted LR loose buffer overflow.")

        # if lr_cnt == 0:
        #     print(
        #         f"Warning: No valid intervals for phi_id {phi_id} (angle {np.rad2deg(phi):.2f} deg)")
        per_dir_lr_counts[phi_id] = lr_cnt
        per_dir_raw_counts[phi_id] = raw_cnt

    # Make sure the upper bounds worked
    if np.max(per_dir_raw_counts) > raw_max_per_phi:
        raise AssertionError("Raw interval geometric bound exceeded.")
    if np.max(per_dir_uv_counts) > uv_max_per_phi:
        raise AssertionError("Merged UV geometric bound exceeded.")
    if np.max(per_dir_lr_counts) > lr_max_per_phi:
        raise AssertionError("Extracted LR geometric bound exceeded.")

    # 3. SEQUENTIAL COMPACTION
    uv_offsets = np.empty(phi_count + 1, dtype=np.int32)
    lr_offsets = np.empty(phi_count + 1, dtype=np.int32)
    uv_offsets[0] = 0
    lr_offsets[0] = 0

    for d in range(phi_count):
        uv_offsets[d + 1] = uv_offsets[d] + per_dir_uv_counts[d]
        lr_offsets[d + 1] = lr_offsets[d] + per_dir_lr_counts[d]

    uv_u = np.empty(uv_offsets[phi_count], dtype=np.float64)
    uv_v = np.empty(uv_offsets[phi_count], dtype=np.float64)
    lr_l = np.empty(lr_offsets[phi_count], dtype=np.float64)
    lr_r = np.empty(lr_offsets[phi_count], dtype=np.float64)

    for phi_id in range(phi_count):
        uv_src = phi_id * uv_max_per_phi
        uv_dst = uv_offsets[phi_id]
        uv_cnt = per_dir_uv_counts[phi_id]
        for i in range(uv_cnt):
            uv_u[uv_dst + i] = uv_u_loose[uv_src + i]
            uv_v[uv_dst + i] = uv_v_loose[uv_src + i]

        lr_src = phi_id * lr_max_per_phi
        lr_dst = lr_offsets[phi_id]
        lr_cnt = per_dir_lr_counts[phi_id]
        for i in range(lr_cnt):
            lr_l[lr_dst + i] = lr_l_loose[lr_src + i]
            lr_r[lr_dst + i] = lr_r_loose[lr_src + i]

    return uv_u, uv_v, uv_offsets, lr_l, lr_r, lr_offsets
