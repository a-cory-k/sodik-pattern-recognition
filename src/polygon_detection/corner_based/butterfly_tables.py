from numba import njit, prange
import numpy as np
from .region_rasterization import (
    _edge_intersect_x,
    _scanline_crosses,
)
from .region_generation import (
    fill_butterfly_quad_local,
)

REGION_CENTER = 0
REGION_RIGHT_WING = 1
REGION_LEFT_WING = 2


@njit(inline="always")
def _endpoint_interval(
    vx,
    vy,
    band_half_width,
):
    """
    Angular interval to a disk of radius band_half_width around an endpoint.

    Returns:
        ang_start, ang_end, dist
    """
    dist = np.sqrt(vx * vx + vy * vy)

    if dist <= band_half_width:
        th = 0.5 * np.pi
    else:
        th = np.arcsin(band_half_width / dist)

    ang = np.arctan2(vy, vx)

    return ang - th, ang + th, dist


@njit(inline="always")
def _write_piece(
    piece_count,
    entry_idx,
    piece_idx,
    angle_start,
    angle_end,
    radial_start,
    radial_end,
    table_angle_start,
    table_angle_end,
    table_radial_start,
    table_radial_end,
):
    table_angle_start[entry_idx, piece_idx] = angle_start
    table_angle_end[entry_idx, piece_idx] = angle_end
    table_radial_start[entry_idx, piece_idx] = radial_start
    table_radial_end[entry_idx, piece_idx] = radial_end
    return piece_count + 1


@njit(inline="always")
def _compute_interval_pieces_for_local_cell(
    local_x,
    local_y,
    seg_len,
    band_half_width,
    max_distance,
    angle_tol,
    min_angular_span,
    region_id,
    entry_idx,
    table_piece_count,
    table_angle_start,
    table_angle_end,
    table_radial_start,
    table_radial_end,
    table_permitted,
):
    """
    Compute up to two interval pieces for one local cell.

    region_id:
        0 = central band
        1 = right wing
        2 = left wing

    Notes
    -----
    This stores raw angle intervals. It does NOT split intervals that cross pi.
    Wrapping/splitting should be handled later when converting to bins.
    """
    h = 0.5 * seg_len
    if h <= 1e-12:
        h = 1e-12
        seg_len = 2e-12

    b = band_half_width
    tan_angle_tol = np.tan(angle_tol)
    butterfly_derivative = b / h
    if tan_angle_tol < butterfly_derivative:
        butterfly_derivative = tan_angle_tol

    far_x = h + max_distance
    max_region_y = butterfly_derivative * (seg_len + max_distance)
    if max_region_y < b:
        max_region_y = b

    eval_local_x = local_x
    eval_local_y = local_y

    if region_id == REGION_CENTER:
        table_permitted[entry_idx] = 1

        # if eval_local_y < -b:
        #     eval_local_y = -b
        # elif eval_local_y > b:
        #     eval_local_y = b

    elif region_id == REGION_RIGHT_WING:
        table_permitted[entry_idx] = 1

        if eval_local_x > far_x:
            eval_local_x = far_x

        eval_allowed_y = butterfly_derivative * eval_local_x
        if eval_allowed_y < b:
            eval_allowed_y = b
        if eval_allowed_y > max_region_y:
            eval_allowed_y = max_region_y

        if eval_local_y < -eval_allowed_y:
            eval_local_y = -eval_allowed_y
        elif eval_local_y > eval_allowed_y:
            eval_local_y = eval_allowed_y

    elif region_id == REGION_LEFT_WING:
        table_permitted[entry_idx] = 1

        if eval_local_x < -far_x:
            eval_local_x = -far_x

        eval_allowed_y = butterfly_derivative * (-eval_local_x)
        if eval_allowed_y < b:
            eval_allowed_y = b
        if eval_allowed_y > max_region_y:
            eval_allowed_y = max_region_y

        if eval_local_y < -eval_allowed_y:
            eval_local_y = -eval_allowed_y
        elif eval_local_y > eval_allowed_y:
            eval_local_y = eval_allowed_y

    else:
        table_piece_count[entry_idx] = 0
        return

    # Endpoint vectors from cell to p1/p2.
    #
    # p1 = (-h, 0)
    # p2 = (+h, 0)
    # cell = (local_x, local_y)
    v1_x = -h - eval_local_x
    v1_y = -eval_local_y

    v2_x = h - eval_local_x
    v2_y = -eval_local_y

    piece_count = 0

    # ------------------------------------------------------------
    # Central band:
    #   emit up to two endpoint intervals:
    #       p1 cone: radial [0, dist1]
    #       p2 cone: radial [0, dist2]
    # ------------------------------------------------------------
    if region_id == REGION_CENTER:
        p1_s, p1_e, dist1 = _endpoint_interval(v1_x, v1_y, b)
        p2_s, p2_e, dist2 = _endpoint_interval(v2_x, v2_y, b)

        if p1_e - p1_s >= min_angular_span:
            piece_count = _write_piece(
                piece_count,
                entry_idx,
                piece_count,
                p1_s,
                p1_e,
                0.0,
                dist1,
                table_angle_start,
                table_angle_end,
                table_radial_start,
                table_radial_end,
            )

        if p2_e - p2_s >= min_angular_span:
            piece_count = _write_piece(
                piece_count,
                entry_idx,
                piece_count,
                p2_s,
                p2_e,
                0.0,
                dist2,
                table_angle_start,
                table_angle_end,
                table_radial_start,
                table_radial_end,
            )

        table_piece_count[entry_idx] = piece_count
        return

    # ------------------------------------------------------------
    # Wings:
    #   emit one interval: intersection of p1 and p2 endpoint cones.
    #
    # This mirrors your old "point is inside butterfly" branch.
    # ------------------------------------------------------------

    dist1 = np.sqrt(v1_x * v1_x + v1_y * v1_y)
    dist2 = np.sqrt(v2_x * v2_x + v2_y * v2_y)

    # Same conservative distance guard as before.
    if dist1 < dist2:
        min_dist = dist1
        max_dist = dist2
    else:
        min_dist = dist2
        max_dist = dist1

    if min_dist > max_distance + h:
        table_piece_count[entry_idx] = 0
        return

    dist1 = min(dist1, max_distance)
    dist2 = min(dist2, max_distance)

    if dist1 <= b:
        th1 = 0.5 * np.pi
    else:
        th1 = np.arcsin(b / dist1)

    if dist2 <= b:
        th2 = 0.5 * np.pi
    else:
        th2 = np.arcsin(b / dist2)

    if min(2.0 * th1, 2.0 * th2) < min_angular_span:
        table_piece_count[entry_idx] = 0
        return

    ang1 = np.arctan2(v1_y, v1_x)
    ang2 = np.arctan2(v2_y, v2_x)

    # Unwrap only enough to compute the intersection.
    # We do not split around ±pi here.
    diff = ang2 - ang1
    if diff > np.pi:
        ang2 -= 2.0 * np.pi
    elif diff < -np.pi:
        ang2 += 2.0 * np.pi

    # If endpoint cones do not overlap, no interval.
    if abs(ang2 - ang1) > th1 + th2 + 1e-9:
        table_piece_count[entry_idx] = 0
        return

    p1_s = ang1 - th1
    p1_e = ang1 + th1

    p2_s = ang2 - th2
    p2_e = ang2 + th2

    s = p1_s
    if p2_s > s:
        s = p2_s

    e = p1_e
    if p2_e < e:
        e = p2_e

    if e - s >= min_angular_span:
        piece_count = _write_piece(
            0,
            entry_idx,
            0,
            s,
            e,
            min_dist,
            max_dist,
            table_angle_start,
            table_angle_end,
            table_radial_start,
            table_radial_end,
        )

    table_piece_count[entry_idx] = piece_count


@njit
def _compute_table_layout(
    length_values,
    local_quantization_step,
    band_half_width,
    max_distance,
    angle_tol,
    expand_amount,
):
    """
    Computes flat table layout.

    Each length bin gets a rectangular local coordinate grid.
    Each grid is replicated for 3 semantic regions.
    """
    n_lengths = length_values.shape[0]

    x_min_bins = np.empty(n_lengths, dtype=np.int32)
    y_min_bins = np.empty(n_lengths, dtype=np.int32)
    x_sizes = np.empty(n_lengths, dtype=np.int32)
    y_sizes = np.empty(n_lengths, dtype=np.int32)
    bases = np.empty(n_lengths, dtype=np.int32)

    q = local_quantization_step
    quad = np.empty((4, 2), dtype=np.float64)

    total_entries = 0

    for li in range(n_lengths):
        seg_len = length_values[li]
        fill_butterfly_quad_local(
            seg_len,
            band_half_width,
            max_distance,
            angle_tol,
            expand_amount,
            0,
            quad,
        )

        x_min = quad[0, 0]
        x_max = quad[0, 0]
        y_min = quad[0, 1]
        y_max = quad[0, 1]

        for region_id in range(3):
            if region_id > 0:
                fill_butterfly_quad_local(
                    seg_len,
                    band_half_width,
                    max_distance,
                    angle_tol,
                    expand_amount,
                    region_id,
                    quad,
                )

            for vertex_idx in range(4):
                x = quad[vertex_idx, 0]
                y = quad[vertex_idx, 1]

                if x < x_min:
                    x_min = x
                if x > x_max:
                    x_max = x
                if y < y_min:
                    y_min = y
                if y > y_max:
                    y_max = y

        # Add one table bin of slack for rounded runtime lookup.
        x_min -= q
        x_max += q
        y_min -= q
        y_max += q

        x_min_bin = int(np.floor(x_min / q)) - 1
        x_max_bin = int(np.ceil(x_max / q)) + 1

        y_min_bin = int(np.floor(y_min / q)) - 1
        y_max_bin = int(np.ceil(y_max / q)) + 1

        x_size = x_max_bin - x_min_bin + 1
        y_size = y_max_bin - y_min_bin + 1

        x_min_bins[li] = x_min_bin
        y_min_bins[li] = y_min_bin
        x_sizes[li] = x_size
        y_sizes[li] = y_size

        bases[li] = total_entries

        # Three regions per length bin.
        total_entries += 3 * x_size * y_size

    return (
        x_min_bins,
        y_min_bins,
        x_sizes,
        y_sizes,
        bases,
        total_entries,
    )


@njit
def _fill_table_entries_for_local_quad(
    quad,
    seg_len,
    region_id,
    x_min_bin,
    y_min_bin,
    x_size,
    y_size,
    region_base,
    local_quantization_step,
    band_half_width,
    max_distance,
    angle_tol,
    min_angular_span,
    table_piece_count,
    table_angle_start,
    table_angle_end,
    table_radial_start,
    table_radial_end,
    table_permitted,
):
    inv_q = 1.0 / local_quantization_step
    length_bin_half_slack = 0.5

    x0 = quad[0, 0] * inv_q
    y0 = quad[0, 1] * inv_q
    x1 = quad[1, 0] * inv_q
    y1 = quad[1, 1] * inv_q
    x2 = quad[2, 0] * inv_q
    y2 = quad[2, 1] * inv_q
    x3 = quad[3, 0] * inv_q
    y3 = quad[3, 1] * inv_q

    min_y = y0
    max_y = y0

    if y1 < min_y:
        min_y = y1
    if y2 < min_y:
        min_y = y2
    if y3 < min_y:
        min_y = y3

    if y1 > max_y:
        max_y = y1
    if y2 > max_y:
        max_y = y2
    if y3 > max_y:
        max_y = y3

    ly0 = int(np.ceil(min_y))
    ly1 = int(np.floor(max_y))

    table_y0 = y_min_bin
    table_y1 = y_min_bin + y_size - 1
    if ly0 < table_y0:
        ly0 = table_y0
    if ly1 > table_y1:
        ly1 = table_y1

    for ly_bin in range(ly0, ly1 + 1):
        scan_y = float(ly_bin)

        hit_count = 0
        hit_x0 = 0.0
        hit_x1 = 0.0

        if _scanline_crosses(y0, y1, scan_y):
            hit_x0 = _edge_intersect_x(x0, y0, x1, y1, scan_y)
            hit_count += 1

        if _scanline_crosses(y1, y2, scan_y):
            x = _edge_intersect_x(x1, y1, x2, y2, scan_y)
            if hit_count == 0:
                hit_x0 = x
            else:
                hit_x1 = x
            hit_count += 1

        if _scanline_crosses(y2, y3, scan_y):
            x = _edge_intersect_x(x2, y2, x3, y3, scan_y)
            if hit_count == 0:
                hit_x0 = x
            else:
                hit_x1 = x
            hit_count += 1

        if _scanline_crosses(y3, y0, scan_y):
            x = _edge_intersect_x(x3, y3, x0, y0, scan_y)
            if hit_count == 0:
                hit_x0 = x
            else:
                hit_x1 = x
            hit_count += 1

        if hit_count < 2:
            continue

        if hit_x1 < hit_x0:
            tmp = hit_x0
            hit_x0 = hit_x1
            hit_x1 = tmp

        lx0 = int(np.ceil(hit_x0))
        lx1 = int(np.floor(hit_x1))

        h_bin = (0.5 * seg_len + length_bin_half_slack) * inv_q
        if region_id == REGION_CENTER:
            central_first_bin = -int(np.floor(h_bin))
            central_last_bin = int(np.floor(h_bin))
            lx0 = central_first_bin
            lx1 = central_last_bin
        elif region_id == REGION_RIGHT_WING:
            first_wing_bin = int(np.floor(h_bin)) + 1
            if lx0 < first_wing_bin:
                lx0 = first_wing_bin
        elif region_id == REGION_LEFT_WING:
            last_wing_bin = int(np.ceil(-h_bin)) - 1
            if lx1 > last_wing_bin:
                lx1 = last_wing_bin

        table_x0 = x_min_bin
        table_x1 = x_min_bin + x_size - 1
        if lx0 < table_x0:
            lx0 = table_x0
        if lx1 > table_x1:
            lx1 = table_x1

        yi = ly_bin - y_min_bin
        row_base = region_base + yi * x_size
        local_y = ly_bin * local_quantization_step

        for lx_bin in range(lx0, lx1 + 1):
            xi = lx_bin - x_min_bin
            entry_idx = row_base + xi
            local_x = lx_bin * local_quantization_step

            _compute_interval_pieces_for_local_cell(
                local_x,
                local_y,
                seg_len,
                band_half_width,
                max_distance,
                angle_tol,
                min_angular_span,
                region_id,
                entry_idx,
                table_piece_count,
                table_angle_start,
                table_angle_end,
                table_radial_start,
                table_radial_end,
                table_permitted,
            )


@njit(parallel=True)
def build_butterfly_interval_table(
    length_values,
    local_quantization_step,
    band_half_width,
    max_distance,
    angle_tol,
    min_angular_span,
    expand_amount,
):
    """
    Builds lookup table:

        length_bin, region_id, local_x_bin, local_y_bin
            -> up to 2 interval pieces

    Returns
    -------
    x_min_bins, y_min_bins, x_sizes, y_sizes, bases:
        layout arrays

    piece_count:
        shape (total_entries,), uint8

    angle_start, angle_end:
        shape (total_entries, 2), float64

    radial_start, radial_end:
        shape (total_entries, 2), float64

    Indexing
    --------
    Given:
        li = length bin index
        region_id in {0, 1, 2}
        lx_bin = round(local_x / local_quantization_step)
        ly_bin = round(local_y / local_quantization_step)

    Then:
        xi = lx_bin - x_min_bins[li]
        yi = ly_bin - y_min_bins[li]

        local_region_size = x_sizes[li] * y_sizes[li]

        entry_idx =
            bases[li]
            + region_id * local_region_size
            + yi * x_sizes[li]
            + xi
    """
    (
        x_min_bins,
        y_min_bins,
        x_sizes,
        y_sizes,
        bases,
        total_entries,
    ) = _compute_table_layout(
        length_values,
        local_quantization_step,
        band_half_width,
        max_distance,
        angle_tol,
        expand_amount,
    )

    piece_count = np.zeros(total_entries, dtype=np.uint8)
    permitted = np.zeros(total_entries, dtype=np.uint8)

    angle_start = np.zeros((total_entries, 2), dtype=np.float64)
    angle_end = np.zeros((total_entries, 2), dtype=np.float64)

    radial_start = np.zeros((total_entries, 2), dtype=np.float64)
    radial_end = np.zeros((total_entries, 2), dtype=np.float64)

    n_lengths = length_values.shape[0]
    q = local_quantization_step

    for li in prange(n_lengths):
        seg_len = length_values[li]
        quad = np.empty((4, 2), dtype=np.float64)

        x_min_bin = x_min_bins[li]
        y_min_bin = y_min_bins[li]
        x_size = x_sizes[li]
        y_size = y_sizes[li]

        region_size = x_size * y_size
        base = bases[li]

        for region_id in range(3):
            region_base = base + region_id * region_size

            fill_butterfly_quad_local(
                seg_len,
                band_half_width,
                max_distance,
                angle_tol,
                expand_amount,
                region_id,
                quad,
            )

            _fill_table_entries_for_local_quad(
                quad,
                seg_len,
                region_id,
                x_min_bin,
                y_min_bin,
                x_size,
                y_size,
                region_base,
                q,
                band_half_width,
                max_distance,
                angle_tol,
                min_angular_span,
                piece_count,
                angle_start,
                angle_end,
                radial_start,
                radial_end,
                permitted,
            )

    return (
        x_min_bins,
        y_min_bins,
        x_sizes,
        y_sizes,
        bases,
        piece_count,
        angle_start,
        angle_end,
        radial_start,
        radial_end,
        permitted,
    )


@njit(inline="always")
def butterfly_table_entry_index(
    length_bin_idx,
    region_id,
    local_x_bin,
    local_y_bin,
    x_min_bins,
    y_min_bins,
    x_sizes,
    y_sizes,
    bases,
):
    x_min = x_min_bins[length_bin_idx]
    y_min = y_min_bins[length_bin_idx]

    x_size = x_sizes[length_bin_idx]
    y_size = y_sizes[length_bin_idx]

    xi = local_x_bin - x_min
    yi = local_y_bin - y_min

    if xi < 0 or xi >= x_size or yi < 0 or yi >= y_size:
        return -1

    region_size = x_size * y_size

    return (
        bases[length_bin_idx]
        + region_id * region_size
        + yi * x_size
        + xi
    )
