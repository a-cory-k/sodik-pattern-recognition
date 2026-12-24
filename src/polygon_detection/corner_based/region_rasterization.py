import numpy as np
from numba import njit


@njit(cache=True, inline="always")
def _edge_intersect_x(x0, y0, x1, y1, scan_y):
    """
    x-coordinate where edge (x0,y0)->(x1,y1) intersects horizontal line y=scan_y.
    Caller must ensure y0 != y1 and scan_y is inside the edge's y range.
    """
    return x0 + (scan_y - y0) * (x1 - x0) / (y1 - y0)


@njit(cache=True, inline="always")
def _scanline_crosses(y0, y1, scan_y):
    """
    Half-open scanline rule:
        include lower endpoint, exclude upper endpoint.

    This avoids double-counting horizontal/shared boundaries.
    """
    if y0 < y1:
        return y0 <= scan_y and scan_y < y1
    else:
        return y1 <= scan_y and scan_y < y0


@njit(cache=True)
def rasterize_quad_count_world(
    quad,
    n_x,
    n_y,
    quantization_step,
    counts,
):
    """
    Rasterize one convex quad into the cell grid.

    Parameters
    ----------
    quad:
        shape (4, 2), vertices in image/world pixel coordinates.
        Vertices should be ordered clockwise or counterclockwise.
    n_x, n_y:
        cell grid dimensions.
    quantization_step:
        cell size in image pixels.
    counts:
        shape (n_x * n_y,), int32
    """
    inv_q = 1.0 / quantization_step

    # Convert vertices to cell coordinates.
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

    # Cell center y is yi + 0.5.
    yi0 = int(np.ceil(min_y - 0.5))
    yi1 = int(np.floor(max_y - 0.5))

    if yi0 < 0:
        yi0 = 0
    if yi1 >= n_y:
        yi1 = n_y - 1

    for yi in range(yi0, yi1 + 1):
        scan_y = yi + 0.5

        hit_count = 0
        hit_x0 = 0.0
        hit_x1 = 0.0

        # Edge 0 -> 1
        if _scanline_crosses(y0, y1, scan_y):
            hit_x0 = _edge_intersect_x(x0, y0, x1, y1, scan_y)
            hit_count += 1

        # Edge 1 -> 2
        if _scanline_crosses(y1, y2, scan_y):
            x = _edge_intersect_x(x1, y1, x2, y2, scan_y)
            if hit_count == 0:
                hit_x0 = x
            else:
                hit_x1 = x
            hit_count += 1

        # Edge 2 -> 3
        if _scanline_crosses(y2, y3, scan_y):
            x = _edge_intersect_x(x2, y2, x3, y3, scan_y)
            if hit_count == 0:
                hit_x0 = x
            else:
                hit_x1 = x
            hit_count += 1

        # Edge 3 -> 0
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

        # Cell center x is xi + 0.5.
        xi0 = int(np.ceil(hit_x0 - 0.5))
        xi1 = int(np.floor(hit_x1 - 0.5))

        if xi0 < 0:
            xi0 = 0
        if xi1 >= n_x:
            xi1 = n_x - 1

        row_base = yi * n_x
        for xi in range(xi0, xi1 + 1):
            counts[row_base + xi] += 1


@njit(cache=True)
def rasterize_quad_fill_world(
    quad,
    n_x,
    n_y,
    quantization_step,
    segment_id,
    region_id,
    write_offsets,
    hit_segment_ids,
    hit_region_ids,
):
    """
    Fill CSR arrays for one convex quad.
    """
    inv_q = 1.0 / quantization_step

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

    yi0 = int(np.ceil(min_y - 0.5))
    yi1 = int(np.floor(max_y - 0.5))

    if yi0 < 0:
        yi0 = 0
    if yi1 >= n_y:
        yi1 = n_y - 1

    for yi in range(yi0, yi1 + 1):
        scan_y = yi + 0.5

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

        xi0 = int(np.ceil(hit_x0 - 0.5))
        xi1 = int(np.floor(hit_x1 - 0.5))

        if xi0 < 0:
            xi0 = 0
        if xi1 >= n_x:
            xi1 = n_x - 1

        row_base = yi * n_x
        for xi in range(xi0, xi1 + 1):
            cell_idx = row_base + xi
            pos = write_offsets[cell_idx]

            hit_segment_ids[pos] = segment_id
            hit_region_ids[pos] = region_id

            write_offsets[cell_idx] = pos + 1


@njit(cache=True)
def build_cell_hit_csr_from_butterfly_quads(
    w,
    h,
    quantization_step,
    polys,
):
    """
    Build CSR membership from precomputed butterfly quads.

    Parameters
    ----------
    polys:
        shape (n_segments, 3, 4, 2)

    Returns
    -------
    offsets:
        shape (n_cells + 1,)
    hit_segment_ids:
        shape (total_hits,)
    hit_region_ids:
        shape (total_hits,)
    counts:
        shape (n_cells,)
    """
    n_x = int(round(w / quantization_step))
    n_y = int(round(h / quantization_step))
    n_cells = n_x * n_y

    n_segments = polys.shape[0]

    counts = np.zeros(n_cells, dtype=np.int32)
    max_count = 0

    # Pass 1: count hits.
    for seg_idx in range(n_segments):
        for region_id in range(3):
            rasterize_quad_count_world(
                polys[seg_idx, region_id],
                n_x,
                n_y,
                quantization_step,
                counts,
            )

    offsets = np.empty(n_cells + 1, dtype=np.int32)
    offsets[0] = 0

    for i in range(n_cells):
        offsets[i + 1] = offsets[i] + counts[i]
        max_count = max(max_count, counts[i])

    total_hits = offsets[n_cells]

    hit_segment_ids = np.empty(total_hits, dtype=np.int32)
    hit_region_ids = np.empty(total_hits, dtype=np.int8)

    write_offsets = offsets[:-1].copy()

    # Pass 2: fill hits.
    for seg_idx in range(n_segments):
        for region_id in range(3):
            rasterize_quad_fill_world(
                polys[seg_idx, region_id],
                n_x,
                n_y,
                quantization_step,
                seg_idx,
                region_id,
                write_offsets,
                hit_segment_ids,
                hit_region_ids,
            )

    return offsets, hit_segment_ids, hit_region_ids, counts, max_count
