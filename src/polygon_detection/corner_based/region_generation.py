import numpy as np
from numba import get_num_threads, get_thread_id, njit, prange

from .fill_intervals import first_intersection_viable_regions_main_segment_and_min_dist_bounded


# -----------------------------------------------------------------------------
# Butterfly polygon generation
# -----------------------------------------------------------------------------

@njit(cache=True, inline="always")
def _write_local_point_as_world(
    polys,
    seg_idx,
    region_idx,
    vertex_idx,
    center_x,
    center_y,
    dir_x,
    dir_y,
    normal_x,
    normal_y,
    local_x,
    local_y,
):
    polys[seg_idx, region_idx, vertex_idx, 0] = (
        center_x + local_x * dir_x + local_y * normal_x
    )
    polys[seg_idx, region_idx, vertex_idx, 1] = (
        center_y + local_x * dir_y + local_y * normal_y
    )


@njit(cache=True, inline="always")
def fill_butterfly_quad_local(
    seg_len,
    band_half_width,
    max_distance,
    segments_angle_tol_tan,
    region_idx,
    quad,
):
    """
    Build one expanded butterfly region quad in segment-local coordinates.

    Region meanings:
        0 = central band
        1 = right wing
        2 = left wing
    """
    b = band_half_width
    butterfly_derivative = segments_angle_tol_tan

    h = 0.5 * seg_len
    if h <= 1e-12:
        h = 1e-12
        seg_len = 2e-12

    # this version includes the segment even if it just touches the radius
    # far_x = h + max_distance

    # This version requires to include both endpoints of the segment
    far_x = max_distance - h

    far_y = butterfly_derivative * (seg_len + max_distance)
    if far_y < b:
        far_y = b

    if region_idx == 0:
        quad[0, 0] = -h
        quad[0, 1] = -b
        quad[1, 0] = h
        quad[1, 1] = -b
        quad[2, 0] = h
        quad[2, 1] = b
        quad[3, 0] = -h
        quad[3, 1] = b
    elif region_idx == 1:
        quad[0, 0] = h
        quad[0, 1] = -b
        quad[1, 0] = far_x
        quad[1, 1] = -far_y
        quad[2, 0] = far_x
        quad[2, 1] = far_y
        quad[3, 0] = h
        quad[3, 1] = b
    else:
        quad[0, 0] = -far_x
        quad[0, 1] = -far_y
        quad[1, 0] = -h
        quad[1, 1] = -b
        quad[2, 0] = -h
        quad[2, 1] = b
        quad[3, 0] = -far_x
        quad[3, 1] = far_y


@njit(cache=True, parallel=True)
def fill_all_butterfly_quads(
    centers: np.ndarray,
    dirs: np.ndarray,
    normals: np.ndarray,
    lens: np.ndarray,
    band_half_width: float,
    max_distance: float,
    segments_angle_tol_tan: np.ndarray,
    polys: np.ndarray,
):
    """
    Builds expanded butterfly coverage polygons for all segments.

    polys shape:
        (n_segments, 3, 4, 2)

    Region meanings:
        0 = central band
        1 = right wing
        2 = left wing
    """
    n_segments = lens.shape[0]

    for seg_idx in prange(n_segments):
        center_x = centers[seg_idx, 0]
        center_y = centers[seg_idx, 1]

        dir_x = dirs[seg_idx, 0]
        dir_y = dirs[seg_idx, 1]

        normal_x = normals[seg_idx, 0]
        normal_y = normals[seg_idx, 1]

        local_quad = np.empty((4, 2), dtype=np.float64)

        for region_idx in range(3):
            fill_butterfly_quad_local(
                lens[seg_idx],
                band_half_width,
                max_distance,
                segments_angle_tol_tan[seg_idx],
                region_idx,
                local_quad,
            )

            for vertex_idx in range(4):
                _write_local_point_as_world(
                    polys,
                    seg_idx,
                    region_idx,
                    vertex_idx,
                    center_x,
                    center_y,
                    dir_x,
                    dir_y,
                    normal_x,
                    normal_y,
                    local_quad[vertex_idx, 0],
                    local_quad[vertex_idx, 1],
                )
