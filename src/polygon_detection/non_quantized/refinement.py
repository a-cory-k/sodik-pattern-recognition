from __future__ import annotations

import math

import cv2
import numpy as np
import numba as nb


def _ensure_gray_uint8(image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if image.ndim == 3 and image.shape[2] == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()

    if gray.dtype != np.uint8:
        if np.issubdtype(gray.dtype, np.floating):
            scaled = np.clip(gray, 0.0, 1.0)
            gray_u8 = (scaled * 255.0).astype(np.uint8)
        else:
            gray_u8 = np.clip(gray, 0, 255).astype(np.uint8)
    else:
        gray_u8 = gray

    gray_f32 = gray_u8.astype(np.float32)
    return gray_u8, gray_f32


def extract_edge_points_with_orientation(image: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    gray_u8, gray_f32 = _ensure_gray_uint8(image)

    edges = cv2.Canny(gray_u8, 50, 150, L2gradient=True)
    if edges is None:
        return (
            np.empty((0, 2), np.float64),
            np.empty((0, 2), np.float64),
            np.empty(0, np.float64),
        )

    gy = cv2.Sobel(gray_f32, cv2.CV_32F, 0, 1, ksize=3)
    gx = cv2.Sobel(gray_f32, cv2.CV_32F, 1, 0, ksize=3)
    grad_mag = np.sqrt(gx * gx + gy * gy) + 1e-6

    ys, xs = np.nonzero(edges)
    if ys.size == 0:
        return (
            np.empty((0, 2), np.float64),
            np.empty((0, 2), np.float64),
            np.empty(0, np.float64),
        )

    pts = np.stack((xs.astype(np.float64), ys.astype(np.float64)), axis=1)
    tangents = np.stack((-gy[ys, xs], gx[ys, xs]), axis=1).astype(np.float64)
    norms = np.linalg.norm(tangents, axis=1, keepdims=True) + 1e-9
    tangents = tangents / norms

    strength = grad_mag[ys, xs].astype(np.float64)
    max_strength = np.max(strength)
    if max_strength > 0.0:
        strength = strength / max_strength
    else:
        strength.fill(1.0)

    return pts, tangents, strength


@nb.njit(cache=True)
def _collect_edge_points_for_quad(points: np.ndarray,
                                  quad: np.ndarray,
                                  margin: float) -> np.ndarray:
    count = points.shape[0]
    num_sides = quad.shape[0]

    low_x = quad[0, 0]
    low_y = quad[0, 1]
    high_x = quad[0, 0]
    high_y = quad[0, 1]

    for i in range(1, num_sides):
        if quad[i, 0] < low_x:
            low_x = quad[i, 0]
        if quad[i, 0] > high_x:
            high_x = quad[i, 0]
        if quad[i, 1] < low_y:
            low_y = quad[i, 1]
        if quad[i, 1] > high_y:
            high_y = quad[i, 1]

    low_x -= margin
    low_y -= margin
    high_x += margin
    high_y += margin

    result = np.empty(count, dtype=np.int64)
    result_count = 0

    for i in range(count):
        px = points[i, 0]
        py = points[i, 1]

        if not (px >= low_x and px <= high_x and py >= low_y and py <= high_y):
            continue

        if not (math.isfinite(px) and math.isfinite(py)):
            continue

        min_dist = math.inf

        for k in range(num_sides):
            ax = quad[k, 0]
            ay = quad[k, 1]
            bx = quad[(k + 1) % num_sides, 0]
            by = quad[(k + 1) % num_sides, 1]

            abx = bx - ax
            aby = by - ay
            ab2 = abx * abx + aby * aby

            if not math.isfinite(ab2) or ab2 <= 1e-9:
                continue

            apx = px - ax
            apy = py - ay
            dot_val = apx * abx + apy * aby
            t = dot_val / ab2

            if t < 0.0:
                t = 0.0
            elif t > 1.0:
                t = 1.0

            proj_x = ax + t * abx
            proj_y = ay + t * aby

            dx = px - proj_x
            dy = py - proj_y
            edge_dist = math.sqrt(dx * dx + dy * dy)

            if edge_dist < min_dist:
                min_dist = edge_dist

        if min_dist <= margin:
            result[result_count] = i
            result_count += 1

    return result[:result_count]


@nb.njit(cache=True)
def _quad_area(quad: np.ndarray) -> float:
    n = quad.shape[0]
    area = 0.0
    for i in range(n):
        j = (i + 1) % n
        area += quad[i, 0] * quad[j, 1]
        area -= quad[j, 0] * quad[i, 1]
    return 0.5 * abs(area)


@nb.njit(cache=True)
def _side_band_metrics_nb(points: np.ndarray,
                          tangents: np.ndarray,
                          quad: np.ndarray,
                          side_idx: int,
                          margin: float,
                          orientation_cos: float,
                          distance_threshold: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    count = points.shape[0]
    mask = np.zeros(count, dtype=np.bool_)
    orientation = np.zeros(count, dtype=np.float64)
    lateral = np.zeros(count, dtype=np.float64)
    longitudinal = np.zeros(count, dtype=np.float64)

    start = quad[side_idx]
    end = quad[(side_idx + 1) % quad.shape[0]]
    segment_x = end[0] - start[0]
    segment_y = end[1] - start[1]
    length = math.sqrt(segment_x * segment_x + segment_y * segment_y)
    if not math.isfinite(length) or length <= 1e-6:
        return mask, orientation, lateral, longitudinal

    inv_len = 1.0 / length
    dir_x = segment_x * inv_len
    dir_y = segment_y * inv_len
    normal_x = -dir_y
    normal_y = dir_x

    limit_long_low = -margin
    limit_long_high = length + margin
    dist_limit = distance_threshold

    for idx in range(count):
        px = points[idx, 0]
        py = points[idx, 1]
        tx = tangents[idx, 0]
        ty = tangents[idx, 1]

        rel_x = px - start[0]
        rel_y = py - start[1]

        long_val = rel_x * dir_x + rel_y * dir_y
        lat_val = rel_x * normal_x + rel_y * normal_y

        orient_val = abs(tx * dir_x + ty * dir_y)

        orientation[idx] = orient_val
        lateral[idx] = lat_val
        longitudinal[idx] = long_val

        if (long_val >= limit_long_low and long_val <= limit_long_high and
                abs(lat_val) <= dist_limit and orient_val >= orientation_cos):
            mask[idx] = True

    return mask, orientation, lateral, longitudinal


@nb.njit(cache=True)
def _fit_infinite_line_nb(points: np.ndarray,
                          strengths: np.ndarray,
                          orientations: np.ndarray,
                          fallback_point: np.ndarray,
                          fallback_dir: np.ndarray) -> tuple[bool, np.ndarray, np.ndarray]:
    count = points.shape[0]
    mean = np.zeros(2, dtype=np.float64)
    direction = np.zeros(2, dtype=np.float64)

    if count < 2:
        return False, mean, direction

    weights = np.zeros(count, dtype=np.float64)
    has_strength = strengths.shape[0] == count
    has_orientation = orientations.shape[0] == count

    for i in range(count):
        w = 1.0
        if has_strength:
            val = strengths[i]
            if val < 0.0:
                val = -val
            w *= val
        # if has_orientation:
        #     o = orientations[i]
        #     if o < 1e-3:
        #         o = 1e-3
        #     w *= o
        if not math.isfinite(w) or w <= 0.0:
            w = 1e-9
        weights[i] = w

    w_sum = 0.0
    for i in range(count):
        w_sum += weights[i]
    if w_sum <= 1e-6:
        return False, mean, direction

    inv_sum = 1.0 / w_sum
    for i in range(count):
        mean[0] += points[i, 0] * weights[i]
        mean[1] += points[i, 1] * weights[i]
    mean[0] *= inv_sum
    mean[1] *= inv_sum

    c00 = 0.0
    c01 = 0.0
    c11 = 0.0
    for i in range(count):
        dx = points[i, 0] - mean[0]
        dy = points[i, 1] - mean[1]
        w = weights[i]
        c00 += w * dx * dx
        c01 += w * dx * dy
        c11 += w * dy * dy
    c00 *= inv_sum
    c01 *= inv_sum
    c11 *= inv_sum

    trace = c00 + c11
    det = c00 * c11 - c01 * c01
    disc = trace * trace - 4.0 * det
    if disc < 0.0:
        disc = 0.0
    sqrt_disc = math.sqrt(disc)
    lambda1 = 0.5 * (trace + sqrt_disc)

    a = c00 - lambda1
    b = c01
    if abs(b) > abs(a):
        vx = b
        vy = lambda1 - c00
    else:
        vx = lambda1 - c11
        vy = b

    norm_v = math.hypot(vx, vy)
    if norm_v <= 1e-12:
        fb_len = math.hypot(fallback_dir[0], fallback_dir[1])
        if fb_len <= 1e-12:
            return False, mean, direction
        direction[0] = fallback_dir[0] / fb_len
        direction[1] = fallback_dir[1] / fb_len
    else:
        inv_norm = 1.0 / norm_v
        direction[0] = vx * inv_norm
        direction[1] = vy * inv_norm

    fb_len = math.hypot(fallback_dir[0], fallback_dir[1])
    if fb_len > 1e-12:
        dot = direction[0] * fallback_dir[0] + direction[1] * fallback_dir[1]
        if dot < 0.0:
            direction[0] = -direction[0]
            direction[1] = -direction[1]

    return True, mean, direction


@nb.njit(cache=True)
def _cross_2d(a: np.ndarray, b: np.ndarray) -> float:
    return a[0] * b[1] - a[1] * b[0]


@nb.njit(cache=True)
def _intersect_lines(p0: np.ndarray,
                     d0: np.ndarray,
                     p1: np.ndarray,
                     d1: np.ndarray,
                     fallback: np.ndarray) -> np.ndarray:
    denom = _cross_2d(d0, d1)
    if abs(denom) <= 1e-9:
        return fallback.copy()

    diff = p1 - p0
    t = _cross_2d(diff, d1) / denom
    intersection = p0 + t * d0

    if not math.isfinite(intersection[0]) or not math.isfinite(intersection[1]):
        return fallback.copy()

    return intersection


def refine_quads_with_edges(image: np.ndarray,
                            quads: np.ndarray,
                            edge_points: np.ndarray,
                            edge_tangents: np.ndarray,
                            edge_strength: np.ndarray,
                            margin: float,
                            orientation_threshold_deg: float,
                            distance_threshold: float) -> np.ndarray:
    if quads.size == 0 or edge_points.shape[0] == 0:
        return quads

    orientation_cos = math.cos(math.radians(orientation_threshold_deg))
    dist_limit = float(distance_threshold)

    refined = quads.copy()
    for idx, quad in enumerate(quads):
        quad_idx = _collect_edge_points_for_quad(edge_points, quad, margin)
        if quad_idx.size == 0:
            continue

        quad_pts = edge_points[quad_idx]
        quad_tangents = edge_tangents[quad_idx]
        quad_strength = edge_strength[quad_idx]

        num_sides = quad.shape[0]
        line_points: list[np.ndarray] = []
        line_dirs: list[np.ndarray] = []
        line_ok: list[bool] = []
        combined_mask = np.zeros(quad_pts.shape[0], dtype=bool)

        for side_idx in range(num_sides):
            mask, orient_all, lateral_all, longitudinal_all = _side_band_metrics_nb(
                quad_pts,
                quad_tangents,
                quad,
                side_idx,
                margin,
                orientation_cos,
                dist_limit,
            )

            mask_bool = mask.astype(bool, copy=False)
            if mask_bool.any():
                combined_mask |= mask_bool

            side_points = quad_pts[mask_bool]
            side_strength = quad_strength[mask_bool]
            side_orient = orient_all[mask_bool]

            start_orig = refined[idx][side_idx]
            end_orig = refined[idx][(side_idx + 1) % num_sides]
            fallback_point = 0.5 * (start_orig + end_orig)
            fallback_dir = end_orig - start_orig

            ok, line_point, line_dir = _fit_infinite_line_nb(
                side_points,
                side_strength,
                side_orient,
                fallback_point,
                fallback_dir,
            )

            if ok:
                line_points.append(line_point)
                line_dirs.append(line_dir)
            else:
                line_points.append(fallback_point.astype(np.float64))
                line_dirs.append(fallback_dir.astype(np.float64))
            line_ok.append(bool(ok))

        if not any(line_ok):
            continue

        updated = refined[idx].copy()
        for v_idx in range(num_sides):
            prev_idx = (v_idx - 1) % num_sides
            curr_idx = v_idx

            if not (line_ok[prev_idx] and line_ok[curr_idx]):
                continue

            intersect = _intersect_lines(
                line_points[prev_idx],
                line_dirs[prev_idx],
                line_points[curr_idx],
                line_dirs[curr_idx],
                refined[idx][v_idx],
            )

            updated[v_idx] = intersect

        if not np.isfinite(updated).all():
            continue

        old_area = _quad_area(refined[idx])
        new_area = _quad_area(updated)
        area_ratio = abs(new_area - old_area) / \
            old_area if old_area > 1e-3 else 0.0

        max_shift = np.max(np.linalg.norm(updated - refined[idx], axis=1))
        if area_ratio > 0.5 or max_shift > 3.0 * margin:
            continue

        refined[idx] = updated

    return refined
