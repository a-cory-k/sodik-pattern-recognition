from __future__ import annotations

import math
from pathlib import Path
from typing import Optional

import numpy as np

try:
    from .corner_xy_pixel_scan_generation import (
        _channel_dir,
        _channel_theta,
        _direction_channel,
        _matching_channel,
    )
except ImportError:  # useful when this file is copied into a flat debug folder
    from corner_xy_pixel_scan_generation import (  # type: ignore
        _channel_dir,
        _channel_theta,
        _direction_channel,
        _matching_channel,
    )


def _theta_count(theta_bin_size: float) -> int:
    if theta_bin_size <= 0.0:
        return 1
    return max(1, int(round(math.pi / float(theta_bin_size))))


def _channels_match_within_radius(
    channel_a: int,
    channel_b: int,
    theta_radius: int,
    theta_count: int,
) -> bool:
    theta_a = _channel_theta(int(channel_a))
    dir_a = _channel_dir(int(channel_a))
    for delta in range(-int(theta_radius), int(theta_radius) + 1):
        if _matching_channel(theta_a, dir_a, delta, theta_count) == channel_b:
            return True
    return False


def _corner_channel_relation(
    channel_a: int,
    channel_b: int,
    other_channel_a: int,
    other_channel_b: int,
    theta_radius: int,
    theta_count: int,
) -> int:
    direct = _channels_match_within_radius(channel_a, other_channel_a, theta_radius, theta_count)
    direct = direct and _channels_match_within_radius(channel_b, other_channel_b, theta_radius, theta_count)
    if direct:
        return 1
    swapped = _channels_match_within_radius(channel_a, other_channel_b, theta_radius, theta_count)
    swapped = swapped and _channels_match_within_radius(channel_b, other_channel_a, theta_radius, theta_count)
    if swapped:
        return 2
    return 0


def _offset_side_components(
    dx: int,
    dy: int,
    theta_idx: int,
    theta_bin_size: float,
    xy_bin_size: float,
    *,
    theta_is_side_direction: bool = False,
) -> tuple[float, float, float, float]:
    """Return (distance, abs_normal, abs_tangent, normal_fraction)."""
    ox = float(dx) * float(xy_bin_size)
    oy = float(dy) * float(xy_bin_size)
    dist = math.hypot(ox, oy)
    if dist == 0.0:
        return 0.0, 0.0, 0.0, 0.0

    theta = float(theta_idx) * float(theta_bin_size)
    if theta_is_side_direction:
        tx = math.cos(theta)
        ty = math.sin(theta)
        nx = -math.sin(theta)
        ny = math.cos(theta)
    else:
        nx = math.cos(theta)
        ny = math.sin(theta)
        tx = -math.sin(theta)
        ty = math.cos(theta)

    p = abs(ox * nx + oy * ny)
    q = abs(ox * tx + oy * ty)
    return dist, p, q, p / dist


def _offset_side_test_weight(
    dx: int,
    dy: int,
    theta_idx: int,
    theta_bin_size: float,
    xy_bin_size: float,
    radius_px: float,
    min_normal_step_px: float,
    tangent_slack_px: float,
    max_tangent_over_normal: float,
    *,
    theta_is_side_direction: bool = False,
) -> float:
    dist, p, q, frac = _offset_side_components(
        dx,
        dy,
        theta_idx,
        theta_bin_size,
        xy_bin_size,
        theta_is_side_direction=theta_is_side_direction,
    )
    if dist == 0.0 or dist > float(radius_px):
        return 0.0
    if p < float(min_normal_step_px):
        return 0.0
    tangent_limit = max(0.0, float(tangent_slack_px)) + max(0.0, float(max_tangent_over_normal)) * p
    if q > tangent_limit:
        return 0.0
    return frac


def _directional_tested_side_other_wins(
    score_a: float,
    score_b: float,
    other_score_a: float,
    other_score_b: float,
    check_a: bool,
    check_b: bool,
    eps: float,
) -> bool:
    if not check_a and not check_b:
        return False
    strictly = False
    if check_a:
        if other_score_a < score_a - eps:
            return False
        if other_score_a > score_a + eps:
            strictly = True
    if check_b:
        if other_score_b < score_b - eps:
            return False
        if other_score_b > score_b + eps:
            strictly = True
    return strictly


def _two_side_score_dominates(
    score_a: float,
    score_b: float,
    other_score_a: float,
    other_score_b: float,
    eps: float,
) -> bool:
    if other_score_a < score_a - eps:
        return False
    if other_score_b < score_b - eps:
        return False
    return other_score_a > score_a + eps or other_score_b > score_b + eps


def _safe_count(corner_counts: np.ndarray, touched_idx: int, max_slots: int) -> int:
    return min(int(corner_counts[int(touched_idx)]), int(max_slots))


def _iter_touched_indices_for_pixel(pixel_offsets: np.ndarray, pixel_idx: int):
    start = int(pixel_offsets[int(pixel_idx)])
    end = int(pixel_offsets[int(pixel_idx) + 1])
    for touched_idx in range(start, end):
        yield touched_idx


def _candidate_line(
    touched_idx: int,
    slot: int,
    touched_pixels: np.ndarray,
    grid_width: int,
    corner_theta_a: np.ndarray,
    corner_theta_b: np.ndarray,
    corner_dir_a: np.ndarray,
    corner_dir_b: np.ndarray,
    corner_score_a: np.ndarray,
    corner_score_b: np.ndarray,
) -> str:
    pix = int(touched_pixels[int(touched_idx)])
    x = pix % int(grid_width)
    y = pix // int(grid_width)
    return (
        f"ti={touched_idx:4d} slot={slot:2d} xy=({x:4d},{y:4d}) "
        f"theta=({int(corner_theta_a[touched_idx, slot])},{int(corner_theta_b[touched_idx, slot])}) "
        f"dir=({int(corner_dir_a[touched_idx, slot])},{int(corner_dir_b[touched_idx, slot])}) "
        f"score=({float(corner_score_a[touched_idx, slot]):.6g},{float(corner_score_b[touched_idx, slot]):.6g})"
    )


def find_candidates_by_score(
    *,
    touched_pixels: np.ndarray,
    grid_width: int,
    corner_counts: np.ndarray,
    corner_score_a: np.ndarray,
    corner_score_b: np.ndarray,
    score_a: float,
    score_b: float,
    score_tol: float = 1e-3,
    x_min: Optional[int] = None,
    x_max: Optional[int] = None,
    y_min: Optional[int] = None,
    y_max: Optional[int] = None,
) -> list[tuple[int, int, int, int]]:
    """Return [(touched_idx, slot, x, y), ...] matching scores and optional xy box."""
    out: list[tuple[int, int, int, int]] = []
    max_slots = corner_score_a.shape[1]
    for touched_idx in range(len(touched_pixels)):
        pix = int(touched_pixels[touched_idx])
        x = pix % int(grid_width)
        y = pix // int(grid_width)
        if x_min is not None and x < x_min:
            continue
        if x_max is not None and x > x_max:
            continue
        if y_min is not None and y < y_min:
            continue
        if y_max is not None and y > y_max:
            continue
        for slot in range(_safe_count(corner_counts, touched_idx, max_slots)):
            if abs(float(corner_score_a[touched_idx, slot]) - score_a) <= score_tol and abs(
                float(corner_score_b[touched_idx, slot]) - score_b
            ) <= score_tol:
                out.append((touched_idx, slot, x, y))
    return out


def explain_target_suppression(
    *,
    target_touched_idx: int,
    target_slot: int,
    touched_pixels: np.ndarray,
    pixel_offsets: np.ndarray,
    grid_width: int,
    grid_height: int,
    xy_bin_size: float,
    theta_bin_size: float,
    theta_radius: int,
    radius_px: float,
    corner_counts: np.ndarray,
    corner_theta_a: np.ndarray,
    corner_theta_b: np.ndarray,
    corner_dir_a: np.ndarray,
    corner_dir_b: np.ndarray,
    corner_score_a: np.ndarray,
    corner_score_b: np.ndarray,
    score_dominance_epsilon: float = 0.0,
    min_normal_step_px: Optional[float] = None,
    tangent_slack_px: float = 0.0,
    max_tangent_over_normal: float = 1.0,
    theta_is_side_direction: bool = False,
    include_non_suppressors: bool = True,
) -> str:
    """
    Pure-Python replay of the v7 default pair-suppression predicate for one target.

    It prints every compatible neighbor inside radius, the offset geometry for the
    target's A/B sides, whether the full-corner relation is direct/swapped, and
    whether that neighbor suppresses the target by two-side dominance or by the
    directional tested-side rule.
    """
    if min_normal_step_px is None:
        min_normal_step_px = 0.5 * float(xy_bin_size)

    theta_count = _theta_count(theta_bin_size)
    max_slots = corner_theta_a.shape[1]
    radius_bins = int(math.ceil(float(radius_px) / float(xy_bin_size)))

    target_pix = int(touched_pixels[int(target_touched_idx)])
    tx = target_pix % int(grid_width)
    ty = target_pix // int(grid_width)

    theta_a = int(corner_theta_a[target_touched_idx, target_slot])
    theta_b = int(corner_theta_b[target_touched_idx, target_slot])
    channel_a = _direction_channel(theta_a, int(corner_dir_a[target_touched_idx, target_slot]))
    channel_b = _direction_channel(theta_b, int(corner_dir_b[target_touched_idx, target_slot]))
    score_a = float(corner_score_a[target_touched_idx, target_slot])
    score_b = float(corner_score_b[target_touched_idx, target_slot])

    lines: list[str] = []
    lines.append("TARGET")
    lines.append(
        _candidate_line(
            target_touched_idx,
            target_slot,
            touched_pixels,
            grid_width,
            corner_theta_a,
            corner_theta_b,
            corner_dir_a,
            corner_dir_b,
            corner_score_a,
            corner_score_b,
        )
    )
    lines.append("")
    lines.append(
        "Columns: dx dy | rel | scores(mapped) | A:p q w check | B:p q w check | two_side | directional"
    )

    suppressor_count = 0
    compatible_count = 0

    for dy in range(-radius_bins, radius_bins + 1):
        oy = ty + dy
        if oy < 0 or oy >= int(grid_height):
            continue
        for dx in range(-radius_bins, radius_bins + 1):
            ox = tx + dx
            if ox < 0 or ox >= int(grid_width):
                continue
            if dx == 0 and dy == 0:
                # still allow other slots at same pixel below, but weights will be zero
                pass
            if math.hypot(dx * xy_bin_size, dy * xy_bin_size) > radius_px:
                continue

            pixel = oy * int(grid_width) + ox
            for other_touched_idx in _iter_touched_indices_for_pixel(pixel_offsets, pixel):
                for other_slot in range(_safe_count(corner_counts, other_touched_idx, max_slots)):
                    if other_touched_idx == target_touched_idx and other_slot == target_slot:
                        continue

                    other_channel_a = _direction_channel(
                        int(corner_theta_a[other_touched_idx, other_slot]),
                        int(corner_dir_a[other_touched_idx, other_slot]),
                    )
                    other_channel_b = _direction_channel(
                        int(corner_theta_b[other_touched_idx, other_slot]),
                        int(corner_dir_b[other_touched_idx, other_slot]),
                    )
                    relation = _corner_channel_relation(
                        channel_a,
                        channel_b,
                        other_channel_a,
                        other_channel_b,
                        int(theta_radius),
                        theta_count,
                    )
                    if relation == 0:
                        continue
                    compatible_count += 1

                    if relation == 1:
                        rel_name = "direct "
                        other_score_a = float(corner_score_a[other_touched_idx, other_slot])
                        other_score_b = float(corner_score_b[other_touched_idx, other_slot])
                    else:
                        rel_name = "swapped"
                        other_score_a = float(corner_score_b[other_touched_idx, other_slot])
                        other_score_b = float(corner_score_a[other_touched_idx, other_slot])

                    weight_a = _offset_side_test_weight(
                        dx,
                        dy,
                        theta_a,
                        theta_bin_size,
                        xy_bin_size,
                        radius_px,
                        min_normal_step_px,
                        tangent_slack_px,
                        max_tangent_over_normal,
                        theta_is_side_direction=theta_is_side_direction,
                    )
                    weight_b = _offset_side_test_weight(
                        dx,
                        dy,
                        theta_b,
                        theta_bin_size,
                        xy_bin_size,
                        radius_px,
                        min_normal_step_px,
                        tangent_slack_px,
                        max_tangent_over_normal,
                        theta_is_side_direction=theta_is_side_direction,
                    )
                    _, pa, qa, _ = _offset_side_components(
                        dx,
                        dy,
                        theta_a,
                        theta_bin_size,
                        xy_bin_size,
                        theta_is_side_direction=theta_is_side_direction,
                    )
                    _, pb, qb, _ = _offset_side_components(
                        dx,
                        dy,
                        theta_b,
                        theta_bin_size,
                        xy_bin_size,
                        theta_is_side_direction=theta_is_side_direction,
                    )

                    two_side = _two_side_score_dominates(
                        score_a,
                        score_b,
                        other_score_a,
                        other_score_b,
                        float(score_dominance_epsilon),
                    )
                    directional = _directional_tested_side_other_wins(
                        score_a,
                        score_b,
                        other_score_a,
                        other_score_b,
                        weight_a > 0.0,
                        weight_b > 0.0,
                        float(score_dominance_epsilon),
                    )
                    suppresses = two_side or directional
                    if suppresses:
                        suppressor_count += 1
                    if suppresses or include_non_suppressors:
                        prefix = "SUPPRESS " if suppresses else "         "
                        lines.append(
                            prefix
                            + f"dx={dx:2d} dy={dy:2d} | {rel_name} | "
                            + f"mapped=({other_score_a:.6g},{other_score_b:.6g}) | "
                            + f"A:p={pa:.3f} q={qa:.3f} w={weight_a:.3f} chk={int(weight_a>0)} | "
                            + f"B:p={pb:.3f} q={qb:.3f} w={weight_b:.3f} chk={int(weight_b>0)} | "
                            + f"two={int(two_side)} dir={int(directional)} | "
                            + _candidate_line(
                                other_touched_idx,
                                other_slot,
                                touched_pixels,
                                grid_width,
                                corner_theta_a,
                                corner_theta_b,
                                corner_dir_a,
                                corner_dir_b,
                                corner_score_a,
                                corner_score_b,
                            )
                        )

    lines.append("")
    lines.append(f"compatible_neighbors={compatible_count}")
    lines.append(f"suppressors={suppressor_count}")
    return "\n".join(lines)


def save_corner_xy_debug_patch_npz(
    path: str | Path,
    *,
    center_x: int,
    center_y: int,
    patch_radius_bins: int,
    grid_width: int,
    grid_height: int,
    xy_bin_size: float,
    theta_bin_size: float,
    theta_radius: int,
    radius_px: float,
    touched_pixels: np.ndarray,
    pixel_offsets: np.ndarray,
    corner_counts: np.ndarray,
    corner_theta_a: np.ndarray,
    corner_theta_b: np.ndarray,
    corner_dir_a: np.ndarray,
    corner_dir_b: np.ndarray,
    corner_score_a: np.ndarray,
    corner_score_b: np.ndarray,
    corner_keep: Optional[np.ndarray] = None,
) -> Path:
    """
    Save the exact emitted candidates around a failing image patch.

    This is intentionally independent of any guessed printed angles.  It copies
    the true theta bins, dirs, scores, touched_pixels, and optional keep mask.
    Uploading the resulting .npz makes the standalone replay exact.
    """
    x0 = max(0, int(center_x) - int(patch_radius_bins))
    x1 = min(int(grid_width) - 1, int(center_x) + int(patch_radius_bins))
    y0 = max(0, int(center_y) - int(patch_radius_bins))
    y1 = min(int(grid_height) - 1, int(center_y) + int(patch_radius_bins))
    local_w = x1 - x0 + 1
    local_h = y1 - y0 + 1

    selected: list[int] = []
    local_pixels: list[int] = []
    for y in range(y0, y1 + 1):
        for x in range(x0, x1 + 1):
            pix = y * int(grid_width) + x
            for ti in _iter_touched_indices_for_pixel(pixel_offsets, pix):
                selected.append(ti)
                local_pixels.append((y - y0) * local_w + (x - x0))

    selected_arr = np.asarray(selected, dtype=np.int64)
    local_touched_pixels = np.asarray(local_pixels, dtype=np.int64)

    local_offsets = np.zeros(local_w * local_h + 1, dtype=np.int64)
    k = 0
    # selected order above is row-major, so this rebuild is exact for local pixels.
    for pix in range(local_w * local_h):
        local_offsets[pix] = k
        while k < len(local_touched_pixels) and int(local_touched_pixels[k]) == pix:
            k += 1
    local_offsets[local_w * local_h] = k

    arrays = {
        "center_x": np.asarray(center_x, dtype=np.int64),
        "center_y": np.asarray(center_y, dtype=np.int64),
        "x0": np.asarray(x0, dtype=np.int64),
        "y0": np.asarray(y0, dtype=np.int64),
        "grid_width": np.asarray(local_w, dtype=np.int64),
        "grid_height": np.asarray(local_h, dtype=np.int64),
        "global_grid_width": np.asarray(grid_width, dtype=np.int64),
        "global_grid_height": np.asarray(grid_height, dtype=np.int64),
        "xy_bin_size": np.asarray(xy_bin_size, dtype=np.float64),
        "theta_bin_size": np.asarray(theta_bin_size, dtype=np.float64),
        "theta_radius": np.asarray(theta_radius, dtype=np.int64),
        "radius_px": np.asarray(radius_px, dtype=np.float64),
        "touched_pixels": local_touched_pixels,
        "pixel_offsets": local_offsets,
        "source_touched_indices": selected_arr,
        "corner_counts": corner_counts[selected_arr].copy(),
        "corner_theta_a": corner_theta_a[selected_arr].copy(),
        "corner_theta_b": corner_theta_b[selected_arr].copy(),
        "corner_dir_a": corner_dir_a[selected_arr].copy(),
        "corner_dir_b": corner_dir_b[selected_arr].copy(),
        "corner_score_a": corner_score_a[selected_arr].copy(),
        "corner_score_b": corner_score_b[selected_arr].copy(),
    }
    if corner_keep is not None:
        arrays["corner_keep"] = corner_keep[selected_arr].copy()

    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **arrays)
    return out


def save_corner_xy_debug_rect_npz(
    path: str | Path,
    *,
    x_min: int,
    y_min: int,
    x_max: int,
    y_max: int,
    grid_width: int,
    grid_height: int,
    xy_bin_size: float,
    theta_bin_size: float,
    theta_radius: int,
    radius_px: float,
    touched_pixels: np.ndarray,
    pixel_offsets: np.ndarray,
    corner_counts: np.ndarray,
    corner_theta_a: np.ndarray,
    corner_theta_b: np.ndarray,
    corner_dir_a: np.ndarray,
    corner_dir_b: np.ndarray,
    corner_score_a: np.ndarray,
    corner_score_b: np.ndarray,
    corner_keep: Optional[np.ndarray] = None,
    filter_theta_a_deg: Optional[float] = None,
    filter_dir_a: Optional[int] = None,
    filter_theta_b_deg: Optional[float] = None,
    filter_dir_b: Optional[int] = None,
    filter_theta_tolerance_deg: float = 0.0,
) -> Path:
    """
    Save the exact emitted candidates inside an inclusive global xy rectangle.

    The saved grid is local to the rectangle, but source_touched_indices and
    x0/y0 preserve the mapping back to the full detector grid.
    """
    x0 = max(0, int(x_min))
    y0 = max(0, int(y_min))
    x1 = min(int(grid_width) - 1, int(x_max))
    y1 = min(int(grid_height) - 1, int(y_max))
    if x1 < x0 or y1 < y0:
        raise ValueError(
            f"empty debug rectangle after clipping: ({x_min}, {y_min})..({x_max}, {y_max})"
        )

    local_w = x1 - x0 + 1
    local_h = y1 - y0 + 1

    use_direction_filter = (
        filter_theta_a_deg is not None
        and filter_dir_a is not None
        and filter_theta_b_deg is not None
        and filter_dir_b is not None
    )
    target_theta_a = math.radians(float(filter_theta_a_deg or 0.0)) % math.pi
    target_theta_b = math.radians(float(filter_theta_b_deg or 0.0)) % math.pi
    theta_tolerance = math.radians(float(filter_theta_tolerance_deg))

    selected: list[int] = []
    local_pixels: list[int] = []
    selected_slots: list[list[int]] = []
    for y in range(y0, y1 + 1):
        for x in range(x0, x1 + 1):
            pix = y * int(grid_width) + x
            for ti in _iter_touched_indices_for_pixel(pixel_offsets, pix):
                slots: list[int] = []
                count = _safe_count(corner_counts, ti, corner_theta_a.shape[1])
                for slot in range(count):
                    if not use_direction_filter or _corner_matches_direction_filter(
                        int(corner_theta_a[ti, slot]),
                        int(corner_dir_a[ti, slot]),
                        int(corner_theta_b[ti, slot]),
                        int(corner_dir_b[ti, slot]),
                        float(theta_bin_size),
                        target_theta_a,
                        int(filter_dir_a or 0),
                        target_theta_b,
                        int(filter_dir_b or 0),
                        theta_tolerance,
                    ):
                        slots.append(slot)
                if len(slots) == 0:
                    continue
                selected.append(ti)
                local_pixels.append((y - y0) * local_w + (x - x0))
                selected_slots.append(slots)

    selected_arr = np.asarray(selected, dtype=np.int64)
    local_touched_pixels = np.asarray(local_pixels, dtype=np.int64)

    local_offsets = np.zeros(local_w * local_h + 1, dtype=np.int64)
    k = 0
    for pix in range(local_w * local_h):
        local_offsets[pix] = k
        while k < len(local_touched_pixels) and int(local_touched_pixels[k]) == pix:
            k += 1
    local_offsets[local_w * local_h] = k

    max_slots = corner_theta_a.shape[1]
    local_corner_counts = np.zeros((len(selected_slots),), dtype=corner_counts.dtype)
    local_corner_theta_a = np.zeros((len(selected_slots), max_slots), dtype=corner_theta_a.dtype)
    local_corner_theta_b = np.zeros((len(selected_slots), max_slots), dtype=corner_theta_b.dtype)
    local_corner_dir_a = np.zeros((len(selected_slots), max_slots), dtype=corner_dir_a.dtype)
    local_corner_dir_b = np.zeros((len(selected_slots), max_slots), dtype=corner_dir_b.dtype)
    local_corner_score_a = np.zeros((len(selected_slots), max_slots), dtype=corner_score_a.dtype)
    local_corner_score_b = np.zeros((len(selected_slots), max_slots), dtype=corner_score_b.dtype)
    local_corner_keep = None
    if corner_keep is not None:
        local_corner_keep = np.zeros((len(selected_slots), max_slots), dtype=corner_keep.dtype)

    for local_idx, source_slots in enumerate(selected_slots):
        source_touched_idx = int(selected_arr[local_idx])
        local_corner_counts[local_idx] = len(source_slots)
        for out_slot, source_slot in enumerate(source_slots):
            local_corner_theta_a[local_idx, out_slot] = corner_theta_a[source_touched_idx, source_slot]
            local_corner_theta_b[local_idx, out_slot] = corner_theta_b[source_touched_idx, source_slot]
            local_corner_dir_a[local_idx, out_slot] = corner_dir_a[source_touched_idx, source_slot]
            local_corner_dir_b[local_idx, out_slot] = corner_dir_b[source_touched_idx, source_slot]
            local_corner_score_a[local_idx, out_slot] = corner_score_a[source_touched_idx, source_slot]
            local_corner_score_b[local_idx, out_slot] = corner_score_b[source_touched_idx, source_slot]
            if local_corner_keep is not None:
                local_corner_keep[local_idx, out_slot] = corner_keep[source_touched_idx, source_slot]

    arrays = {
        "x_min": np.asarray(x0, dtype=np.int64),
        "y_min": np.asarray(y0, dtype=np.int64),
        "x_max": np.asarray(x1, dtype=np.int64),
        "y_max": np.asarray(y1, dtype=np.int64),
        "x0": np.asarray(x0, dtype=np.int64),
        "y0": np.asarray(y0, dtype=np.int64),
        "grid_width": np.asarray(local_w, dtype=np.int64),
        "grid_height": np.asarray(local_h, dtype=np.int64),
        "global_grid_width": np.asarray(grid_width, dtype=np.int64),
        "global_grid_height": np.asarray(grid_height, dtype=np.int64),
        "xy_bin_size": np.asarray(xy_bin_size, dtype=np.float64),
        "theta_bin_size": np.asarray(theta_bin_size, dtype=np.float64),
        "theta_radius": np.asarray(theta_radius, dtype=np.int64),
        "radius_px": np.asarray(radius_px, dtype=np.float64),
        "touched_pixels": local_touched_pixels,
        "pixel_offsets": local_offsets,
        "source_touched_indices": selected_arr,
        "corner_counts": local_corner_counts,
        "corner_theta_a": local_corner_theta_a,
        "corner_theta_b": local_corner_theta_b,
        "corner_dir_a": local_corner_dir_a,
        "corner_dir_b": local_corner_dir_b,
        "corner_score_a": local_corner_score_a,
        "corner_score_b": local_corner_score_b,
        "direction_filter_enabled": np.asarray(use_direction_filter, dtype=np.bool_),
    }
    if use_direction_filter:
        arrays["filter_theta_a_deg"] = np.asarray(filter_theta_a_deg, dtype=np.float64)
        arrays["filter_dir_a"] = np.asarray(filter_dir_a, dtype=np.int64)
        arrays["filter_theta_b_deg"] = np.asarray(filter_theta_b_deg, dtype=np.float64)
        arrays["filter_dir_b"] = np.asarray(filter_dir_b, dtype=np.int64)
        arrays["filter_theta_tolerance_deg"] = np.asarray(
            filter_theta_tolerance_deg,
            dtype=np.float64,
        )
    if local_corner_keep is not None:
        arrays["corner_keep"] = local_corner_keep

    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **arrays)
    return out


def _angle_distance_mod_pi(a: float, b: float) -> float:
    delta = abs((float(a) - float(b)) % math.pi)
    return min(delta, math.pi - delta)


def _side_matches_direction_filter(
    theta_idx: int,
    direction: int,
    theta_bin_size: float,
    target_theta: float,
    target_direction: int,
    theta_tolerance: float,
) -> bool:
    if int(direction) != int(target_direction):
        return False
    theta = (float(theta_idx) * float(theta_bin_size)) % math.pi
    return _angle_distance_mod_pi(theta, target_theta) <= theta_tolerance


def _corner_matches_direction_filter(
    theta_a: int,
    dir_a: int,
    theta_b: int,
    dir_b: int,
    theta_bin_size: float,
    target_theta_a: float,
    target_dir_a: int,
    target_theta_b: float,
    target_dir_b: int,
    theta_tolerance: float,
) -> bool:
    direct = _side_matches_direction_filter(
        theta_a,
        dir_a,
        theta_bin_size,
        target_theta_a,
        target_dir_a,
        theta_tolerance,
    ) and _side_matches_direction_filter(
        theta_b,
        dir_b,
        theta_bin_size,
        target_theta_b,
        target_dir_b,
        theta_tolerance,
    )
    if direct:
        return True
    return _side_matches_direction_filter(
        theta_a,
        dir_a,
        theta_bin_size,
        target_theta_b,
        target_dir_b,
        theta_tolerance,
    ) and _side_matches_direction_filter(
        theta_b,
        dir_b,
        theta_bin_size,
        target_theta_a,
        target_dir_a,
        theta_tolerance,
    )


def load_debug_patch_npz(path: str | Path) -> dict[str, np.ndarray]:
    data = np.load(path, allow_pickle=False)
    return {k: data[k] for k in data.files}
