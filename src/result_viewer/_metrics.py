from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from annotation_classes import ImageSample, InstanceAnnotation
from processing import DebugStages

_BAND_HALF_WIDTH = 5.0  # matches PolygonDetectorConfig.band_half_width_px default


_MATCH_RHO_EPSILON = 3.0


@dataclass
class _SideDebugInfo:
    annotation_id: int | None
    side_index: int
    x1: float
    y1: float
    x2: float
    y2: float
    side_fill: float
    largest_gap: float      # in original-image pixels
    orient_side_fill: float
    ep: int
    eo: float
    hough_score: float
    mean_mag: float = 0.0      # mean gradient magnitude along side in [0,1]
    best_S: float = 0.0        # S of best matching detected segment in Hough space
    side_length: float = 0.0   # side length in original-image pixels
    label: str = ""            # display label, e.g. "aruco_id=42"
    # combined angle/rho/overlap/length agreement in [0,1]
    match_confidence: float = 0.0


@dataclass
class _ViewerResult:
    sample: ImageSample
    status: str
    detections: list[InstanceAnnotation] | None = None
    elapsed_ms: float | None = None
    error: str | None = None
    debug_stages: DebugStages | None = None
    side_debug: list[_SideDebugInfo] | None = None
    # annotation_id → best_iou
    iou_by_ann_id: dict[int | None, float] | None = None
    det_precision: float | None = None
    det_recall: float | None = None
    det_f1: float | None = None


def _compute_side_debug(
    sample: ImageSample,
    stages: DebugStages,
) -> list[_SideDebugInfo]:
    """Compute per-side metrics in processing (resized) coordinate space."""
    try:
        from evaluation import (
            _evaluate_edge_detection_sample_rows,
            _evaluate_hough_detection_sample_rows,
        )
    except Exception:
        return []

    try:
        scale = stages.proc_scale
        bw = _BAND_HALF_WIDTH * scale
        proc_sample = _scaled_sample(sample, scale) if abs(
            scale - 1.0) > 1e-6 else sample

        edge_rows = _evaluate_edge_detection_sample_rows(
            proc_sample,
            stages.edge_mask,
            bw,
            stages.angles,
        )
        hough_by_key = {
            (r.annotation_id, r.side_index): r
            for r in _evaluate_hough_detection_sample_rows(
                proc_sample,
                stages.edge_mask,
                stages.angles,
                stages.magnitude,
                stages.delta_theta,
                stages.rho_epsilon,
            )
        }

        ann_labels: dict[int | None, str] = {}
        for ann in sample.annotations:
            attrs = ann.export_attributes()
            if "aruco_id" in attrs:
                ann_labels[ann.id] = f"aruco_id={attrs['aruco_id']}"
            else:
                ann_labels[ann.id] = f"id={ann.id}"

        try:
            from evaluation import _side_hough_params
        except Exception:
            _side_hough_params = None

        result: list[_SideDebugInfo] = []
        for r in edge_rows:
            h = hough_by_key.get((r.annotation_id, r.side_index))
            inv = 1.0 / scale if scale > 1e-9 else 1.0
            mean_mag = _mean_mag_along_side(
                stages.magnitude, r.x1, r.y1, r.x2, r.y2)
            best_S = 0.0
            match_confidence = 0.0
            if _side_hough_params is not None:
                try:
                    theta_gt, _, _, _, _ = _side_hough_params(
                        r.x1, r.y1, r.x2, r.y2)
                    best_S, match_confidence = _best_segment_S(
                        r.x1, r.y1, r.x2, r.y2, theta_gt,
                        stages.segments, stages.delta_theta, _MATCH_RHO_EPSILON,
                    )
                    if r.side_fill < _MATCH_MIN_SIDE_FILL:
                        best_S = 0.0
                        match_confidence = 0.0
                except Exception:
                    pass
            result.append(_SideDebugInfo(
                annotation_id=r.annotation_id,
                side_index=r.side_index,
                x1=r.x1 * inv,
                y1=r.y1 * inv,
                x2=r.x2 * inv,
                y2=r.y2 * inv,
                side_fill=r.side_fill,
                largest_gap=r.largest_gap * inv,
                orient_side_fill=r.orient_side_fill,
                ep=h.ep if h else 0,
                eo=h.eo if h else 0.0,
                hough_score=h.hough_score if h else 0.0,
                mean_mag=mean_mag,
                best_S=best_S,
                side_length=r.side_length * inv,
                label=ann_labels.get(r.annotation_id, f"id={r.annotation_id}"),
                match_confidence=match_confidence,
            ))
        return result
    except Exception:
        return []


def _scaled_sample(sample: ImageSample, scale: float) -> ImageSample:
    scaled_anns = []
    for ann in sample.annotations:
        if ann.polygon is None:
            scaled_anns.append(ann)
            continue
        scaled_ann = InstanceAnnotation(
            track_id=ann.track_id,
            category=ann.category,
            polygon=[[x * scale, y * scale] for x, y in ann.polygon],
            id=ann.id,
            category_name=ann.category_name,
            attributes=ann.attributes,
            raw_attributes=ann.raw_attributes,
            is_occluded=ann.is_occluded,
            score=ann.score,
        )
        scaled_anns.append(scaled_ann)
    return ImageSample(
        image_path=sample.image_path,
        sequence_name=sample.sequence_name,
        filename=sample.filename,
        id=sample.id,
        annotations=scaled_anns,
        image=sample.image,
    )


def _compute_iou_metrics(
    sample: ImageSample,
    stages: DebugStages,
) -> tuple[dict[int | None, float] | None, float | None, float | None, float | None]:
    try:
        from evaluation import evaluate_polygon_iou_sample
        inv = 1.0 / stages.proc_scale if stages.proc_scale > 1e-9 else 1.0
        polygons_orig = stages.polygons * \
            inv if stages.polygons.shape[0] > 0 else stages.polygons
        iou_rows, det_row = evaluate_polygon_iou_sample(sample, polygons_orig)
        iou_by_ann_id = {r.annotation_id: r.best_iou for r in iou_rows}
        return iou_by_ann_id, det_row.precision, det_row.detection_rate, det_row.f1
    except Exception:
        return None, None, None, None


def _best_polygon_per_annotation(
    sample: ImageSample,
    polygons_orig: np.ndarray,
) -> np.ndarray:
    """Keep only the one detected polygon with the highest IoU against each
    GT annotation — same "best match per ground-truth item" idea as
    _best_segment_S for line segments, just at the polygon/IoU level instead
    of the segment/angle-rho level. Candidates that aren't the best match for
    any annotation are dropped entirely (not just deprioritized), so this is
    for decluttering the display, not a general detection filter.
    """
    indices = _best_polygon_indices_per_annotation(sample, polygons_orig)
    return polygons_orig[indices]


def _best_polygon_indices_per_annotation(
    sample: ImageSample,
    polygons_orig: np.ndarray,
) -> list[int]:
    """Same matching as _best_polygon_per_annotation, but returns the winning
    indices into ``polygons_orig`` (sorted) instead of the polygon points
    themselves — needed where a caller must also look up per-index data (e.g.
    recognition results keyed by the original polygon index).
    """
    if polygons_orig.shape[0] == 0 or not sample.annotations:
        return []
    try:
        from evaluation import _annotation_polygon, _quad_iou
    except Exception:
        return []

    best_indices: set[int] = set()
    for annotation in sample.annotations:
        gt_poly = _annotation_polygon(annotation)
        if gt_poly is None:
            continue
        gt_pts = np.asarray(gt_poly, dtype=np.float32)
        best_iou = 0.0
        best_idx = None
        for k in range(polygons_orig.shape[0]):
            iou = _quad_iou(gt_pts, polygons_orig[k])
            if iou > best_iou:
                best_iou = iou
                best_idx = k
        if best_idx is not None:
            best_indices.add(best_idx)

    return sorted(best_indices)

_MATCH_MAX_LENGTH_RATIO = 1.3
_MATCH_MIN_OVERLAP_RATIO = 0.3
_MATCH_MIN_SIDE_FILL = 0.5
_MATCH_RHO_ANGLE_SLACK_DEG = 3.0


def _best_segment_S(
    x1: float, y1: float, x2: float, y2: float,
    theta_gt: float,
    segments: np.ndarray,
    delta_theta: float,
    rho_epsilon: float,
    min_overlap_ratio: float = _MATCH_MIN_OVERLAP_RATIO,
    max_length_ratio: float = _MATCH_MAX_LENGTH_RATIO,
) -> tuple[float, float]:


    if segments.ndim != 2 or segments.shape[0] == 0 or segments.shape[1] < 4:
        return 0.0, 0.0

    side_dx = x2 - x1
    side_dy = y2 - y1
    side_len = float(np.hypot(side_dx, side_dy))
    if side_len <= 1e-9:
        return 0.0, 0.0

    ux = side_dx / side_len
    uy = side_dy / side_len
    normal_x = -uy
    normal_y = ux
    best_quality = 0.0
    best_confidence = 0.0

    for segment in segments:
        if not np.all(np.isfinite(segment[:4])):
            continue
        sx1 = float(segment[0])
        sy1 = float(segment[1])
        sx2 = float(segment[2])
        sy2 = float(segment[3])
        seg_dx = sx2 - sx1
        seg_dy = sy2 - sy1
        seg_len = float(np.hypot(seg_dx, seg_dy))
        if seg_len <= 1e-9:
            continue

        # if seg_len > side_len * max_length_ratio:
        #     continue

        seg_theta = np.mod(np.arctan2(seg_dy, seg_dx) + np.pi * 0.5, np.pi)
        dtheta = abs(float(seg_theta) - theta_gt)
        if dtheta > np.pi * 0.5:
            dtheta = np.pi - dtheta
        if dtheta > delta_theta:
            continue

        d1 = (sx1 - x1) * normal_x + (sy1 - y1) * normal_y
        d2 = (sx2 - x1) * normal_x + (sy2 - y1) * normal_y
        rho_diff = max(abs(d1), abs(d2))
        rho_tolerance = max(
            rho_epsilon, seg_len * np.tan(np.deg2rad(_MATCH_RHO_ANGLE_SLACK_DEG)))
        if rho_diff > rho_tolerance:
            continue

        s0 = (sx1 - x1) * ux + (sy1 - y1) * uy
        s1 = (sx2 - x1) * ux + (sy2 - y1) * uy
        seg_lo = min(s0, s1)
        seg_hi = max(s0, s1)
        if seg_hi < 0.0 or seg_lo > side_len:
            continue

        overlap_len = min(seg_hi, side_len) - max(seg_lo, 0.0)
        if overlap_len < min_overlap_ratio * side_len:
            continue

        quality = float(segment[4]) if segment.shape[0] > 4 else 1.0
        if quality > best_quality:
            angle_score = 1.0 - dtheta / delta_theta
            rho_score = 1.0 - rho_diff / rho_tolerance
            overlap_score = overlap_len / side_len
            length_score = min(side_len, seg_len) / max(side_len, seg_len)
            best_quality = quality
            best_confidence = angle_score * rho_score * overlap_score * length_score
    return best_quality, best_confidence


def _mean_mag_along_side(magnitude: np.ndarray, x1: float, y1: float, x2: float, y2: float) -> float:
    n = max(2, int(np.hypot(x2 - x1, y2 - y1)) * 2)
    ts = np.linspace(0.0, 1.0, n)
    h, w = magnitude.shape[:2]
    xs = np.clip(np.round(x1 + ts * (x2 - x1)).astype(int), 0, w - 1)
    ys = np.clip(np.round(y1 + ts * (y2 - y1)).astype(int), 0, h - 1)
    return float(np.mean(magnitude[ys, xs]))


def _classify_segments(ds: DebugStages, side_debug: list[_SideDebugInfo]) -> tuple[int, int]:

    segments = ds.segments
    if segments.ndim != 2 or segments.shape[0] == 0:
        return 0, 0
    if not side_debug:
        return 0, int(segments.shape[0])

    finite = np.all(np.isfinite(segments[:, :4]), axis=1)
    segs = segments[finite]
    if segs.shape[0] == 0:
        return 0, 0

    scale = ds.proc_scale if ds.proc_scale > 1e-9 else 1.0
    sx1, sy1, sx2, sy2 = segs[:, 0], segs[:, 1], segs[:, 2], segs[:, 3]
    seg_dx, seg_dy = sx2 - sx1, sy2 - sy1
    seg_len = np.hypot(seg_dx, seg_dy)
    seg_theta = np.mod(np.arctan2(seg_dy, seg_dx) + np.pi * 0.5, np.pi)

    gx1 = np.array([info.x1 * scale for info in side_debug])
    gy1 = np.array([info.y1 * scale for info in side_debug])
    gx2 = np.array([info.x2 * scale for info in side_debug])
    gy2 = np.array([info.y2 * scale for info in side_debug])
    side_dx, side_dy = gx2 - gx1, gy2 - gy1
    side_len = np.hypot(side_dx, side_dy)
    safe_side_len = np.where(side_len > 1e-9, side_len, 1.0)
    ux, uy = side_dx / safe_side_len, side_dy / safe_side_len
    normal_x, normal_y = -uy, ux
    theta_gt = np.mod(np.arctan2(side_dy, side_dx) + np.pi * 0.5, np.pi)

    # Broadcast to (segments, sides).
    dtheta = np.abs(seg_theta[:, None] - theta_gt[None, :])
    dtheta = np.where(dtheta > np.pi * 0.5, np.pi - dtheta, dtheta)
    angle_ok = dtheta <= ds.delta_theta

    rel_x1 = sx1[:, None] - gx1[None, :]
    rel_y1 = sy1[:, None] - gy1[None, :]
    rel_x2 = sx2[:, None] - gx1[None, :]
    rel_y2 = sy2[:, None] - gy1[None, :]

    d1 = rel_x1 * normal_x[None, :] + rel_y1 * normal_y[None, :]
    d2 = rel_x2 * normal_x[None, :] + rel_y2 * normal_y[None, :]
    rho_ok = np.maximum(np.abs(d1), np.abs(d2)) <= ds.rho_epsilon

    s0 = rel_x1 * ux[None, :] + rel_y1 * uy[None, :]
    s1 = rel_x2 * ux[None, :] + rel_y2 * uy[None, :]
    seg_lo, seg_hi = np.minimum(s0, s1), np.maximum(s0, s1)
    overlap_ok = (seg_hi >= 0.0) & (seg_lo <= side_len[None, :])

    valid = (seg_len[:, None] > 1e-9) & (side_len[None, :] > 1e-9)
    match_matrix = angle_ok & rho_ok & overlap_ok & valid

    matched = int(np.count_nonzero(np.any(match_matrix, axis=1)))
    garbage = int(segs.shape[0] - matched)
    return matched, garbage


def _aggregate_detection_stats(
    results: dict[int, _ViewerResult],
    sample_indices: list[int],
) -> dict:
    total_sides = 0
    undetected_sides = 0
    total_pixels = 0.0
    undetected_pixels = 0.0
    total_segments = 0
    matched_segments = 0
    garbage_segments = 0

    per_frame_numbers: list[int] = []
    per_frame_undetected_sides: list[int] = []
    per_frame_undetected_pixels: list[float] = []
    per_frame_mean_side_fill: list[float] = []

    side_fill_values: list[float] = []
    side_fill_detected: list[bool] = []

    for position, sample_index in enumerate(sample_indices, start=1):
        result = results.get(sample_index)
        if result is None or result.status != "done" or not result.side_debug:
            continue

        frame_undetected_sides = 0
        frame_undetected_pixels = 0.0
        frame_side_fills: list[float] = []
        for info in result.side_debug:
            total_sides += 1
            total_pixels += info.side_length
            if info.best_S == 0.0:
                undetected_sides += 1
                undetected_pixels += info.side_length
                frame_undetected_sides += 1
                frame_undetected_pixels += info.side_length
            side_fill_values.append(info.side_fill)
            side_fill_detected.append(info.best_S > 0.0)
            frame_side_fills.append(info.side_fill)
        if result.debug_stages is not None:
            matched, garbage = _classify_segments(
                result.debug_stages, result.side_debug)
            matched_segments += matched
            garbage_segments += garbage
            total_segments += matched + garbage

        per_frame_numbers.append(position)
        per_frame_undetected_sides.append(frame_undetected_sides)
        per_frame_undetected_pixels.append(frame_undetected_pixels)
        per_frame_mean_side_fill.append(
            float(np.mean(frame_side_fills)) if frame_side_fills else 0.0)

    return {
        "total_sides": total_sides,
        "undetected_sides": undetected_sides,
        "detected_sides": total_sides - undetected_sides,
        "total_pixels": total_pixels,
        "undetected_pixels": undetected_pixels,
        "detected_pixels": total_pixels - undetected_pixels,
        "total_segments": total_segments,
        "matched_segments": matched_segments,
        "garbage_segments": garbage_segments,
        "side_fill_values": side_fill_values,
        "side_fill_detected": side_fill_detected,
        "per_frame": {
            "frame_numbers": per_frame_numbers,
            "undetected_sides": per_frame_undetected_sides,
            "undetected_pixels": per_frame_undetected_pixels,
            "mean_side_fill": per_frame_mean_side_fill,
        },
    }
