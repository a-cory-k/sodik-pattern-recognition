from __future__ import annotations

import cv2
import numpy as np

from annotation_classes import InstanceAnnotation
from processing import DebugStages
from visualize import draw_polygon

from ._common import _category_color, _scale_for_width
from ._metrics import (
    _ViewerResult,
    _best_polygon_per_annotation,
    _best_polygon_indices_per_annotation,
)
from ._sidebar import _render_side_debug_sidebar, _build_recognition_sidebar

_STAGE_NAMES = ["original", "magnitude", "edges", "segments",
                "polygons", "raw", "recognition", "preprocessed"]


def _render_viewer_frame(
    result: _ViewerResult,
    position: int,
    total: int,
    stage: int,
    overlay: bool,
    hsv_view: bool = False,
    sidebar_scroll: int = 0,
    min_segment_ratio: float = 0.2,
    score_mode: str = "density",
    norm_mode: str = "local",
    gradient_mode: str = "gaussian_derivative",
    use_nms: bool = False,
    use_clahe: bool = False,
    top_match_only: bool = False,
) -> np.ndarray:
    image = result.sample.image

    if image is None:
        canvas = np.zeros((240, 640, 3), dtype=np.uint8)
        canvas = _draw_status_bar(canvas, _status_text(
            result, position, total, stage, overlay, score_mode, norm_mode, gradient_mode, use_nms, use_clahe))
        return canvas

    orig_h, orig_w = image.shape[:2]
    ds = result.debug_stages

    if stage == 0 or ds is None:
        canvas = image.copy()
        _draw_ground_truth_annotations(canvas, result.sample.annotations)
        if result.status == "done" and result.detections:
            occupied: list[tuple[int, int, int, int]] = []
            for det in result.detections:
                poly = det.polygon
                if poly is not None:
                    p = np.asarray(poly, dtype=np.float32)
                    if p.ndim == 2 and p.shape[1] == 2 and p.shape[0] >= 3:
                        draw_polygon(p, canvas, color=(
                            255, 0, 255), thickness=1)
                        _draw_annotation_label(
                            canvas, p, _annotation_label_lines(det), occupied)

    elif stage == 1:
        if hsv_view:
            # [0,2π) → [0,180) OpenCV hue
            hue = (ds.angles * (90.0 / np.pi)).astype(np.uint8)
            val = np.clip(ds.magnitude * 255.0, 0, 255).astype(np.uint8)
            sat = np.full_like(val, 230)
            hsv = np.stack([hue, sat, val], axis=2)
            canvas = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
        else:
            mag_u8 = np.clip(ds.magnitude * 255.0, 0, 255).astype(np.uint8)
            canvas = cv2.applyColorMap(mag_u8, cv2.COLORMAP_MAGMA)
        canvas = cv2.resize(canvas, (orig_w, orig_h),
                            interpolation=cv2.INTER_LINEAR)

    elif stage == 2:
        canvas = cv2.cvtColor(ds.edge_mask, cv2.COLOR_GRAY2BGR)
        canvas = cv2.resize(canvas, (orig_w, orig_h),
                            interpolation=cv2.INTER_NEAREST)

    elif stage == 3:
        canvas = image.copy()
        if ds.segments.shape[0] > 0:
            inv_scale = 1.0 / ds.proc_scale if ds.proc_scale > 1e-9 else 1.0
            seg = ds.segments.copy()
            seg[:, :4] *= inv_scale
            canvas = _draw_segments_on(
                canvas, seg, min_ratio=min_segment_ratio)

    elif stage == 4:
        canvas = image.copy()
        if ds.polygons.shape[0] > 0:
            inv_scale = 1.0 / ds.proc_scale if ds.proc_scale > 1e-9 else 1.0
            polys_to_draw = ds.polygons * inv_scale
            if top_match_only:
                polys_to_draw = _best_polygon_per_annotation(
                    result.sample, polys_to_draw)
            # Green signals "deduplicated to the best match per annotation";
            # pink/magenta is the default "raw, all candidates" color.
            poly_color = (60, 220, 60) if top_match_only else (255, 0, 255)
            for poly in polys_to_draw:
                draw_polygon(poly.astype(np.float32), canvas,
                             color=poly_color, thickness=2)
        else:
            cv2.putText(canvas, "no polygons detected on this frame",
                        (16, canvas.shape[0] // 2), cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, (80, 80, 255), 2, cv2.LINE_AA)
    elif stage == 5:
        canvas = image.copy()
        if ds is not None and result.elapsed_ms is not None:
            _draw_timing_overlay(canvas, result.elapsed_ms, ds)
    elif stage == 6:
        canvas = image.copy()
        if ds is not None and ds.polygons.shape[0] > 0:
            inv_scale = 1.0 / ds.proc_scale if ds.proc_scale > 1e-9 else 1.0
            polys_orig = ds.polygons * inv_scale
            recog_by_idx = {r.polygon_index: r for r in ds.recognition_results}
            indices = (
                _best_polygon_indices_per_annotation(result.sample, polys_orig)
                if top_match_only else range(polys_orig.shape[0])
            )
            for i in indices:
                pts = polys_orig[i].astype(np.float32)
                rec = recog_by_idx.get(i)
                color = _category_color(rec.category_name if rec else None)
                draw_polygon(pts, canvas, color=color, thickness=2)
                label = rec.category_name if rec else f"poly {i}"
                cx = int(np.mean(pts[:, 0]))
                cy = int(np.mean(pts[:, 1]))
                cv2.putText(canvas, label, (cx - 40, cy), cv2.FONT_HERSHEY_SIMPLEX,
                            0.5, (0, 0, 0), 3, cv2.LINE_AA)
                cv2.putText(canvas, label, (cx - 40, cy), cv2.FONT_HERSHEY_SIMPLEX,
                            0.5, color, 1, cv2.LINE_AA)
        else:
            cv2.putText(canvas, "no polygons detected on this frame",
                        (16, canvas.shape[0] // 2), cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, (80, 80, 255), 2, cv2.LINE_AA)
    elif stage == 7:
        canvas = cv2.cvtColor(ds.preprocessed, cv2.COLOR_GRAY2BGR)
        canvas = cv2.resize(canvas, (orig_w, orig_h),
                            interpolation=cv2.INTER_LINEAR)
    else:
        canvas = image.copy()

    if overlay and stage == 6 and ds is not None:
        recog_results = ds.recognition_results or []
        sidebar = _build_recognition_sidebar(
            canvas.shape[0], recog_results, sidebar_scroll)
        sep = np.full((canvas.shape[0], 1, 3), 50, dtype=np.uint8)
        canvas = np.concatenate([canvas, sep, sidebar], axis=1)
    elif overlay and result.side_debug and stage not in (5, 6, 7):
        iou_by_ann_id = result.iou_by_ann_id if stage == 4 else None
        canvas = _render_side_debug_sidebar(
            canvas, result.side_debug, sidebar_scroll, stage,
            iou_by_ann_id=iou_by_ann_id,
            det_precision=result.det_precision if stage == 4 else None,
            det_recall=result.det_recall if stage == 4 else None,
            det_f1=result.det_f1 if stage == 4 else None,
        )

    canvas = _draw_status_bar(canvas, _status_text(
        result, position, total, stage, overlay, score_mode, norm_mode, gradient_mode, use_nms, use_clahe))
    return canvas


# Segments in roughly the bottom percentiles by score render red/orange-red
# (hue near 0) in _draw_segments_on's colormap; hiding those below min_ratio
# keeps the segments stage from being dominated by low-quality clutter. Only
# affects what's drawn on stage 3 — never touches detection/evaluation.
_MIN_SEGMENT_DISPLAY_RATIO = 0.2
_QUALITY_SLIDER_NAME = "Min segment quality %"


def _draw_segments_on(
    canvas: np.ndarray,
    segments: np.ndarray,
    min_ratio: float = _MIN_SEGMENT_DISPLAY_RATIO,
) -> np.ndarray:
    out = canvas.copy()
    lengths = np.sqrt(
        (segments[:, 2] - segments[:, 0]) ** 2 +
        (segments[:, 3] - segments[:, 1]) ** 2
    )
    lengths = np.where(lengths < 1e-9, 1.0, lengths)
    scores = segments[:, 4] if segments.shape[1] > 4 else np.ones(
        len(segments))
    finite = scores[np.isfinite(scores)]
    q_lo = float(np.percentile(finite, 2.0)) if finite.size else 0.0
    q_hi = float(np.percentile(finite, 98.0)) if finite.size else 1.0
    if q_hi <= q_lo:
        q_hi = q_lo + 1.0

    shown = 0
    for i, seg in enumerate(segments):
        if not np.all(np.isfinite(seg[:4])):
            continue
        ratio = np.clip((scores[i] - q_lo) / (q_hi - q_lo), 0.0, 1.0)
        if ratio < min_ratio:
            continue
        shown += 1
        hue = int(ratio * 120)
        bgr = cv2.cvtColor(
            np.array([[[hue, 230, 200]]], dtype=np.uint8), cv2.COLOR_HSV2BGR)[0, 0]
        cv2.line(
            out,
            (int(round(float(seg[0]))), int(round(float(seg[1])))),
            (int(round(float(seg[2]))), int(round(float(seg[3])))),
            (int(bgr[0]), int(bgr[1]), int(bgr[2])), 3, cv2.LINE_AA,
        )
    cv2.putText(out, f"segments: {shown}/{len(segments)} shown", (16, out.shape[0] - 16),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 160, 40), 2, cv2.LINE_AA)
    return out


def _draw_timing_overlay(canvas: np.ndarray, total_ms: float, ds: DebugStages) -> None:
    items = [
        ("gradient", ds.gradient_ms),
        ("NMS/edges", ds.nms_ms),
        ("Hough", ds.hough_ms),
        (f"polygon ({ds.polygons.shape[0]})", ds.polygon_ms),
        (f"recog ({len(ds.recognition_results)})", ds.recognition_ms),
    ]
    panel_w, row_h = 270, 22
    panel_h = len(items) * row_h + 48
    x0, y0 = 16, 40
    img_h, img_w = canvas.shape[:2]
    x1 = min(x0 + panel_w, img_w)
    y1 = min(y0 + panel_h, img_h)
    sub = canvas[y0:y1, x0:x1]
    cv2.addWeighted(np.full_like(sub, 15), 0.78, sub, 0.22, 0, sub)
    canvas[y0:y1, x0:x1] = sub

    bar_area_w = panel_w - 130
    y = y0 + row_h
    for label, ms in items:
        bar_len = max(1, int(ms / max(total_ms, 1.0) * bar_area_w))
        bx = x0 + 122
        by0 = y - 12
        by1 = y - 3
        cv2.rectangle(canvas, (bx, by0), (min(
            bx + bar_len, img_w - 1), by1), (55, 105, 185), -1)
        cv2.putText(canvas, f"{label}:", (x0 + 10, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, (130, 130, 130), 1, cv2.LINE_AA)
        cv2.putText(canvas, f"{ms:.1f}ms", (bx + bar_len + 4, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, (185, 185, 185), 1, cv2.LINE_AA)
        y += row_h

    cv2.line(canvas, (x0 + 10, y - 4),
             (x0 + panel_w - 10, y - 4), (55, 55, 55), 1)
    fps = 1000.0 / total_ms if total_ms > 0 else 0.0
    cv2.putText(canvas, "total:", (x0 + 10, y + 16),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (170, 170, 170), 1, cv2.LINE_AA)
    cv2.putText(canvas, f"{total_ms:.1f}ms  ({fps:.1f} fps)", (x0 + 62, y + 16),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (230, 195, 70), 1, cv2.LINE_AA)


def _draw_ground_truth_annotations(
    image: np.ndarray,
    annotations: list[InstanceAnnotation],
) -> None:
    occupied: list[tuple[int, int, int, int]] = []
    for annotation in annotations:
        if annotation.polygon is None:
            continue
        polygon = np.asarray(annotation.polygon, dtype=np.float32)
        if polygon.ndim != 2 or polygon.shape[1] != 2 or polygon.shape[0] < 3:
            continue
        draw_polygon(polygon, image, color=(0, 255, 0), thickness=2)
        _draw_annotation_label(
            image, polygon, _annotation_label_lines(annotation), occupied)


def _annotation_label_lines(annotation: InstanceAnnotation) -> list[str]:
    if annotation.category_name:
        lines = [annotation.category_name]
    else:
        lines = [f"track {annotation.track_id}"]
    lines.extend(
        f"{key}={_format_attr_value(value)}"
        for key, value in sorted(annotation.export_attributes().items())
        if value not in (None, "", -1)
    )
    if annotation.is_occluded:
        lines.append("occluded")
    return lines


def _format_attr_value(value) -> str:
    if isinstance(value, float):
        if value.is_integer():
            return str(int(value))
        return f"{value:.2f}".rstrip("0").rstrip(".")
    return str(value)


def _draw_annotation_label(
    image: np.ndarray,
    polygon: np.ndarray,
    lines: list[str],
    occupied_label_rects: list[tuple[int, int, int, int]],
) -> None:
    if not lines:
        return

    image_h, image_w = image.shape[:2]
    scale = _scale_for_width(image_w)
    font_scale = 0.48 * scale
    thickness = 1
    padding = round(5 * scale)
    line_gap = round(4 * scale)
    gap = round(8 * scale)
    margin = round(2 * scale)

    line_sizes = [
        cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
        for line in lines
    ]
    text_w = max(size[0][0] for size in line_sizes)
    line_heights = [size[0][1] + size[1] for size in line_sizes]
    box_w = text_w + 2 * padding
    box_h = sum(line_heights) + line_gap * max(0, len(lines) - 1) + 2 * padding

    x, y, w, h = cv2.boundingRect(np.round(polygon).astype(np.int32))
    candidates = [
        (x + w + gap, y),
        (x, y + h + gap),
        (x, y - box_h - gap),
        (x - box_w - gap, y),
    ]

    best_rect = None
    for cand_x, cand_y in candidates:
        rect = _clamped_rect(cand_x, cand_y, box_w, box_h,
                             image_w, image_h, margin)
        if _rect_intersects(rect, (x, y, x + w, y + h)):
            continue
        if any(_rect_intersects(rect, other) for other in occupied_label_rects):
            continue
        best_rect = rect
        break

    if best_rect is None:
        for cand_x, cand_y in candidates:
            rect = _clamped_rect(cand_x, cand_y, box_w,
                                 box_h, image_w, image_h, margin)
            if not _rect_intersects(rect, (x, y, x + w, y + h)):
                best_rect = rect
                break

    if best_rect is None:
        best_rect = _clamped_rect(
            x + w + gap, y, box_w, box_h, image_w, image_h, margin)

    occupied_label_rects.append(best_rect)
    x0, y0, x1, y1 = best_rect
    cv2.rectangle(image, (x0, y0), (x1, y1), (0, 0, 0), -1)
    cv2.rectangle(image, (x0, y0), (x1, y1), (0, 255, 0), 1)
    text_y = y0 + padding
    for line, ((_, text_h), baseline) in zip(lines, line_sizes):
        text_y += text_h
        cv2.putText(image, line, (x0 + padding, text_y),
                    cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255),
                    thickness, cv2.LINE_AA)
        text_y += baseline + line_gap


def _clamped_rect(
    x: int, y: int, w: int, h: int,
    image_w: int, image_h: int, margin: int,
) -> tuple[int, int, int, int]:
    x0 = int(max(margin, min(x, image_w - w - margin)))
    y0 = int(max(margin, min(y, image_h - h - margin)))
    return x0, y0, x0 + w, y0 + h


def _rect_intersects(
    a: tuple[int, int, int, int],
    b: tuple[int, int, int, int],
) -> bool:
    return not (a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1])


def _status_text(
    result: _ViewerResult,
    position: int,
    total: int,
    stage: int,
    overlay: bool,
    score_mode: str = "density",
    norm_mode: str = "local",
    gradient_mode: str = "gaussian_derivative",
    use_nms: bool = False,
    use_clahe: bool = False,
) -> str:
    stage_tag = f" [{_STAGE_NAMES[stage]}]" if stage > 0 else ""
    overlay_tag = " [overlay ON]" if overlay else ""
    mode_tag = f" [grad={gradient_mode} norm={norm_mode} score={score_mode} nms={use_nms} clahe={use_clahe}]"
    prefix = f"{position}/{total} | {result.sample.filename}{mode_tag}"

    if result.status == "done":
        n = len(result.detections) if result.detections else 0
        ms = result.elapsed_ms or 0.0
        fps = 1000.0 / ms if ms > 0.0 else 0.0
        return f"{prefix} | done | pred={n} | {ms:.1f}ms ({fps:.1f}fps){stage_tag}{overlay_tag}"
    if result.status == "error":
        err = (result.error or "unknown").strip().splitlines()[-1]
        return f"{prefix} | error | {err}"
    if result.status == "processing":
        return f"{prefix} | processing…{stage_tag}{overlay_tag}"
    return f"{prefix} | queued{stage_tag}{overlay_tag}"


def _draw_status_bar(image: np.ndarray, text: str) -> np.ndarray:
    scale = _scale_for_width(image.shape[1])
    font_scale = 0.5 * scale
    bar_height = round(28 * scale)
    bar = np.zeros((bar_height, image.shape[1], 3), dtype=image.dtype)
    cv2.putText(bar, text, (round(8 * scale), round(19 * scale)),
                cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), 1, cv2.LINE_AA)
    return np.concatenate([bar, image], axis=0)
