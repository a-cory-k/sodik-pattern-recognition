
from __future__ import annotations
import base64
import json
import numpy as np
import numpy.typing as npt
from dataclasses import dataclass
from html import escape
from pathlib import Path
from typing import Protocol
import time
from loguru import logger

from .sweeping import corner_response

from .corner_detection import *
from .corner_detection_inverted import *
from .butterfly_tables import *
from .direction_response import *
from .region_rasterization import *
from .region_generation import *
from .connecting_intervals import *
from .quads import *

__all__ = [
    "PolygonDetector",
    "createPolygonDetector",
    "save_corner_response_active_segments_html",
]


class PolygonDetector(Protocol):
    """
    Public interface (like cv::LineSegmentDetector). Keep it small and stable.
    """

    def detect(
        self,
        image: np.ndarray,
        lines: np.ndarray,
        segment_weights: np.ndarray | None = None,
    ) -> npt.NDArray[np.float64]:
        """Return array of quads (4x2 float64 each) in clockwise order."""
        ...


@dataclass(frozen=True)
class PolygonDetectorConfig:
    """Configuration for polygon detection.

    - max_side_length: Maximum allowed quad side length in pixels, (default: 450 px)
    - min_side_length: Minimum allowed quad side length in pixels, (default: 20 px)
    - max_angle_deg: Upper bound for interior angles between adjacent sides, (default: 110 deg)
    - min_angle_deg: Lower bound for interior angles between adjacent sides, (default: 70 deg)
    - parallel_tolerance_deg: Tolerance for opposite-side near-parallel check, (default: 15 deg)
    - min_side_fill: Required fraction of supporting evidence along a side (0–1), (default: 0.65)
    - min_perimeter_fill: Required fraction of supporting evidence along the perimeter (0–1), (default: 0.75)
    - support_angle_tol_deg: Tolerance when aggregating line support around a side, (default: 30 deg)
    - band_half_width_px: Half-width of sampling band (pixels) around a side, (default: 8 px)
    - direction_response_angle_bin_deg: Angular bin width for the binned direction response, (default: 2.5 deg)
    - direction_response_min_angular_dist_deg: Minimum angular distance between selected response peaks, (default: 5 deg)
    """
    max_side_length: float = 450.0
    min_side_length: float = 25.0
    max_angle_deg: float = 105.0
    min_angle_deg: float = 75.0
    parallel_tolerance_deg: float = 15.0
    min_side_fill: float = 0.5
    min_perimeter_fill: float = 0.7
    support_angle_tol_deg: float = 30.0
    # this basically is best chosen as 2*sigma where sigma is the expected stddev of gradient pixels from the original line.
    band_half_width_px: float = 5.0

    direction_response_angle_bin_deg: float = 2.0
    direction_response_min_angular_dist_deg: float = 5.0

    @property
    def max_angle(self) -> float:
        return np.deg2rad(self.max_angle_deg)

    @property
    def min_angle(self) -> float:
        return np.deg2rad(self.min_angle_deg)

    @property
    def parallel_tolerance(self) -> float:
        return np.deg2rad(self.parallel_tolerance_deg)

    @property
    def support_angle_tol(self) -> float:
        return np.deg2rad(self.support_angle_tol_deg)

    @property
    def quantization_step_px(self) -> float:
        # this will keep at least 80% of the original peak at worst case scenario where the peak is the middle of two quantization points
        return 1.1555 * self.band_half_width_px
        # return 0.555 * self.band_half_width_px

        # just testing
        # return 0.7 * self.band_half_width_px

        # better for visualization
        # return 1
        # return 0.5

    def __post_init__(self) -> None:
        """Validate configuration ranges and logical relations."""
        assert self.max_angle > self.min_angle, "max_angle must be greater than min_angle"

        assert self.max_angle >= 2 / 3 * np.pi - self.min_angle / 3, \
            f"max_angle ({self.max_angle_deg}°) is too small. If a quad has a corner of min_angle ({self.min_angle_deg}°), even three max_angles wouldn't be enough to reach 360deg."

        assert self.min_angle <= 2 / 3 * np.pi - self.max_angle / 3, \
            f"min_angle ({self.min_angle_deg}°) is too large. If a quad has a corner of max_angle ({self.max_angle_deg}°), even three min_angles would push the sum to 360deg."

        assert 0.0 < self.parallel_tolerance < (
            np.pi / 2), "parallel_tolerance should be in (0, 90deg)"
        assert 0.0 < self.min_side_fill < 1.0, "min_side_fill should be in (0,1)"
        assert 0.0 < self.min_perimeter_fill < 1.0, "min_perimeter_fill should be in (0,1)"
        assert 0.0 < self.support_angle_tol < (
            np.pi / 2), "support_angle_tol should be in (0, 90deg)"
        assert self.direction_response_angle_bin_deg > 0.0, \
            "direction_response_angle_bin_deg should be positive"
        assert self.direction_response_angle_bin_deg <= 45.0, \
            "direction_response_angle_bin_deg should be <= 45deg"
        assert self.direction_response_min_angular_dist_deg >= 0.0, \
            "direction_response_min_angular_dist_deg should be non-negative"
        assert self.band_half_width_px > 0.0


def createPolygonDetector(config: PolygonDetectorConfig | None = None) -> PolygonDetector:
    """Create a polygon detector after validating configuration.

    Args:
        config: Optional detector configuration. Defaults are used if None.

    Returns:
        PolygonDetector: Instance implementing the detection protocol.

    Raises:
        AssertionError: If configuration values are invalid.
    """

    cfg = config or PolygonDetectorConfig()
    return PolygonDetectorImpl(cfg)


def save_corner_response_active_segments_html(
    output_file: str | Path,
    image_width: int,
    image_height: int,
    quantization_step: float,
    offsets: np.ndarray,
    hit_segment_ids: np.ndarray,
    hit_region_ids: np.ndarray | None = None,
    counts: np.ndarray | None = None,
    *,
    image: np.ndarray | None = None,
    lines: np.ndarray | None = None,
    segment_weights: np.ndarray | None = None,
    event_counts: np.ndarray | None = None,
    event_angle: np.ndarray | None = None,
    event_type: np.ndarray | None = None,
    event_rank: np.ndarray | None = None,
    event_radial_start: np.ndarray | None = None,
    event_radial_end: np.ndarray | None = None,
    event_radial_segment_ids: np.ndarray | None = None,
    radial_counts: np.ndarray | None = None,
    max_events_per_cell: int | None = None,
    max_radials_per_cell: int | None = None,
    max_side_len: float | None = None,
    title: str = "Corner Response Active Segments",
    cell_px: int = 12,
    display_scale: float = 1.0,
) -> Path:
    """Save a self-contained hover HTML for corner-response active segments.

    The corner response stores cell memberships in CSR form. For cell ``i``,
    active hits live in ``hit_segment_ids[offsets[i]:offsets[i + 1]]``.
    When ``image`` and ``lines`` are provided, hovering over a cell highlights
    its active segments over the original image.
    """
    output_path = Path(output_file)
    offsets = np.asarray(offsets)
    hit_segment_ids = np.asarray(hit_segment_ids)
    hit_region_ids_arr = None if hit_region_ids is None else np.asarray(
        hit_region_ids)
    counts_arr = None if counts is None else np.asarray(counts)
    lines_arr = None if lines is None else np.asarray(lines, dtype=np.float64)
    segment_weights_arr = None if segment_weights is None else np.asarray(
        segment_weights, dtype=np.float64)
    event_counts_arr = None if event_counts is None else np.asarray(
        event_counts)
    event_angle_arr = None if event_angle is None else np.asarray(event_angle)
    event_type_arr = None if event_type is None else np.asarray(event_type)
    event_rank_arr = None if event_rank is None else np.asarray(event_rank)
    event_radial_start_arr = None if event_radial_start is None else np.asarray(
        event_radial_start)
    event_radial_end_arr = None if event_radial_end is None else np.asarray(
        event_radial_end)
    event_radial_segment_ids_arr = None if event_radial_segment_ids is None else np.asarray(
        event_radial_segment_ids)
    radial_counts_arr = None if radial_counts is None else np.asarray(
        radial_counts)

    if quantization_step <= 0:
        raise ValueError("quantization_step must be positive")
    if cell_px <= 0:
        raise ValueError("cell_px must be positive")
    if display_scale <= 0:
        raise ValueError("display_scale must be positive")
    if lines_arr is not None and (lines_arr.ndim != 2 or lines_arr.shape[1] != 4):
        raise ValueError(f"lines must be (N,4), got shape {lines_arr.shape}")
    if segment_weights_arr is not None:
        if lines_arr is None:
            raise ValueError("segment_weights requires lines")
        if segment_weights_arr.ndim != 1 or segment_weights_arr.shape[0] != lines_arr.shape[0]:
            raise ValueError(
                "segment_weights must be a 1-D array with one value per line; "
                f"got {segment_weights_arr.shape} for {lines_arr.shape[0]} lines"
            )
        segment_weights_arr = np.clip(segment_weights_arr, 0.0, 1.0)

    n_x = int(round(float(image_width) / float(quantization_step)))
    n_y = int(round(float(image_height) / float(quantization_step)))
    n_cells = n_x * n_y

    if offsets.ndim != 1 or offsets.shape[0] != n_cells + 1:
        raise ValueError(
            f"offsets must have shape ({n_cells + 1},) for a {n_x}x{n_y} grid; "
            f"got {offsets.shape}"
        )
    if hit_segment_ids.ndim != 1:
        raise ValueError("hit_segment_ids must be a 1-D array")
    if int(offsets[-1]) != hit_segment_ids.shape[0]:
        raise ValueError(
            "offsets[-1] must equal len(hit_segment_ids); "
            f"got {int(offsets[-1])} and {hit_segment_ids.shape[0]}"
        )
    if hit_region_ids_arr is not None and hit_region_ids_arr.shape != hit_segment_ids.shape:
        raise ValueError(
            "hit_region_ids must have the same shape as hit_segment_ids"
        )
    if counts_arr is not None and counts_arr.shape != (n_cells,):
        raise ValueError(
            f"counts must have shape ({n_cells},), got {counts_arr.shape}")

    has_events = event_counts_arr is not None
    if has_events:
        if (
            event_angle_arr is None
            or event_type_arr is None
            or event_rank_arr is None
            or event_radial_start_arr is None
            or event_radial_end_arr is None
            or event_radial_segment_ids_arr is None
            or radial_counts_arr is None
            or max_events_per_cell is None
            or max_radials_per_cell is None
        ):
            raise ValueError(
                "event_angle, event_type, event_rank, event_radial_start, "
                "event_radial_end, event_radial_segment_ids, radial_counts, "
                "max_events_per_cell, and max_radials_per_cell must be provided with event_counts"
            )
        if event_counts_arr.ndim != 1 or event_counts_arr.shape[0] != n_cells:
            raise ValueError(
                f"event_counts must have shape ({n_cells},), got {event_counts_arr.shape}"
            )
        if int(max_events_per_cell) <= 0:
            raise ValueError("max_events_per_cell must be positive")
        if int(max_radials_per_cell) <= 0:
            raise ValueError("max_radials_per_cell must be positive")
        if radial_counts_arr.ndim != 1 or radial_counts_arr.shape[0] != n_cells:
            raise ValueError(
                f"radial_counts must have shape ({n_cells},), got {radial_counts_arr.shape}"
            )
        if (
            event_angle_arr.ndim != 1
            or event_type_arr.ndim != 1
            or event_rank_arr.ndim != 1
            or event_radial_start_arr.ndim != 1
            or event_radial_end_arr.ndim != 1
            or event_radial_segment_ids_arr.ndim != 1
        ):
            raise ValueError("event arrays must be 1-D")
        if not (event_angle_arr.shape == event_type_arr.shape == event_rank_arr.shape):
            raise ValueError("angle event arrays must have matching shapes")
        expected_event_array_len = n_cells * int(max_events_per_cell)
        if event_angle_arr.shape[0] != expected_event_array_len:
            raise ValueError(
                "event arrays must have length n_cells * max_events_per_cell; "
                f"got {event_angle_arr.shape[0]} and expected {expected_event_array_len}"
            )
        expected_radial_array_len = n_cells * int(max_radials_per_cell)
        if (
            event_radial_start_arr.shape[0] != expected_radial_array_len
            or event_radial_end_arr.shape[0] != expected_radial_array_len
            or event_radial_segment_ids_arr.shape[0] != expected_radial_array_len
        ):
            raise ValueError(
                "radial arrays must have length n_cells * max_radials_per_cell"
            )

    cells: dict[str, dict[str, object]] = {}
    count_values = []

    for cell_id in range(n_cells):
        start = int(offsets[cell_id])
        end = int(offsets[cell_id + 1])
        count = int(counts_arr[cell_id]
                    ) if counts_arr is not None else end - start
        count_values.append(count)

        if start == end:
            continue

        segment_ids = hit_segment_ids[start:end].astype(np.int64, copy=False)
        unique_segments = np.unique(segment_ids).astype(int).tolist()
        cell_payload: dict[str, object] = {
            "segments": unique_segments,
        }

        if hit_region_ids_arr is not None:
            region_ids = hit_region_ids_arr[start:end].astype(
                np.int64, copy=False)
            cell_payload["hits"] = [
                [int(segment_id), int(region_id)]
                for segment_id, region_id in zip(segment_ids, region_ids)
            ]

        cells[str(cell_id)] = cell_payload

    graph_max_side_len = float(
        max_side_len) if max_side_len is not None else 0.0
    if graph_max_side_len <= 0.0 and event_radial_end_arr is not None and event_radial_end_arr.size > 0:
        graph_max_side_len = float(np.max(event_radial_end_arr))
    if graph_max_side_len <= 0.0:
        graph_max_side_len = 1.0

    if has_events:
        for cell_id in range(n_cells):
            count = int(event_counts_arr[cell_id])
            radial_count = int(radial_counts_arr[cell_id])
            if count == 0:
                continue
            if count < 0 or count > int(max_events_per_cell):
                raise ValueError(
                    f"event_counts[{cell_id}]={count} exceeds max_events_per_cell={max_events_per_cell}"
                )
            if radial_count < 0 or radial_count > int(max_radials_per_cell):
                raise ValueError(
                    f"radial_counts[{cell_id}]={radial_count} exceeds max_radials_per_cell={max_radials_per_cell}"
                )

            intervals = []
            start = cell_id * int(max_events_per_cell)
            end = start + count
            radial_base = cell_id * int(max_radials_per_cell)
            open_angle_by_rank = [None] * radial_count
            idx = start
            while idx < end:
                rank = int(event_rank_arr[idx])
                event_type_value = int(event_type_arr[idx])
                if 0 <= rank < radial_count:
                    if event_type_value == 1:
                        open_angle_by_rank[rank] = float(event_angle_arr[idx])
                    elif event_type_value == -1 and open_angle_by_rank[rank] is not None:
                        radial_idx = radial_base + rank
                        radial_start = float(event_radial_start_arr[radial_idx])
                        radial_end = float(event_radial_end_arr[radial_idx])
                        segment_id = int(event_radial_segment_ids_arr[radial_idx])
                        intervals.append([
                            float(open_angle_by_rank[rank]),
                            float(event_angle_arr[idx]),
                            radial_start,
                            radial_end,
                            segment_id,
                        ])
                        open_angle_by_rank[rank] = None
                idx += 1

            if intervals:
                cell_payload = cells.get(str(cell_id))
                if cell_payload is None:
                    cell_payload = {"segments": []}
                    cells[str(cell_id)] = cell_payload
                cell_payload["intervals"] = intervals

    image_png_base64 = None
    if image is not None:
        import cv2

        image_arr = np.asarray(image)
        if image_arr.ndim not in (2, 3):
            raise ValueError(
                "image must be a 2-D grayscale or 3-D color array")
        if image_arr.dtype != np.uint8:
            image_arr = np.clip(image_arr, 0, 255).astype(np.uint8)
        ok, png_buf = cv2.imencode(".png", image_arr)
        if not ok:
            raise RuntimeError("Failed to encode image for HTML export")
        image_png_base64 = base64.b64encode(png_buf.tobytes()).decode("ascii")

    max_count = max(count_values, default=0)
    payload = {
        "imageWidth": int(image_width),
        "imageHeight": int(image_height),
        "quantizationStep": float(quantization_step),
        "nX": n_x,
        "nY": n_y,
        "cellPx": int(cell_px),
        "displayScale": float(display_scale),
        "counts": count_values,
        "maxCount": int(max_count),
        "maxSideLen": graph_max_side_len,
        "cells": cells,
        "imagePngBase64": image_png_base64,
        "lines": [] if lines_arr is None else lines_arr.astype(float).tolist(),
        "segmentWeights": [] if segment_weights_arr is None else segment_weights_arr.astype(float).tolist(),
    }

    safe_title = escape(title)
    html_doc = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>{safe_title}</title>
  <style>
    body {{
      margin: 0;
      background: #111418;
      color: #e7eaf0;
      font-family: ui-sans-serif, system-ui, -apple-system, Segoe UI, sans-serif;
    }}
    .wrap {{
      display: grid;
      grid-template-rows: auto 1fr;
      height: 100vh;
    }}
    .top {{
      padding: 10px 14px;
      border-bottom: 1px solid #2c3138;
      font-size: 13px;
    }}
    .view {{
      overflow: auto;
      padding: 12px;
      display: flex;
      align-items: flex-start;
      gap: 12px;
    }}
    canvas {{
      display: block;
      background: #050607;
      border: 1px solid #2c3138;
      image-rendering: pixelated;
    }}
    #coverage {{
      image-rendering: auto;
    }}
  </style>
</head>
<body>
  <div class="wrap">
    <div id="info" class="top">Hover over a quantized cell to highlight its active segments.</div>
    <div class="view">
      <canvas id="grid"></canvas>
      <canvas id="coverage"></canvas>
    </div>
  </div>
  <script>
    const data = {json.dumps(payload)};
    const canvas = document.getElementById("grid");
    const ctx = canvas.getContext("2d");
    const graph = document.getElementById("coverage");
    const gctx = graph.getContext("2d");
    const info = document.getElementById("info");
    const hasImage = Boolean(data.imagePngBase64);
    const displayScale = hasImage ? data.displayScale : 1;
    const activeImage = new Image();
    const graphWidth = 560;
    const graphHeight = 360;
    const graphPadLeft = 52;
    const graphPadRight = 16;
    const graphPadTop = 18;
    const graphPadBottom = 36;
    const thetaMin = -Math.PI;
    const thetaMax = Math.PI;

    canvas.width = hasImage ? data.imageWidth : data.nX * data.cellPx;
    canvas.height = hasImage ? data.imageHeight : data.nY * data.cellPx;
    canvas.style.width = `${{Math.round(canvas.width * displayScale)}}px`;
    canvas.style.height = `${{Math.round(canvas.height * displayScale)}}px`;
    graph.width = graphWidth;
    graph.height = graphHeight;

    function colorFor(count) {{
      if (count <= 0 || data.maxCount <= 0) return "#080a0d";
      const t = Math.min(1, count / data.maxCount);
      const r = Math.round(28 + 214 * t);
      const g = Math.round(56 + 134 * Math.sqrt(t));
      const b = Math.round(82 + 40 * (1 - t));
      return `rgb(${{r}}, ${{g}}, ${{b}})`;
    }}

    function segmentWeight(segmentId) {{
      if (!data.segmentWeights || segmentId < 0 || segmentId >= data.segmentWeights.length) return 1;
      const w = Number(data.segmentWeights[segmentId]);
      if (!Number.isFinite(w)) return 1;
      return Math.max(0, Math.min(1, w));
    }}

    function displaySegmentWeight(segmentId) {{
      if (!data.segmentWeights || data.segmentWeights.length === 0) return segmentWeight(segmentId);
      let lo = Infinity;
      let hi = -Infinity;
      for (const raw of data.segmentWeights) {{
        const w = Number(raw);
        if (!Number.isFinite(w)) continue;
        lo = Math.min(lo, Math.max(0, Math.min(1, w)));
        hi = Math.max(hi, Math.max(0, Math.min(1, w)));
      }}
      const w = segmentWeight(segmentId);
      if (!Number.isFinite(lo) || hi - lo < 1e-6) return w;
      return Math.max(0, Math.min(1, (w - lo) / (hi - lo)));
    }}

    function weightColor(segmentId, alpha = 1) {{
      const w = displaySegmentWeight(segmentId);
      const viridis = [
        [68, 1, 84],
        [72, 35, 116],
        [64, 67, 135],
        [52, 94, 141],
        [41, 120, 142],
        [32, 144, 140],
        [34, 167, 132],
        [68, 190, 112],
        [121, 209, 81],
        [189, 223, 38],
        [253, 231, 37],
      ];
      const scaled = Math.max(0, Math.min(1, w)) * (viridis.length - 1);
      const i = Math.min(viridis.length - 2, Math.floor(scaled));
      const f = scaled - i;
      const c0 = viridis[i];
      const c1 = viridis[i + 1];
      const r = Math.round(c0[0] + (c1[0] - c0[0]) * f);
      const g = Math.round(c0[1] + (c1[1] - c0[1]) * f);
      const b = Math.round(c0[2] + (c1[2] - c0[2]) * f);
      return `rgba(${{r}}, ${{g}}, ${{b}}, ${{alpha}})`;
    }}

    function drawSegment(line, color, width) {{
      const lineScale = hasImage ? 1 : data.cellPx / data.quantizationStep;
      ctx.strokeStyle = color;
      ctx.lineWidth = width;
      ctx.lineCap = "round";
      ctx.beginPath();
      ctx.moveTo(line[0] * lineScale, line[1] * lineScale);
      ctx.lineTo(line[2] * lineScale, line[3] * lineScale);
      ctx.stroke();
    }}

    function drawSegments(activeSegments) {{
      if (!data.lines.length) return;

      const active = new Set(activeSegments || []);
      for (let i = 0; i < data.lines.length; i++) {{
        if (!active.has(i)) {{
          drawSegment(data.lines[i], weightColor(i, 0.72), 2);
        }}
      }}
      for (const segmentId of active) {{
        if (segmentId >= 0 && segmentId < data.lines.length) {{
          drawSegment(data.lines[segmentId], "rgba(255, 255, 255, 0.92)", 7);
          drawSegment(data.lines[segmentId], weightColor(segmentId, 1), 4);
        }}
      }}
    }}

    function drawCells(activeCellId) {{
      const cellW = hasImage ? data.quantizationStep : data.cellPx;
      const cellH = hasImage ? data.quantizationStep : data.cellPx;
      ctx.clearRect(0, 0, canvas.width, canvas.height);

      if (hasImage && activeImage.complete) {{
        ctx.drawImage(activeImage, 0, 0, data.imageWidth, data.imageHeight);
        ctx.fillStyle = "rgba(0, 0, 0, 0.22)";
        ctx.fillRect(0, 0, canvas.width, canvas.height);
      }}

      for (let y = 0; y < data.nY; y++) {{
        for (let x = 0; x < data.nX; x++) {{
          const cellId = y * data.nX + x;
          const count = data.counts[cellId] || 0;
          const cell = data.cells[String(cellId)];
          const hasIntervals = Boolean(cell && cell.intervals && cell.intervals.length);
          if (hasImage) {{
            if (count > 0) {{
              const t = data.maxCount > 0 ? Math.min(1, count / data.maxCount) : 0;
              ctx.fillStyle = hasIntervals
                ? `rgba(58, 210, 128, ${{0.18 + 0.34 * t}})`
                : `rgba(242, 151, 48, ${{0.12 + 0.28 * t}})`;
              ctx.fillRect(x * cellW, y * cellH, cellW, cellH);
            }}
          }} else {{
            ctx.fillStyle = hasIntervals ? "#32b979" : colorFor(count);
            ctx.fillRect(x * cellW, y * cellH, cellW, cellH);
          }}
        }}
      }}

      if (activeCellId !== null && activeCellId !== undefined) {{
        const activeX = activeCellId % data.nX;
        const activeY = Math.floor(activeCellId / data.nX);
        ctx.fillStyle = "rgba(255, 255, 255, 0.18)";
        ctx.fillRect(activeX * cellW, activeY * cellH, cellW, cellH);
        ctx.strokeStyle = "rgba(255, 255, 255, 0.9)";
        ctx.lineWidth = hasImage ? 1.5 : 1;
        ctx.strokeRect(activeX * cellW + 0.5, activeY * cellH + 0.5, Math.max(0, cellW - 1), Math.max(0, cellH - 1));
      }}

      if (!hasImage && data.cellPx >= 8) {{
        ctx.strokeStyle = "rgba(255, 255, 255, 0.08)";
        ctx.lineWidth = 1;
        for (let x = 0; x <= data.nX; x++) {{
          ctx.beginPath();
          ctx.moveTo(x * data.cellPx + 0.5, 0);
          ctx.lineTo(x * data.cellPx + 0.5, canvas.height);
          ctx.stroke();
        }}
        for (let y = 0; y <= data.nY; y++) {{
          ctx.beginPath();
          ctx.moveTo(0, y * data.cellPx + 0.5);
          ctx.lineTo(canvas.width, y * data.cellPx + 0.5);
          ctx.stroke();
        }}
      }}
    }}

    function draw(activeCellId = null) {{
      const cell = activeCellId === null ? null : data.cells[String(activeCellId)];
      const activeSegments = cell ? cell.segments : [];
      drawCells(activeCellId);
      drawSegments(activeSegments);
      drawCoverageGraph(cell ? cell.intervals || [] : []);
    }}

    function thetaToX(theta) {{
      const t = (theta - thetaMin) / (thetaMax - thetaMin);
      return graphPadLeft + t * (graphWidth - graphPadLeft - graphPadRight);
    }}

    function radialToY(radial) {{
      const clamped = Math.max(0, Math.min(data.maxSideLen, radial));
      const t = clamped / data.maxSideLen;
      return graphHeight - graphPadBottom - t * (graphHeight - graphPadTop - graphPadBottom);
    }}

    function drawCoverageGraph(intervals) {{
      gctx.clearRect(0, 0, graphWidth, graphHeight);
      gctx.fillStyle = "#050607";
      gctx.fillRect(0, 0, graphWidth, graphHeight);

      const plotLeft = graphPadLeft;
      const plotRight = graphWidth - graphPadRight;
      const plotTop = graphPadTop;
      const plotBottom = graphHeight - graphPadBottom;

      gctx.strokeStyle = "rgba(255, 255, 255, 0.18)";
      gctx.lineWidth = 1;
      gctx.strokeRect(plotLeft + 0.5, plotTop + 0.5, plotRight - plotLeft, plotBottom - plotTop);

      gctx.fillStyle = "rgba(231, 234, 240, 0.78)";
      gctx.font = "12px ui-monospace, SFMono-Regular, Menlo, Consolas, monospace";
      gctx.textAlign = "center";
      gctx.fillText("-π", thetaToX(-Math.PI), graphHeight - 12);
      gctx.fillText("0", thetaToX(0), graphHeight - 12);
      gctx.fillText("π", thetaToX(Math.PI), graphHeight - 12);
      gctx.fillText("theta", (plotLeft + plotRight) * 0.5, graphHeight - 2);

      gctx.textAlign = "right";
      gctx.fillText("0", graphPadLeft - 8, radialToY(0) + 4);
      gctx.fillText(String(Math.round(data.maxSideLen)), graphPadLeft - 8, radialToY(data.maxSideLen) + 4);

      gctx.strokeStyle = "rgba(255, 255, 255, 0.10)";
      for (const theta of [-Math.PI, -0.5 * Math.PI, 0, 0.5 * Math.PI, Math.PI]) {{
        const x = thetaToX(theta);
        gctx.beginPath();
        gctx.moveTo(x + 0.5, plotTop);
        gctx.lineTo(x + 0.5, plotBottom);
        gctx.stroke();
      }}
      for (let i = 1; i < 4; i++) {{
        const y = radialToY((data.maxSideLen * i) / 4);
        gctx.beginPath();
        gctx.moveTo(plotLeft, y + 0.5);
        gctx.lineTo(plotRight, y + 0.5);
        gctx.stroke();
      }}

      for (const interval of intervals) {{
        const a0 = Math.max(thetaMin, Math.min(thetaMax, interval[0]));
        const a1 = Math.max(thetaMin, Math.min(thetaMax, interval[1]));
        const r0 = Math.max(0, Math.min(data.maxSideLen, interval[2]));
        const r1 = Math.max(0, Math.min(data.maxSideLen, interval[3]));
        const segmentId = interval.length >= 5 ? interval[4] : -1;
        if (a1 <= a0 || r1 <= r0) continue;

        const x0 = thetaToX(a0);
        const x1 = thetaToX(a1);
        const y0 = radialToY(r1);
        const y1 = radialToY(r0);
        gctx.fillStyle = weightColor(segmentId, 0.58);
        gctx.fillRect(x0, y0, x1 - x0, y1 - y0);
        gctx.strokeStyle = weightColor(segmentId, 1);
        gctx.strokeRect(x0 + 0.5, y0 + 0.5, Math.max(0, x1 - x0), Math.max(0, y1 - y0));
      }}
    }}

    function describeCell(x, y, cellId) {{
      const count = data.counts[cellId] || 0;
      const centerX = (x + 0.5) * data.quantizationStep;
      const centerY = (y + 0.5) * data.quantizationStep;
      const cell = data.cells[String(cellId)];
      const nActive = cell ? cell.segments.length : 0;
      const nIntervals = cell && cell.intervals ? cell.intervals.length : 0;
      return `cell ${{cellId}}  x=${{x}} y=${{y}}  center=(${{centerX.toFixed(1)}}, ${{centerY.toFixed(1)}})  hits=${{count}}  highlighted segments=${{nActive}}  intervals=${{nIntervals}}`;
    }}

    canvas.addEventListener("mousemove", (event) => {{
      const rect = canvas.getBoundingClientRect();
      const canvasX = (event.clientX - rect.left) * canvas.width / rect.width;
      const canvasY = (event.clientY - rect.top) * canvas.height / rect.height;
      const x = Math.floor(canvasX / (hasImage ? data.quantizationStep : data.cellPx));
      const y = Math.floor(canvasY / (hasImage ? data.quantizationStep : data.cellPx));
      if (x < 0 || y < 0 || x >= data.nX || y >= data.nY) {{
        draw();
        return;
      }}
      const cellId = y * data.nX + x;
      info.textContent = describeCell(x, y, cellId);
      draw(cellId);
    }});

    canvas.addEventListener("mouseleave", () => {{
      info.textContent = "Hover over a quantized cell to highlight its active segments.";
      draw();
    }});

    if (hasImage) {{
      activeImage.onload = () => draw();
      activeImage.src = "data:image/png;base64," + data.imagePngBase64;
    }} else {{
      draw();
    }}
  </script>
</body>
</html>
"""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(html_doc, encoding="utf-8")
    return output_path


class PolygonDetectorImpl:

    def __init__(self, config: PolygonDetectorConfig) -> None:
        self._cfg = config

    def detect(
        self,
        image: np.ndarray,
        lines: np.ndarray,
        segment_weights: np.ndarray | None = None,
    ) -> npt.NDArray[np.float64]:
        """Detect quadrilaterals from line segments.

        Args:
            lines: Array of shape (N, 4) with segments [x1, y1, x2, y2].
            segment_weights: Optional (N,) support weights in [0, 1].

        Returns:
            (M, 4, 2) float64 array of quads in clockwise order.
        """
        if lines is None or lines.size == 0:
            return np.empty((0, 4, 2), np.float64)

        lines = lines if (
            lines.dtype == np.float64) else lines.astype(np.float64)
        if lines.ndim != 2 or lines.shape[1] != 4:
            raise ValueError(f"lines must be (N,4), got shape {lines.shape}")

        if segment_weights is None:
            weights = np.ones((lines.shape[0],), dtype=np.float64)
        else:
            weights = np.asarray(segment_weights, dtype=np.float64)
            if weights.ndim != 1 or weights.shape[0] != lines.shape[0]:
                raise ValueError(
                    "segment_weights must be a 1D array with one value per line, "
                    f"got shape {weights.shape} for {lines.shape[0]} lines"
                )
            weights = np.clip(weights, 0.0, 1.0)

        return self._run_detection(
            image,
            lines,
            weights,
        )

    # @profile
    def _run_detection(
        self,
        image: np.ndarray,
        lines: np.ndarray,
        segment_weights: np.ndarray,
    ) -> np.ndarray:
        """Pipeline: candidates → intersections → intervals → quads.

        Args:
            lines: (N, 4) float64 line segments.

        Returns:
            (M, 4, 2) float64 quadrilaterals passing geometric checks.
        """
        cfg = self._cfg
        h, w = image.shape[:2]
        qs = cfg.quantization_step_px

        N = lines.shape[0]
        p1s = lines[:, :2]
        p2s = lines[:, 2:4]
        dirs = p2s - p1s
        lens = np.linalg.norm(dirs, axis=1)
        half_lens = 0.5 * lens
        dirs = dirs / lens[:, np.newaxis]
        centers = 0.5 * (p1s + p2s)
        normals = np.empty_like(dirs)
        normals[:, 0] = -dirs[:, 1]
        normals[:, 1] = dirs[:, 0]
        quads = np.empty((0, 4, 2), dtype=np.float64)

        corner_response_start = time.perf_counter()
        (
            offsets,
            hit_segment_ids,
            hit_region_ids,
            counts,
            event_angle,
            event_type,
            event_rank,
            event_radial_start,
            event_radial_end,
            event_radial_segment_ids,
            event_counts,
            radial_counts,
            max_events_per_cell,
            max_radials_per_cell,
        ) = corner_response(w, h, qs,
                            N, p1s, p2s, segment_weights,
                            dirs, normals, centers, lens, half_lens,
                            cfg.band_half_width_px,
                            cfg.support_angle_tol,
                            cfg.max_side_length,
                            cfg.min_side_length,
                            cfg.min_angle, cfg.max_angle,
                            np.deg2rad(1.0),
                            cfg.min_side_fill,
                            )
        logger.debug(
            f"{(time.perf_counter() - corner_response_start) * 1000:.2f} ms -- Corner response. Total {counts.sum()} hits, mean {counts.mean():.2f}, max {counts.max()}, median {np.median(counts)}, min {counts.min()}.")

        # save_corner_response_active_segments_html(
        #     "corner_response_active_segments.html",
        #     w, h, qs,
        #     offsets, hit_segment_ids, hit_region_ids, counts,
        #     image=image,
        #     lines=lines,
        #     segment_weights=segment_weights,
        #     event_counts=event_counts,
        #     event_angle=event_angle,
        #     event_type=event_type,
        #     event_rank=event_rank,
        #     event_radial_start=event_radial_start,
        #     event_radial_end=event_radial_end,
        #     event_radial_segment_ids=event_radial_segment_ids,
        #     radial_counts=radial_counts,
        #     max_events_per_cell=max_events_per_cell,
        #     max_radials_per_cell=max_radials_per_cell,
        #     max_side_len=cfg.max_side_length,
        #     title="Corner Response Active Segments after Corner Response"
        # )

        # region_hit_start = time.perf_counter()
        # offsets, hit_segment_ids, hit_region_ids, counts = build_cell_hit_csr_from_butterfly_quads(
        #     w, h, qs, polys_expanded)
        # logger.debug(
        #     f"Cell hit building took {(time.perf_counter() - region_hit_start) * 1000:.2f} ms")

        # logger.debug(
        #     f"Average hits per cell: {counts.mean():.2f}, max hits in a cell: {counts.max()}, total hits: {counts.sum()}")

        # logger.debug(
        #     f"Segment lengths: avg={lens.mean():.2f}, min={lens.min():.2f}, max={lens.max():.2f}")

        # segment_angles = compute_segment_angles(dirs)

        # directions_start = time.perf_counter()
        # phis, scores, counts = process_cells_with_direct_intervals_binary_matrix_sweep(
        #     w,
        #     h,
        #     qs,
        #     offsets,
        #     hit_segment_ids,
        #     hit_region_ids,
        #     centers,
        #     dirs,
        #     normals,
        #     segment_angles,
        #     lens,
        #     cfg.band_half_width_px,
        #     cfg.support_angle_tol,
        #     np.deg2rad(0.1),
        #     cfg.min_side_fill,
        #     cfg.min_side_length,
        #     cfg.max_side_length,
        #     5,
        #     np.deg2rad(5.0),
        #     180,
        #     2.0,
        # )

        # logger.debug(
        #     f"Direction processing took {(time.perf_counter() - directions_start) * 1000:.2f} ms")
        # logger.debug(
        #     f"Total directions found: {counts.sum()}, average per cell: {counts.mean():.2f}, max in a cell: {counts.max()}")

        # # time_sweep_start = time.perf_counter()
        # # # phis, scores, counts, _ev_mean, _ev_min, _ev_max, _ev_median = process_sweep_grid(
        # # #     w, h, qs,
        # # #     p1s, p2s, dirs, normals,
        # # #     cfg.band_half_width_px,
        # # #     cfg.min_side_length, cfg.max_side_length,
        # # #     cfg.support_angle_tol, cfg.min_side_fill, top_k=6,
        # # #     min_angular_dist=np.deg2rad(5.0),
        # # #     min_angular_span=np.deg2rad(0.1),
        # # # )
        # # phis, scores, counts, _ev_mean, _ev_min, _ev_max, _ev_median = process_sweep_grid_inverted(
        # #     w, h, qs,
        # #     p1s, p2s, centers, dirs, lens, normals,
        # #     cfg.band_half_width_px,
        # #     cfg.min_side_length, cfg.max_side_length,
        # #     cfg.support_angle_tol, cfg.min_side_fill, top_k=6,
        # #     min_angular_dist=np.deg2rad(2.0),
        # #     min_angular_span=np.deg2rad(0.1),
        # # )
        # # time_sweep_end = time.perf_counter()

        # # logger.debug(
        # #     f"{(time_sweep_end - time_sweep_start) * 1000:.2f} ms -- Sweep grid. Peaks: {counts.sum()}")

        # # # Take square root of scores to bring them back to linear scale (since they were accumulated quadratically), and also to keep them in a similar range as the original line lengths for easier thresholding and visualization.
        # # scores = np.sqrt(scores)

        # time_pairs_start = time.perf_counter()
        # phis, scores, offsets, cell_ids, pair_indices = extract_valid_peak_pairs(
        #     phis, scores, counts, cfg.min_angle, cfg.max_angle
        # )
        # time_pairs_end = time.perf_counter()
        # logger.debug(
        #     f"{(time_pairs_end - time_pairs_start) * 1000:.2f} ms -- Extracting valid peak pairs. Pairs: {phis.shape[0]}")

        # time_cluster_start = time.perf_counter()
        # active_labels, cluster_centers, cluster_dirs = cluster_peak_pairs(phis, scores, cell_ids, pair_indices,
        #                                                                   n_x, n_y, qs, cfg.min_side_length, cfg.max_side_length,
        #                                                                   score_ratio=0.90
        #                                                                   )
        # time_cluster_end = time.perf_counter()

        # logger.debug(
        #     f"{(time_cluster_end - time_cluster_start) * 1000:.2f} ms -- Clustering. Clusters: {cluster_centers.shape[0]}")

        # direction_phis = cluster_dirs.reshape(-1)
        # direction_centers = np.repeat(
        #     cluster_centers, cluster_dirs.shape[1], axis=0)

        # time_intervals_start = time.perf_counter()
        # uv_u, uv_v, uv_offsets, lr_l, lr_r, lr_offsets = build_uv_lr_intervals(
        #     p1s,
        #     p2s,
        #     dirs,
        #     direction_phis,
        #     direction_centers,
        #     cfg.band_half_width_px,
        #     # TODO: minimum segment length should be a config parameter, then filter segments by it first
        #     np.min(lens),
        #     cfg.min_side_length,
        #     cfg.max_side_length,
        #     cfg.support_angle_tol,
        #     cfg.min_side_fill,
        # )
        # time_intervals_end = time.perf_counter()
        # logger.debug(
        #     f"{(time_intervals_end - time_intervals_start) * 1000:.2f} ms -- Building UV/LR intervals")

        # pair_cells = cell_ids[pair_indices[:, 0]]
        # pair_r = pair_cells // n_x
        # pair_c = pair_cells % n_x
        # pair_x = (pair_c + 0.5) * qs
        # pair_y = (pair_r + 0.5) * qs

        # time_edges_start = time.perf_counter()
        # edges_i, edges_j, dir_i, dir_j, edge_coverages, edges_lengths = extract_quadrilateral_edges(
        #     cluster_centers,
        #     cluster_dirs,
        #     uv_u, uv_v, uv_offsets,
        #     lr_l, lr_r, lr_offsets,
        #     active_labels,
        #     pair_x, pair_y,
        #     qs,
        #     cfg.min_side_length, cfg.max_side_length,
        #     cfg.band_half_width_px,
        #     cfg.support_angle_tol,
        # )
        # time_edges_end = time.perf_counter()
        # logger.debug(
        #     f"{(time_edges_end - time_edges_start) * 1000:.2f} ms -- Extracting quadrilateral edges. Edges: {edges_i.shape[0]}")

        # time_quads_start = time.perf_counter()
        # quads = find_quadrilaterals(
        #     cluster_centers,
        #     cluster_dirs,
        #     edges_i,
        #     edges_j,
        #     dir_i,
        #     dir_j,
        #     edge_coverages,
        #     edges_lengths,
        #     cfg.min_perimeter_fill,
        #     cfg.min_angle,
        #     cfg.max_angle,
        # )
        # time_quads_end = time.perf_counter()
        # logger.debug(
        #     f"{(time_quads_end - time_quads_start) * 1000:.2f} ms -- Finding quadrilaterals. Quads: {quads.shape[0]}")

        return quads
