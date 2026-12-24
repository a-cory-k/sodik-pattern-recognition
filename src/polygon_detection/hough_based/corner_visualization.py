from __future__ import annotations

import base64
import html
import json
import math
from io import BytesIO
from pathlib import Path

import numpy as np

from .theta_score_visualization import debug_background_image


def save_corner_pair_hover_html(
    output_path: str,
    background_image_path: str,
    pixel_ids: np.ndarray,
    x_values: np.ndarray,
    y_values: np.ndarray,
    theta_a: np.ndarray,
    theta_b: np.ndarray,
    dir_a: np.ndarray,
    dir_b: np.ndarray,
    score_a: np.ndarray,
    score_b: np.ndarray,
    run_a: np.ndarray,
    run_b: np.ndarray,
    t_a: np.ndarray,
    t_b: np.ndarray,
    theta_bin_size: float,
    grid_width: int,
    grid_height: int,
    xy_bin_size: float,
) -> None:
    from PIL import Image

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    background = Image.open(background_image_path).convert("RGB")
    original_width = max(1.0, float(grid_width) * float(xy_bin_size))
    original_height = max(1.0, float(grid_height) * float(xy_bin_size))
    display_scale_x = float(background.width) / original_width
    display_scale_y = float(background.height) / original_height
    encoded = BytesIO()
    background.save(encoded, format="PNG")
    image_b64 = base64.b64encode(encoded.getvalue()).decode("ascii")

    by_pixel: dict[str, list[dict[str, float | int]]] = {}
    max_score = 0.0
    for idx in range(pixel_ids.shape[0]):
        pixel_idx = int(pixel_ids[idx])
        a_score = float(score_a[idx])
        b_score = float(score_b[idx])
        max_score = max(max_score, a_score, b_score)
        theta_a_idx = int(theta_a[idx])
        theta_b_idx = int(theta_b[idx])
        a_dir = int(dir_a[idx])
        b_dir = int(dir_b[idx])
        a_angle = theta_a_idx * float(theta_bin_size)
        b_angle = theta_b_idx * float(theta_bin_size)
        if a_dir < 0:
            a_angle += math.pi
        if b_dir < 0:
            b_angle += math.pi
        record = {
            "x": float(x_values[idx]),
            "y": float(y_values[idx]),
            "ta": theta_a_idx,
            "tb": theta_b_idx,
            "da": a_dir,
            "db": b_dir,
            "aa": math.degrees(a_angle),
            "ab": math.degrees(b_angle),
            "sa": a_score,
            "sb": b_score,
            "ra": int(run_a[idx]),
            "rb": int(run_b[idx]),
            "t_a": float(t_a[idx]),
            "t_b": float(t_b[idx]),
            "sum": a_score + b_score,
        }
        key = str(pixel_idx)
        if key not in by_pixel:
            by_pixel[key] = []
        by_pixel[key].append(record)

    for records in by_pixel.values():
        records.sort(key=lambda item: float(item["sum"]), reverse=True)

    payload = {
        "gridWidth": int(grid_width),
        "gridHeight": int(grid_height),
        "binSize": float(xy_bin_size),
        "displayScaleX": display_scale_x,
        "displayScaleY": display_scale_y,
        "thetaBinDeg": math.degrees(float(theta_bin_size)),
        "maxScore": max_score,
        "pairsByPixel": by_pixel,
    }
    payload_json = json.dumps(payload, separators=(",", ":"))
    title = html.escape(path.name)
    document = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>{title}</title>
<style>
  html, body {{
    margin: 0;
    background: #111;
    color: #eee;
    font: 12px/1.35 -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
  }}
  #stage {{
    position: relative;
    display: inline-block;
  }}
  #base {{
    display: block;
    image-rendering: auto;
  }}
  #overlay {{
    position: absolute;
    left: 0;
    top: 0;
    pointer-events: none;
  }}
  #tip {{
    position: fixed;
    display: none;
    max-width: 520px;
    max-height: 420px;
    overflow: auto;
    padding: 8px 10px;
    border: 1px solid rgba(255,255,255,0.24);
    background: rgba(14, 16, 20, 0.94);
    box-shadow: 0 8px 26px rgba(0,0,0,0.45);
    border-radius: 6px;
    white-space: nowrap;
    z-index: 4;
  }}
  .muted {{ color: #aaa; }}
  .pair {{ margin-top: 6px; padding-top: 6px; border-top: 1px solid rgba(255,255,255,0.12); }}
  .a {{ color: #ffb04d; }}
  .b {{ color: #ff4f9a; }}
  .score {{ color: #fff; font-variant-numeric: tabular-nums; }}
</style>
</head>
<body>
<div id="stage">
  <img id="base" src="data:image/png;base64,{image_b64}" alt="debug image">
  <canvas id="overlay"></canvas>
</div>
<div id="tip"></div>
<script>
const data = {payload_json};
const image = document.getElementById('base');
const canvas = document.getElementById('overlay');
const ctx = canvas.getContext('2d');
const tip = document.getElementById('tip');
let selectedKey = null;

function pixelKeyFromPoint(x, y) {{
  const originalX = x / data.displayScaleX;
  const originalY = y / data.displayScaleY;
  const xb = Math.max(0, Math.min(data.gridWidth - 1, Math.floor(originalX / data.binSize + 0.5)));
  const yb = Math.max(0, Math.min(data.gridHeight - 1, Math.floor(originalY / data.binSize + 0.5)));
  return String(yb * data.gridWidth + xb);
}}

function findRecords(x, y) {{
  const key = pixelKeyFromPoint(x, y);
  return [key, data.pairsByPixel[key] || null];
}}

function fmt(v, digits = 2) {{
  return Number(v).toFixed(digits);
}}

function renderTip(key, records) {{
  const pixel = Number(key);
  const xb = pixel % data.gridWidth;
  const yb = Math.floor(pixel / data.gridWidth);
  if (!records || records.length === 0) {{
    return `<div class="muted">x=${{xb}}, y=${{yb}}: no emitted pair</div>`;
  }}
  const shown = records.slice(0, 24);
  let html = `<div><b>x=${{xb}}, y=${{yb}}</b> <span class="muted">pairs=${{records.length}}</span></div>`;
  for (const p of shown) {{
    html += `<div class="pair">`;
    html += `<div><span class="a">A theta=${{p.ta}} dir=${{p.da > 0 ? '+' : '-'}} angle=${{fmt(p.aa)}}deg</span> `;
    html += `<span class="score">score=${{fmt(p.sa, 3)}}</span> <span class="muted">run=${{p.ra}} t=${{fmt(p.t_a, 2)}}</span></div>`;
    html += `<div><span class="b">B theta=${{p.tb}} dir=${{p.db > 0 ? '+' : '-'}} angle=${{fmt(p.ab)}}deg</span> `;
    html += `<span class="score">score=${{fmt(p.sb, 3)}}</span> <span class="muted">run=${{p.rb}} t=${{fmt(p.t_b, 2)}}</span></div>`;
    html += `<div class="muted">sum=${{fmt(p.sum, 3)}} point=(${{fmt(p.x, 1)}}, ${{fmt(p.y, 1)}})</div>`;
    html += `</div>`;
  }}
  if (records.length > shown.length) {{
    html += `<div class="muted pair">showing top ${{shown.length}} by score sum</div>`;
  }}
  return html;
}}

function resizeCanvas() {{
  canvas.width = image.naturalWidth;
  canvas.height = image.naturalHeight;
  canvas.style.width = image.clientWidth + 'px';
  canvas.style.height = image.clientHeight + 'px';
  drawOverlay();
}}

function drawOverlay() {{
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  const maxScore = Math.max(data.maxScore, 1e-9);
  const binCanvasW = data.binSize * data.displayScaleX;
  const binCanvasH = data.binSize * data.displayScaleY;
  for (const [key, records] of Object.entries(data.pairsByPixel)) {{
    const pixel = Number(key);
    const x = ((pixel % data.gridWidth) - 0.5) * binCanvasW;
    const y = (Math.floor(pixel / data.gridWidth) - 0.5) * binCanvasH;
    const best = Math.max(...records.map(p => Math.max(p.sa, p.sb)));
    const alpha = 0.08 + 0.58 * Math.pow(Math.min(1, best / maxScore), 0.45);
    ctx.fillStyle = `rgba(255, 245, 130, ${{alpha}})`;
    ctx.fillRect(x, y, Math.max(1, binCanvasW), Math.max(1, binCanvasH));
  }}
  if (selectedKey !== null) {{
    const pixel = Number(selectedKey);
    const x = ((pixel % data.gridWidth) - 0.5) * binCanvasW;
    const y = (Math.floor(pixel / data.gridWidth) - 0.5) * binCanvasH;
    const w = Math.max(1, binCanvasW);
    const h = Math.max(1, binCanvasH);
    ctx.fillStyle = 'rgba(0, 220, 255, 0.32)';
    ctx.fillRect(x, y, w, h);
    ctx.lineWidth = 1;
    ctx.strokeStyle = 'rgba(255, 255, 255, 0.95)';
    ctx.strokeRect(x + 0.5, y + 0.5, Math.max(0, w - 1), Math.max(0, h - 1));
  }}
}}

image.addEventListener('load', resizeCanvas);
window.addEventListener('resize', resizeCanvas);
image.addEventListener('mousemove', (event) => {{
  const rect = image.getBoundingClientRect();
  const x = (event.clientX - rect.left) * image.naturalWidth / rect.width;
  const y = (event.clientY - rect.top) * image.naturalHeight / rect.height;
  const [key, records] = findRecords(x, y);
  selectedKey = key;
  drawOverlay();
  tip.innerHTML = renderTip(key, records);
  tip.style.display = 'block';
  tip.style.left = Math.min(window.innerWidth - 540, event.clientX + 14) + 'px';
  tip.style.top = Math.min(window.innerHeight - 440, event.clientY + 14) + 'px';
}});
image.addEventListener('mouseleave', () => {{
  selectedKey = null;
  drawOverlay();
  tip.style.display = 'none';
}});
if (image.complete) resizeCanvas();
</script>
</body>
</html>
"""
    path.write_text(document, encoding="utf-8")


def save_corner_intersection_overlay(
    output_path: str,
    image: np.ndarray,
    theta_a: np.ndarray,
    theta_b: np.ndarray,
    rho_a: np.ndarray,
    t_a: np.ndarray,
    dir_a: np.ndarray,
    dir_b: np.ndarray,
    theta_bin_size: float,
    *,
    direction_masks: np.ndarray | None = None,
    score_a: np.ndarray | None = None,
    score_b: np.ndarray | None = None,
    line_theta_offsets: np.ndarray | None = None,
    line_rho_bins: np.ndarray | None = None,
    line_t0: np.ndarray | None = None,
    line_t1: np.ndarray | None = None,
    line_rho_bin_size: float | None = None,
    scale: int = 8,
    point_radius: float = 0.9,
    arrow_length: float = 1.0,
    segment_length: float = 5.0,
    max_draw: int = 80_000,
    max_line_draw: int = 20_000,
) -> None:
    from PIL import Image, ImageDraw

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    background = debug_background_image(image).convert("RGB")
    if scale != 1:
        background = background.resize(
            (background.width * scale, background.height * scale),
            resample=Image.Resampling.BILINEAR,
        )
    draw = ImageDraw.Draw(background, "RGBA")

    if (
        line_theta_offsets is not None
        and line_rho_bins is not None
        and line_t0 is not None
        and line_t1 is not None
        and line_rho_bin_size is not None
    ):
        _draw_hough_segment_underlay(
            draw,
            line_theta_offsets,
            line_rho_bins,
            line_t0,
            line_t1,
            theta_bin_size,
            float(line_rho_bin_size),
            scale,
            background.width,
            background.height,
            max_line_draw,
        )

    count = int(theta_a.shape[0])
    if count == 0:
        background.save(path)
        return

    score_alpha_enabled = (
        score_a is not None
        and score_b is not None
        and score_a.shape[0] == count
        and score_b.shape[0] == count
    )
    max_score = 0.0
    if score_alpha_enabled:
        if score_a.shape[0] > 0:
            max_score = max(max_score, float(np.max(score_a)))
        if score_b.shape[0] > 0:
            max_score = max(max_score, float(np.max(score_b)))
        if max_score <= 0.0:
            score_alpha_enabled = False

    stride = 1
    if count > max_draw:
        stride = int(np.ceil(float(count) / float(max_draw)))

    for idx in range(0, count, stride):
        theta_a_value = float(theta_a[idx]) * theta_bin_size
        theta_b_value = float(theta_b[idx]) * theta_bin_size
        normal_a_x = float(np.cos(theta_a_value))
        normal_a_y = float(np.sin(theta_a_value))
        tangent_a_x = -normal_a_y
        tangent_a_y = normal_a_x
        tangent_b_x = -float(np.sin(theta_b_value))
        tangent_b_y = float(np.cos(theta_b_value))

        x = float(rho_a[idx]) * normal_a_x + float(t_a[idx]) * tangent_a_x
        y = float(rho_a[idx]) * normal_a_y + float(t_a[idx]) * tangent_a_y
        sx = x * scale
        sy = y * scale
        if sx < 0.0 or sx >= background.width or sy < 0.0 or sy >= background.height:
            continue

        da = int(dir_a[idx])
        db = int(dir_b[idx])
        draw_db = db
        draw_b_sign = 1.0
        if int(theta_b[idx]) < int(theta_a[idx]):
            draw_db = -draw_db
            draw_b_sign = -1.0
        mask = 0
        if direction_masks is not None and direction_masks.shape[0] == count:
            mask = int(direction_masks[idx])
        if mask != 0:
            active_count = 0
            if mask & 1:
                active_count += 1
            if mask & 2:
                active_count += 1
            if mask & 4:
                active_count += 1
            if mask & 8:
                active_count += 1
            if active_count >= 4:
                point_color = (255, 255, 255, 175)
            elif active_count == 3:
                point_color = (255, 120, 255, 160)
            elif mask == 0b0001:
                point_color = (255, 60, 50, 145)
            elif mask == 0b0010:
                point_color = (255, 230, 45, 150)
            elif mask == 0b0100:
                point_color = (190, 80, 255, 150)
            elif mask == 0b1000:
                point_color = (40, 180, 255, 145)
            else:
                point_color = (230, 230, 230, 150)
            arrow_a_pos_color = (255, 135, 45, 160)
            arrow_a_neg_color = (175, 85, 255, 160)
            arrow_b_pos_color = (255, 35, 115, 160)
            arrow_b_neg_color = (40, 230, 210, 160)
            segment_a_pos_color = (255, 135, 45, 95)
            segment_a_neg_color = (175, 85, 255, 95)
            segment_b_pos_color = (255, 35, 115, 95)
            segment_b_neg_color = (40, 230, 210, 95)
        elif da > 0 and draw_db > 0:
            point_color = (255, 60, 50, 130)
            arrow_a_color = (255, 135, 45, 150)
            arrow_b_color = (255, 35, 115, 150)
            segment_a_color = (255, 135, 45, 90)
            segment_b_color = (255, 35, 115, 90)
        elif da < 0 and draw_db < 0:
            point_color = (40, 180, 255, 130)
            arrow_a_color = (40, 225, 255, 150)
            arrow_b_color = (80, 120, 255, 150)
            segment_a_color = (40, 225, 255, 90)
            segment_b_color = (80, 120, 255, 90)
        elif da > 0 and draw_db < 0:
            point_color = (255, 230, 45, 135)
            arrow_a_color = (255, 185, 35, 155)
            arrow_b_color = (120, 245, 90, 155)
            segment_a_color = (255, 185, 35, 90)
            segment_b_color = (120, 245, 90, 90)
        else:
            point_color = (190, 80, 255, 135)
            arrow_a_color = (175, 85, 255, 155)
            arrow_b_color = (40, 230, 210, 155)
            segment_a_color = (175, 85, 255, 90)
            segment_b_color = (40, 230, 210, 90)

        if score_alpha_enabled and mask == 0:
            pair_max_score = max(float(score_a[idx]), float(score_b[idx]))
            arrow_a_color = _score_scaled_color(
                arrow_a_color, float(score_a[idx]), pair_max_score, 18
            )
            arrow_b_color = _score_scaled_color(
                arrow_b_color, float(score_b[idx]), pair_max_score, 18
            )
            segment_a_color = _score_scaled_color(
                segment_a_color, float(score_a[idx]), pair_max_score, 8
            )
            segment_b_color = _score_scaled_color(
                segment_b_color, float(score_b[idx]), pair_max_score, 8
            )

        segment_px = segment_length * scale
        if mask != 0:
            if mask & 1:
                _draw_segment_line(draw, sx, sy, tangent_a_x, tangent_a_y,
                                   segment_px, segment_a_pos_color)
                _draw_segment_line(draw, sx, sy, tangent_b_x * draw_b_sign, tangent_b_y * draw_b_sign,
                                   segment_px, segment_b_pos_color)
            if mask & 2:
                _draw_segment_line(draw, sx, sy, tangent_a_x, tangent_a_y,
                                   segment_px, segment_a_pos_color)
                _draw_segment_line(draw, sx, sy, -tangent_b_x * draw_b_sign, -tangent_b_y * draw_b_sign,
                                   segment_px, segment_b_neg_color)
            if mask & 4:
                _draw_segment_line(draw, sx, sy, -tangent_a_x, -tangent_a_y,
                                   segment_px, segment_a_neg_color)
                _draw_segment_line(draw, sx, sy, tangent_b_x * draw_b_sign, tangent_b_y * draw_b_sign,
                                   segment_px, segment_b_pos_color)
            if mask & 8:
                _draw_segment_line(draw, sx, sy, -tangent_a_x, -tangent_a_y,
                                   segment_px, segment_a_neg_color)
                _draw_segment_line(draw, sx, sy, -tangent_b_x * draw_b_sign, -tangent_b_y * draw_b_sign,
                                   segment_px, segment_b_neg_color)
        else:
            _draw_segment_line(
                draw,
                sx,
                sy,
                tangent_a_x * float(da),
                tangent_a_y * float(da),
                segment_px,
                segment_a_color,
            )
            _draw_segment_line(
                draw,
                sx,
                sy,
                tangent_b_x * float(draw_db),
                tangent_b_y * float(draw_db),
                segment_px,
                segment_b_color,
            )

        draw.ellipse(
            (
                sx - point_radius,
                sy - point_radius,
                sx + point_radius,
                sy + point_radius,
            ),
            fill=point_color,
        )
        if mask != 0:
            if mask & 1:
                _draw_arrow(draw, sx, sy, tangent_a_x, tangent_a_y,
                            arrow_length * scale, arrow_a_pos_color)
                _draw_arrow(draw, sx, sy, tangent_b_x * draw_b_sign, tangent_b_y * draw_b_sign,
                            arrow_length * scale, arrow_b_pos_color)
            if mask & 2:
                _draw_arrow(draw, sx, sy, tangent_a_x, tangent_a_y,
                            arrow_length * scale, arrow_a_pos_color)
                _draw_arrow(draw, sx, sy, -tangent_b_x * draw_b_sign, -tangent_b_y * draw_b_sign,
                            arrow_length * scale, arrow_b_neg_color)
            if mask & 4:
                _draw_arrow(draw, sx, sy, -tangent_a_x, -tangent_a_y,
                            arrow_length * scale, arrow_a_neg_color)
                _draw_arrow(draw, sx, sy, tangent_b_x * draw_b_sign, tangent_b_y * draw_b_sign,
                            arrow_length * scale, arrow_b_pos_color)
            if mask & 8:
                _draw_arrow(draw, sx, sy, -tangent_a_x, -tangent_a_y,
                            arrow_length * scale, arrow_a_neg_color)
                _draw_arrow(draw, sx, sy, -tangent_b_x * draw_b_sign, -tangent_b_y * draw_b_sign,
                            arrow_length * scale, arrow_b_neg_color)
        else:
            _draw_arrow(
                draw,
                sx,
                sy,
                tangent_a_x * float(da),
                tangent_a_y * float(da),
                arrow_length * scale,
                arrow_a_color,
            )
            _draw_arrow(
                draw,
                sx,
                sy,
                tangent_b_x * float(draw_db),
                tangent_b_y * float(draw_db),
                arrow_length * scale,
                arrow_b_color,
            )

    background.save(path)


def save_corner_xy_strip_nms_overlay(
    output_path: str,
    image: np.ndarray,
    touched_pixels: np.ndarray,
    grid_width: int,
    grid_height: int,
    xy_bin_size: float,
    first_optimal_mask: np.ndarray,
    second_optimal_mask: np.ndarray,
    *,
    scale: int = 8,
    max_draw: int = 500_000,
) -> None:
    from PIL import Image, ImageDraw

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    background = debug_background_image(image).convert("RGB")
    if scale != 1:
        background = background.resize(
            (background.width * scale, background.height * scale),
            resample=Image.Resampling.BILINEAR,
        )
    draw = ImageDraw.Draw(background, "RGBA")

    count = int(touched_pixels.shape[0])
    if count == 0:
        background.save(path)
        return
    stride = 1
    if count > max_draw:
        stride = int(np.ceil(float(count) / float(max_draw)))

    cell = max(1.0, float(xy_bin_size) * float(scale))
    yellow = (255, 225, 40, 86)
    cyan = (20, 235, 255, 172)
    purple = (205, 80, 255, 172)
    both_outline = (255, 255, 255, 210)

    for touched_idx in range(0, count, stride):
        pixel_idx = int(touched_pixels[touched_idx])
        x_bin = pixel_idx % int(grid_width)
        y_bin = pixel_idx // int(grid_width)
        if y_bin < 0 or y_bin >= int(grid_height):
            continue
        x0 = (float(x_bin) - 0.5) * cell
        y0 = (float(y_bin) - 0.5) * cell
        x1 = x0 + cell
        y1 = y0 + cell
        draw.rectangle((x0, y0, x1, y1), fill=yellow)

        first = (
            touched_idx < first_optimal_mask.shape[0]
            and int(first_optimal_mask[touched_idx]) != 0
        )
        second = (
            touched_idx < second_optimal_mask.shape[0]
            and int(second_optimal_mask[touched_idx]) != 0
        )
        if first and second:
            mid = (x0 + x1) * 0.5
            draw.rectangle((x0, y0, mid, y1), fill=cyan)
            draw.rectangle((mid, y0, x1, y1), fill=purple)
            draw.rectangle((x0, y0, x1, y1), outline=both_outline, width=1)
        elif first:
            draw.rectangle((x0, y0, x1, y1), fill=cyan)
        elif second:
            draw.rectangle((x0, y0, x1, y1), fill=purple)

    background.save(path)


def save_corner_edge_graph_overlay(
    output_path: str,
    image: np.ndarray,
    corner_x: np.ndarray,
    corner_y: np.ndarray,
    edge_from_corner: np.ndarray,
    edge_to_corner: np.ndarray,
    edge_weight: np.ndarray | None = None,
    *,
    highlight_edge_from_corner: np.ndarray | None = None,
    highlight_edge_to_corner: np.ndarray | None = None,
    highlight_edge_weight: np.ndarray | None = None,
    scale: int = 4,
    point_radius: float = 0.65,
    max_edges: int = 80_000,
    max_points: int = 80_000,
) -> None:
    from PIL import Image, ImageDraw

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    background = debug_background_image(image).convert("RGB")
    if scale != 1:
        background = background.resize(
            (background.width * scale, background.height * scale),
            resample=Image.Resampling.BILINEAR,
        )
    draw = ImageDraw.Draw(background, "RGBA")

    point_count = int(corner_x.shape[0])
    edge_count = int(edge_from_corner.shape[0])

    def draw_edges(
        from_corner: np.ndarray,
        to_corner: np.ndarray,
        weights: np.ndarray | None,
        base_color: tuple[int, int, int],
        min_alpha: int,
        max_alpha: int,
        width: int,
    ) -> None:
        local_edge_count = int(from_corner.shape[0])
        max_weight = 0.0
        if weights is not None and weights.shape[0] == local_edge_count and local_edge_count > 0:
            max_weight = float(np.max(weights))

        stride = 1
        if local_edge_count > max_edges:
            stride = int(np.ceil(float(local_edge_count) / float(max_edges)))

        for edge_idx in range(0, local_edge_count, stride):
            src = int(from_corner[edge_idx])
            dst = int(to_corner[edge_idx])
            if src < 0 or dst < 0 or src >= point_count or dst >= point_count:
                continue
            x0 = float(corner_x[src]) * float(scale)
            y0 = float(corner_y[src]) * float(scale)
            x1 = float(corner_x[dst]) * float(scale)
            y1 = float(corner_y[dst]) * float(scale)
            if (
                (x0 < 0.0 and x1 < 0.0)
                or (y0 < 0.0 and y1 < 0.0)
                or (x0 >= background.width and x1 >= background.width)
                or (y0 >= background.height and y1 >= background.height)
            ):
                continue

            alpha = min_alpha
            if max_weight > 0.0 and weights is not None:
                ratio = max(0.0, min(1.0, float(weights[edge_idx]) / max_weight))
                alpha = int(float(min_alpha) + float(max_alpha - min_alpha) * math.sqrt(ratio))
            draw.line(
                (x0, y0, x1, y1),
                fill=(base_color[0], base_color[1], base_color[2], alpha),
                width=width,
            )

    draw_edges(
        edge_from_corner,
        edge_to_corner,
        edge_weight,
        (255, 178, 45),
        48,
        150,
        max(1, scale // 2),
    )
    if highlight_edge_from_corner is not None and highlight_edge_to_corner is not None:
        draw_edges(
            highlight_edge_from_corner,
            highlight_edge_to_corner,
            highlight_edge_weight,
            (35, 235, 255),
            95,
            235,
            max(1, scale // 2 + 1),
        )

    point_stride = 1
    if point_count > max_points:
        point_stride = int(np.ceil(float(point_count) / float(max_points)))

    r = max(1.0, float(point_radius) * float(scale))
    for point_idx in range(0, point_count, point_stride):
        x = float(corner_x[point_idx]) * float(scale)
        y = float(corner_y[point_idx]) * float(scale)
        if x < 0.0 or x >= background.width or y < 0.0 or y >= background.height:
            continue
        draw.ellipse(
            (x - r, y - r, x + r, y + r),
            fill=(255, 236, 70, 230),
            outline=(20, 20, 20, 210),
            width=max(1, scale // 2),
        )

    background.save(path)


def save_corner_connection_hover_html(
    output_path: str,
    image: np.ndarray,
    corner_x: np.ndarray,
    corner_y: np.ndarray,
    corner_theta_a: np.ndarray,
    corner_theta_b: np.ndarray,
    corner_dir_a: np.ndarray,
    corner_dir_b: np.ndarray,
    corner_score_a: np.ndarray,
    corner_score_b: np.ndarray,
    edge_from_corner: np.ndarray,
    edge_from_side: np.ndarray,
    edge_to_corner: np.ndarray,
    edge_to_side: np.ndarray,
    edge_distance: np.ndarray,
    edge_side_fill: np.ndarray,
    theta_bin_size: float,
    *,
    candidate_edge_from_corner: np.ndarray | None = None,
    candidate_edge_from_side: np.ndarray | None = None,
    candidate_edge_to_corner: np.ndarray | None = None,
    candidate_edge_to_side: np.ndarray | None = None,
    candidate_edge_distance: np.ndarray | None = None,
    scale: int = 4,
) -> None:
    from PIL import Image

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    background = debug_background_image(image).convert("RGB")
    if scale != 1:
        background = background.resize(
            (background.width * scale, background.height * scale),
            resample=Image.Resampling.BILINEAR,
        )
    encoded = BytesIO()
    background.save(encoded, format="PNG")
    image_b64 = base64.b64encode(encoded.getvalue()).decode("ascii")

    corners: list[list[float | int]] = []
    for corner_idx in range(int(corner_x.shape[0])):
        corners.append(
            [
                float(corner_x[corner_idx]) * float(scale),
                float(corner_y[corner_idx]) * float(scale),
                int(corner_theta_a[corner_idx]),
                int(corner_theta_b[corner_idx]),
                int(corner_dir_a[corner_idx]),
                int(corner_dir_b[corner_idx]),
                float(corner_score_a[corner_idx]),
                float(corner_score_b[corner_idx]),
            ]
        )

    def pack_edges(
        from_corner: np.ndarray,
        from_side: np.ndarray,
        to_corner: np.ndarray,
        to_side: np.ndarray,
        distance: np.ndarray | None,
        side_fill: np.ndarray | None,
    ) -> list[list[float | int]]:
        packed: list[list[float | int]] = []
        local_edge_count = int(from_corner.shape[0])
        has_distance = distance is not None and distance.shape[0] == local_edge_count
        has_fill = side_fill is not None and side_fill.shape[0] == local_edge_count
        for edge_idx in range(local_edge_count):
            packed.append(
                [
                    int(from_corner[edge_idx]),
                    int(from_side[edge_idx]),
                    int(to_corner[edge_idx]),
                    int(to_side[edge_idx]),
                    float(distance[edge_idx]) if has_distance else 0.0,
                    float(side_fill[edge_idx]) if has_fill else 0.0,
                ]
            )
        return packed

    edges = pack_edges(
        edge_from_corner,
        edge_from_side,
        edge_to_corner,
        edge_to_side,
        edge_distance,
        edge_side_fill,
    )
    candidate_edges: list[list[float | int]] = []
    if (
        candidate_edge_from_corner is not None
        and candidate_edge_from_side is not None
        and candidate_edge_to_corner is not None
        and candidate_edge_to_side is not None
    ):
        candidate_edges = pack_edges(
            candidate_edge_from_corner,
            candidate_edge_from_side,
            candidate_edge_to_corner,
            candidate_edge_to_side,
            candidate_edge_distance,
            None,
        )

    accepted_pairs = {
        (
            int(edge_from_corner[edge_idx]),
            int(edge_from_side[edge_idx]),
            int(edge_to_corner[edge_idx]),
            int(edge_to_side[edge_idx]),
        )
        for edge_idx in range(int(edge_from_corner.shape[0]))
    }
    pre_only_edges: list[list[float | int]] = []
    for edge in candidate_edges:
        key = (
            int(edge[0]),
            int(edge[1]),
            int(edge[2]),
            int(edge[3]),
        )
        if key not in accepted_pairs:
            pre_only_edges.append(edge)

    payload = {
        "width": background.width,
        "height": background.height,
        "scale": int(scale),
        "thetaBinDeg": math.degrees(float(theta_bin_size)),
        "corners": corners,
        "edges": edges,
        "candidateEdges": candidate_edges,
        "preOnlyEdges": pre_only_edges,
    }
    payload_json = json.dumps(payload, separators=(",", ":"))
    title = html.escape(path.name)
    document = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>{title}</title>
<style>
  html, body {{
    margin: 0;
    background: #111;
    color: #eee;
    font: 12px/1.35 -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
  }}
  #stage {{
    position: relative;
    display: inline-block;
  }}
  #base {{
    display: block;
    image-rendering: auto;
  }}
  #overlay {{
    position: absolute;
    left: 0;
    top: 0;
    pointer-events: none;
  }}
  #tip {{
    position: fixed;
    display: none;
    max-width: 620px;
    max-height: 520px;
    overflow: auto;
    padding: 8px 10px;
    border: 1px solid rgba(255,255,255,0.24);
    background: rgba(14, 16, 20, 0.94);
    box-shadow: 0 8px 26px rgba(0,0,0,0.45);
    border-radius: 6px;
    white-space: nowrap;
    z-index: 4;
  }}
  .muted {{ color: #aaa; }}
  .out {{ color: #3be8ff; }}
  .in {{ color: #ffbd45; }}
  .score {{ color: #fff; font-variant-numeric: tabular-nums; }}
  .edge {{ margin-top: 5px; padding-top: 5px; border-top: 1px solid rgba(255,255,255,0.12); }}
</style>
</head>
<body>
<div id="stage">
  <img id="base" src="data:image/png;base64,{image_b64}" alt="debug image">
  <canvas id="overlay"></canvas>
</div>
<div id="tip"></div>
<script>
const data = {payload_json};
const image = document.getElementById('base');
const canvas = document.getElementById('overlay');
const ctx = canvas.getContext('2d');
const tip = document.getElementById('tip');
const outgoing = Array.from({{length: data.corners.length}}, () => []);
const incoming = Array.from({{length: data.corners.length}}, () => []);
const preOutgoing = Array.from({{length: data.corners.length}}, () => []);
const preIncoming = Array.from({{length: data.corners.length}}, () => []);
for (let i = 0; i < data.edges.length; i++) {{
  const edge = data.edges[i];
  const src = edge[0];
  const dst = edge[2];
  if (src >= 0 && src < outgoing.length) outgoing[src].push(i);
  if (dst >= 0 && dst < incoming.length) incoming[dst].push(i);
}}
for (let i = 0; i < data.preOnlyEdges.length; i++) {{
  const edge = data.preOnlyEdges[i];
  const src = edge[0];
  const dst = edge[2];
  if (src >= 0 && src < preOutgoing.length) preOutgoing[src].push(i);
  if (dst >= 0 && dst < preIncoming.length) preIncoming[dst].push(i);
}}
let selected = -1;

function fmt(v, digits = 2) {{
  return Number(v).toFixed(digits);
}}

function angleDeg(thetaIdx, dir) {{
  let angle = thetaIdx * data.thetaBinDeg;
  if (dir < 0) angle += 180.0;
  return angle;
}}

function nearestCorner(x, y) {{
  let best = -1;
  let bestD2 = 16 * 16;
  for (let i = 0; i < data.corners.length; i++) {{
    const c = data.corners[i];
    const dx = c[0] - x;
    const dy = c[1] - y;
    const d2 = dx * dx + dy * dy;
    if (d2 < bestD2) {{
      bestD2 = d2;
      best = i;
    }}
  }}
  return best;
}}

function sideLabel(side) {{
  return side === 0 ? 'A' : 'B';
}}

function cornerLine(idx) {{
  const c = data.corners[idx];
  return `#${{idx}} (${{fmt(c[0] / data.scale, 1)}}, ${{fmt(c[1] / data.scale, 1)}}) `
    + `A θ=${{c[2]}} dir=${{c[4] > 0 ? '+' : '-'}} angle=${{fmt(angleDeg(c[2], c[4]))}}deg score=${{fmt(c[6], 3)}} `
    + `B θ=${{c[3]}} dir=${{c[5] > 0 ? '+' : '-'}} angle=${{fmt(angleDeg(c[3], c[5]))}}deg score=${{fmt(c[7], 3)}}`;
}}

function edgeLine(edgeIdx, directionClass, source = 'accepted') {{
  const edgeList = source === 'pre' ? data.preOnlyEdges : data.edges;
  const e = edgeList[edgeIdx];
  const src = e[0];
  const dst = e[2];
  const label = source === 'pre' ? 'pre-potential' : 'accepted';
  return `<div class="edge ${{directionClass}}">`
    + `${{directionClass === 'out' ? 'out' : 'in'}} ${{label}} edge #${{edgeIdx}}: `
    + `#${{src}}.${{sideLabel(e[1])}} → #${{dst}}.${{sideLabel(e[3])}} `
    + `<span class="score">dist=${{fmt(e[4], 2)}} fill=${{fmt(e[5], 4)}}</span>`
    + `<div class="muted">${{cornerLine(directionClass === 'out' ? dst : src)}}</div>`
    + `</div>`;
}}

function renderTip(idx) {{
  if (idx < 0) return '';
  const out = outgoing[idx] || [];
  const inc = incoming[idx] || [];
  const preOut = preOutgoing[idx] || [];
  const preIn = preIncoming[idx] || [];
  let html = `<div><b>${{cornerLine(idx)}}</b></div>`;
  html += `<div class="muted">accepted outgoing=${{out.length}} incoming=${{inc.length}} | pre-potential-only outgoing=${{preOut.length}} incoming=${{preIn.length}}</div>`;
  for (const edgeIdx of out.slice(0, 80)) html += edgeLine(edgeIdx, 'out', 'accepted');
  if (out.length > 80) html += `<div class="muted edge">showing first 80 outgoing edges</div>`;
  for (const edgeIdx of inc.slice(0, 80)) html += edgeLine(edgeIdx, 'in', 'accepted');
  if (inc.length > 80) html += `<div class="muted edge">showing first 80 incoming edges</div>`;
  for (const edgeIdx of preOut.slice(0, 80)) html += edgeLine(edgeIdx, 'out', 'pre');
  if (preOut.length > 80) html += `<div class="muted edge">showing first 80 pre-potential outgoing edges</div>`;
  for (const edgeIdx of preIn.slice(0, 80)) html += edgeLine(edgeIdx, 'in', 'pre');
  if (preIn.length > 80) html += `<div class="muted edge">showing first 80 pre-potential incoming edges</div>`;
  return html;
}}

function resizeCanvas() {{
  canvas.width = image.naturalWidth;
  canvas.height = image.naturalHeight;
  canvas.style.width = image.clientWidth + 'px';
  canvas.style.height = image.clientHeight + 'px';
  drawOverlay();
}}

function drawBaseCorners() {{
  ctx.fillStyle = 'rgba(255, 235, 80, 0.42)';
  for (const c of data.corners) {{
    ctx.beginPath();
    ctx.arc(c[0], c[1], 2.2, 0, Math.PI * 2);
    ctx.fill();
  }}
}}

function drawEdgeRecord(e, color, width) {{
  const src = data.corners[e[0]];
  const dst = data.corners[e[2]];
  if (!src || !dst) return;
  ctx.strokeStyle = color;
  ctx.lineWidth = width;
  ctx.beginPath();
  ctx.moveTo(src[0], src[1]);
  ctx.lineTo(dst[0], dst[1]);
  ctx.stroke();
  const vx = dst[0] - src[0];
  const vy = dst[1] - src[1];
  const len = Math.hypot(vx, vy);
  if (len > 1e-6) {{
    const ux = vx / len;
    const uy = vy / len;
    const px = -uy;
    const py = ux;
    const ax = dst[0] - ux * 9;
    const ay = dst[1] - uy * 9;
    ctx.beginPath();
    ctx.moveTo(dst[0], dst[1]);
    ctx.lineTo(ax + px * 4, ay + py * 4);
    ctx.moveTo(dst[0], dst[1]);
    ctx.lineTo(ax - px * 4, ay - py * 4);
    ctx.stroke();
  }}
}}

function drawEdge(edgeIdx, color, width) {{
  drawEdgeRecord(data.edges[edgeIdx], color, width);
}}

function drawOverlay() {{
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  drawBaseCorners();
  if (selected < 0) return;
  for (const edgeIdx of preIncoming[selected] || []) drawEdgeRecord(data.preOnlyEdges[edgeIdx], 'rgba(185, 105, 255, 0.70)', 1.5);
  for (const edgeIdx of preOutgoing[selected] || []) drawEdgeRecord(data.preOnlyEdges[edgeIdx], 'rgba(185, 105, 255, 0.70)', 1.5);
  for (const edgeIdx of incoming[selected] || []) drawEdge(edgeIdx, 'rgba(255, 189, 69, 0.92)', 2.5);
  for (const edgeIdx of outgoing[selected] || []) drawEdge(edgeIdx, 'rgba(59, 232, 255, 0.92)', 2.5);
  const c = data.corners[selected];
  ctx.fillStyle = 'rgba(255, 255, 255, 0.96)';
  ctx.strokeStyle = 'rgba(0, 0, 0, 0.9)';
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.arc(c[0], c[1], 6.5, 0, Math.PI * 2);
  ctx.fill();
  ctx.stroke();
}}

image.addEventListener('load', resizeCanvas);
window.addEventListener('resize', resizeCanvas);
image.addEventListener('mousemove', (event) => {{
  const rect = image.getBoundingClientRect();
  const x = (event.clientX - rect.left) * image.naturalWidth / rect.width;
  const y = (event.clientY - rect.top) * image.naturalHeight / rect.height;
  selected = nearestCorner(x, y);
  drawOverlay();
  if (selected >= 0) {{
    tip.innerHTML = renderTip(selected);
    tip.style.display = 'block';
    tip.style.left = Math.min(window.innerWidth - 650, event.clientX + 14) + 'px';
    tip.style.top = Math.min(window.innerHeight - 540, event.clientY + 14) + 'px';
  }} else {{
    tip.style.display = 'none';
  }}
}});
image.addEventListener('mouseleave', () => {{
  selected = -1;
  drawOverlay();
  tip.style.display = 'none';
}});
if (image.complete) resizeCanvas();
</script>
</body>
</html>
"""
    path.write_text(document, encoding="utf-8")


def save_corner_cycle_overlay(
    output_path: str,
    image: np.ndarray,
    corner_x: np.ndarray,
    corner_y: np.ndarray,
    cycle_nodes: np.ndarray,
    cycle_scores: np.ndarray | None = None,
    *,
    scale: int = 4,
    point_radius: float = 1.4,
) -> None:
    from PIL import Image, ImageDraw

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    background = debug_background_image(image).convert("RGB")
    if scale != 1:
        background = background.resize(
            (background.width * scale, background.height * scale),
            resample=Image.Resampling.BILINEAR,
        )
    draw = ImageDraw.Draw(background, "RGBA")

    colors = (
        (255, 70, 70, 225),
        (40, 220, 255, 225),
        (255, 210, 55, 225),
        (170, 95, 255, 225),
        (90, 255, 110, 225),
        (255, 120, 35, 225),
        (70, 135, 255, 225),
        (255, 80, 190, 225),
        (120, 255, 220, 225),
        (210, 255, 80, 225),
        (255, 145, 145, 225),
        (205, 165, 255, 225),
    )
    point_count = int(corner_x.shape[0])
    cycle_count = int(cycle_nodes.shape[0])
    for cycle_idx in range(cycle_count):
        pts: list[tuple[float, float]] = []
        valid = True
        for local_idx in range(4):
            corner_idx = int(cycle_nodes[cycle_idx, local_idx])
            if corner_idx < 0 or corner_idx >= point_count:
                valid = False
                break
            pts.append(
                (
                    float(corner_x[corner_idx]) * float(scale),
                    float(corner_y[corner_idx]) * float(scale),
                )
            )
        if not valid:
            continue

        cx = 0.0
        cy = 0.0
        for x, y in pts:
            cx += x
            cy += y
        cx *= 0.25
        cy *= 0.25
        offset = float((cycle_idx % 9) - 4) * max(1.0, float(scale) * 0.45)
        if offset != 0.0:
            shifted_pts: list[tuple[float, float]] = []
            for x, y in pts:
                vx = x - cx
                vy = y - cy
                norm = math.sqrt(vx * vx + vy * vy)
                if norm > 1.0e-6:
                    x += offset * vx / norm
                    y += offset * vy / norm
                shifted_pts.append((x, y))
            pts = shifted_pts

        color = colors[cycle_idx % len(colors)]
        outline_width = max(2, int(scale))
        draw.line(pts + [pts[0]], fill=color, width=outline_width, joint="curve")

        r = max(1.0, float(point_radius) * float(scale))
        for point_idx, (x, y) in enumerate(pts):
            draw.ellipse(
                (x - r, y - r, x + r, y + r),
                fill=color,
                outline=(15, 15, 15, 230),
                width=max(1, scale // 2),
            )
            label = str(cycle_idx + 1)
            if cycle_scores is not None and point_idx == 0 and cycle_idx < cycle_scores.shape[0]:
                label = f"{cycle_idx + 1}:{float(cycle_scores[cycle_idx]):.0f}"
            draw.text((x + r + 2.0, y - r - 2.0), label, fill=(255, 255, 255, 235))

    background.save(path)


def _score_scaled_color(
    color: tuple[int, int, int, int],
    score: float,
    max_score: float,
    min_alpha: int,
) -> tuple[int, int, int, int]:
    if max_score <= 0.0 or score <= 0.0:
        return (color[0], color[1], color[2], min_alpha)
    ratio = min(1.0, score / max_score)
    ratio = ratio * ratio
    alpha = int(float(min_alpha) +
                (float(color[3]) - float(min_alpha)) * ratio)
    return (color[0], color[1], color[2], alpha)


def _draw_hough_segment_underlay(
    draw,
    theta_offsets: np.ndarray,
    rho_bins: np.ndarray,
    t0_values: np.ndarray,
    t1_values: np.ndarray,
    theta_bin_size: float,
    rho_bin_size: float,
    scale: int,
    width: int,
    height: int,
    max_draw: int,
) -> None:
    segment_count = int(rho_bins.shape[0])
    if segment_count <= 0:
        return
    stride = 1
    if segment_count > max_draw:
        stride = int(np.ceil(float(segment_count) / float(max_draw)))

    for theta_idx in range(theta_offsets.shape[0] - 1):
        start = int(theta_offsets[theta_idx])
        end = int(theta_offsets[theta_idx + 1])
        if start >= end:
            continue
        theta_value = float(theta_idx) * theta_bin_size
        normal_x = float(np.cos(theta_value))
        normal_y = float(np.sin(theta_value))
        tangent_x = -normal_y
        tangent_y = normal_x
        for seg_idx in range(start, end, stride):
            rho = float(rho_bins[seg_idx]) * rho_bin_size
            t0 = float(t0_values[seg_idx])
            t1 = float(t1_values[seg_idx])
            x0 = (rho * normal_x + t0 * tangent_x) * scale
            y0 = (rho * normal_y + t0 * tangent_y) * scale
            x1 = (rho * normal_x + t1 * tangent_x) * scale
            y1 = (rho * normal_y + t1 * tangent_y) * scale
            if (
                (x0 < 0.0 and x1 < 0.0)
                or (x0 >= width and x1 >= width)
                or (y0 < 0.0 and y1 < 0.0)
                or (y0 >= height and y1 >= height)
            ):
                continue
            draw.line((x0, y0, x1, y1), fill=(235, 245, 255, 78), width=1)


def _draw_segment_line(
    draw,
    x: float,
    y: float,
    dx: float,
    dy: float,
    length: float,
    color: tuple[int, int, int, int],
) -> None:
    norm = float(np.hypot(dx, dy))
    if norm <= 1e-12:
        return
    ux = dx / norm
    uy = dy / norm
    end_x = x + ux * length
    end_y = y + uy * length
    draw.line((x, y, end_x, end_y), fill=color, width=1)


def _draw_arrow(
    draw,
    x: float,
    y: float,
    dx: float,
    dy: float,
    length: float,
    color: tuple[int, int, int, int],
) -> None:
    norm = float(np.hypot(dx, dy))
    if norm <= 1e-12:
        return
    ux = dx / norm
    uy = dy / norm
    end_x = x + ux * length
    end_y = y + uy * length
    draw.line((x, y, end_x, end_y), fill=color, width=1)
    head = min(3.0, max(1.5, length * 0.35))
    left_x = end_x - ux * head - uy * head * 0.65
    left_y = end_y - uy * head + ux * head * 0.65
    right_x = end_x - ux * head + uy * head * 0.65
    right_y = end_y - uy * head - ux * head * 0.65
    draw.polygon(
        [(end_x, end_y), (left_x, left_y), (right_x, right_y)],
        fill=color,
    )
