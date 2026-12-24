import numpy as np
import cv2
import json
import base64
from typing import Any
from loguru import logger
from pathlib import Path
import os


def _draw_text_with_background(
    image: np.ndarray,
    text: str,
    origin: tuple[int, int],
    *,
    font_scale: float,
    text_color: tuple[int, int, int] = (255, 255, 255),
    background_color: tuple[int, int, int] = (0, 0, 0),
    padding: int = 2,
    thickness: int = 1,
) -> np.ndarray:
    (text_w, text_h), baseline = cv2.getTextSize(
        text,
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        thickness,
    )
    x, y = origin
    top_left = (x - padding, y - text_h - padding)
    bottom_right = (x + text_w + padding, y + baseline + padding)
    cv2.rectangle(image, top_left, bottom_right, background_color, -1)
    cv2.putText(
        image,
        text,
        origin,
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        text_color,
        thickness,
        cv2.LINE_AA,
    )
    return image


def draw_line(
    line: np.ndarray,
    image: np.ndarray,
    color: tuple = (0, 255, 0),
    width: int = 1,
    render_scale: float = 1.0,
) -> np.ndarray:
    """Draw one line as (x1, y1, x2, y2) on a BGR image."""
    arr = np.asarray(line, dtype=np.float32).reshape(-1)
    if arr.size != 4:
        return image
    x1, y1, x2, y2 = arr
    cv2.line(
        image,
        (int(round(x1 * render_scale)), int(round(y1 * render_scale))),
        (int(round(x2 * render_scale)), int(round(y2 * render_scale))),
        color,
        max(1, int(round(width))),
        cv2.LINE_AA,
    )
    return image


def draw_polygon(
    polygon: np.ndarray,
    image: np.ndarray,
    color: tuple = (0, 255, 0),
    thickness: int = 1,
    render_scale: float = 1.0,
) -> np.ndarray:
    scaled_polygon = np.round(
        np.asarray(polygon, dtype=np.float32) * float(render_scale)
    ).astype(np.int32)
    image = cv2.polylines(
        image,
        [scaled_polygon],
        isClosed=True,
        color=color,
        thickness=max(1, int(round(thickness))),
        lineType=cv2.LINE_AA,
    )
    return image


def draw_annotation_info(
    image: np.ndarray,
    coverage_details: list[dict[str, Any]],
    render_scale: float = 1.0,
) -> np.ndarray:
    """Overlay annotation polygons and compact coverage labels on a BGR image."""
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

    for entry in coverage_details:
        polygon = np.asarray(entry.get("polygon"), dtype=np.float32)
        if polygon.ndim != 2 or polygon.shape[1] != 2 or polygon.shape[0] < 2:
            continue

        side_coverages = [
            float(np.clip(value, 0.0, 1.0))
            for value in entry.get("side_coverages", [])
        ]

        draw_polygon(
            polygon,
            image,
            color=(0, 255, 0),
            thickness=2,
            render_scale=render_scale,
        )

        side_count = polygon.shape[0]
        for side_index in range(side_count):
            a = polygon[side_index]
            b = polygon[(side_index + 1) % side_count]
            if side_index >= len(side_coverages):
                continue

            mid_x = int(round((a[0] + b[0]) * 0.5 * render_scale))
            mid_y = int(round((a[1] + b[1]) * 0.5 * render_scale))
            label = f"{side_coverages[side_index]:.2f}"
            _draw_text_with_background(
                image,
                label,
                (mid_x + int(round(4 * render_scale)),
                 mid_y - int(round(4 * render_scale))),
                font_scale=0.22 * render_scale,
                text_color=(255, 255, 255),
                background_color=(0, 0, 0),
                padding=max(1, int(round(render_scale))),
                thickness=1,
            )

        label = str(int(entry.get("track_id", -1)))
        anchor = polygon.mean(axis=0)
        text_scale = 0.22 * render_scale
        text_thickness = 1
        (text_w, text_h), _baseline = cv2.getTextSize(
            label,
            cv2.FONT_HERSHEY_SIMPLEX,
            text_scale,
            text_thickness,
        )
        text_x = int(round(anchor[0] * render_scale - text_w * 0.5))
        text_y = int(round(anchor[1] * render_scale + text_h * 0.5))
        _draw_text_with_background(
            image,
            label,
            (text_x, text_y),
            font_scale=text_scale,
            text_color=(255, 255, 255),
            background_color=(0, 0, 0),
            padding=max(1, int(round(render_scale))),
            thickness=text_thickness,
        )

    return image


def visualize_line_segment_indices(
    image: np.ndarray,
    output_file: Path,
    p1s: np.ndarray,
    p2s: np.ndarray,
    scale: float = 4.0,
) -> None:
    """Draw line segment indices at segment midpoints and save the image."""
    out = cv2.resize(
        image,
        None,
        fx=scale,
        fy=scale,
        interpolation=cv2.INTER_NEAREST,
    )
    if out.ndim == 2:
        out = cv2.cvtColor(out, cv2.COLOR_GRAY2BGR)

    n = min(p1s.shape[0], p2s.shape[0])
    for i in range(n):
        x1 = float(p1s[i, 0])
        y1 = float(p1s[i, 1])
        x2 = float(p2s[i, 0])
        y2 = float(p2s[i, 1])
        mx = int(round((x1 + x2) * 0.5 * scale))
        my = int(round((y1 + y2) * 0.5 * scale))
        cv2.putText(
            out,
            str(i),
            (mx, my),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.35,
            (0, 255, 255),
            1,
            cv2.LINE_AA,
        )

    cv2.imwrite(str(output_file), out)
    logger.debug(f"Saved {os.path.basename(output_file)}")


def visualize_corner_sweep_vectors(
    image: np.ndarray,
    output_file: Path,
    lines: np.ndarray,
    phis: np.ndarray,
    scores: np.ndarray,
    counts: np.ndarray,
    quantization_step: float,
    scale: float = 4.0
) -> None:
    h, w = image.shape[:2]
    n_x = int(round(w / quantization_step))

    image = cv2.resize(
        image,
        None,
        fx=scale,
        fy=scale,
        interpolation=cv2.INTER_NEAREST,
    )
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

    for line in lines:
        line = line * scale
        image = draw_line(line, image, color=(255, 255, 255), width=1)

    max_score = float(np.max(scores))
    n_cells = scores.shape[0]
    top_k = scores.shape[1]

    for cell_idx in range(n_cells):
        yi = cell_idx // n_x
        xi = cell_idx - yi * n_x
        cy = (yi * quantization_step + 0.5 * quantization_step) * scale
        cx = (xi * quantization_step + 0.5 * quantization_step) * scale
        cxi = int(round(cx))
        cyi = int(round(cy))

        local_count = int(counts[cell_idx])
        if local_count <= 0:
            continue
        if local_count > top_k:
            local_count = top_k

        for peak_idx in range(local_count):
            score = float(scores[cell_idx, peak_idx])
            if score <= 0.0:
                continue

            phi = float(phis[cell_idx, peak_idx])
            norm = 0.0 if max_score <= 0.0 else score / max_score
            arrow_len = 10.0 + 10.0 * norm

            ex = int(round(cx + arrow_len * np.cos(phi)))
            ey = int(round(cy + arrow_len * np.sin(phi)))

            cv2.circle(image, (cxi, cyi), 1, (255, 255, 255), -1)
            # cv2.arrowedLine(
            #     image,
            #     (cxi, cyi),
            #     (ex, ey),
            #     (40, 180, 255),
            #     1,
            #     line_type=cv2.LINE_AA,
            #     tipLength=0.3,
            # )

    cv2.imwrite(str(output_file), image)
    logger.debug(
        f"Saved {os.path.basename(output_file)}")


def visualize_corner_pairs_vectors(
    image: np.ndarray,
    output_file: Path,
    lines: np.ndarray,
    quantization_step: float,
    phis: np.ndarray,
    offsets: np.ndarray,
    cell_ids: np.ndarray,
    scores: np.ndarray,
    pair_indicies: np.ndarray,
    scale: float = 4.0
) -> None:
    h, w = image.shape[:2]
    n_x = int(round(w / quantization_step))

    image = cv2.resize(
        image,
        None,
        fx=scale,
        fy=scale,
        interpolation=cv2.INTER_NEAREST,
    )
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

    for line in lines:
        line = line * scale
        image = draw_line(line, image, color=(255, 255, 255), width=1)

    max_score = float(np.max(scores))
    pair_count = pair_indicies.shape[0]

    for pair_idx in range(pair_count):
        phi1_id, phi2_id = pair_indicies[pair_idx]
        cell_idx = int(cell_ids[phi1_id])

        yi = cell_idx // n_x
        xi = cell_idx - yi * n_x
        cy = (yi * quantization_step + 0.5 * quantization_step) * scale
        cx = (xi * quantization_step + 0.5 * quantization_step) * scale
        cxi = int(round(cx))
        cyi = int(round(cy))

        for phi_id in (phi1_id, phi2_id):

            score = float(scores[phi_id])
            if score <= 0.0:
                continue

            phi = float(phis[phi_id])
            norm = 0.0 if max_score <= 0.0 else score / max_score
            arrow_len = 2.0 + 10.0 * norm

            ex = int(round(cx + arrow_len * np.cos(phi)))
            ey = int(round(cy + arrow_len * np.sin(phi)))

            color = (40, 180, 255) if phi_id == phi1_id else (
                0, 120, 255)

            cv2.circle(image, (cxi, cyi), 1, (255, 255, 255), -1)
            cv2.arrowedLine(
                image,
                (cxi, cyi),
                (ex, ey),
                color,
                1,
                line_type=cv2.LINE_AA,
                tipLength=0.3,
            )

    cv2.imwrite(str(output_file), image)
    logger.debug(
        f"Saved {os.path.basename(output_file)}")


def visualize_corner_pair_intervals_hover_html(
    image: np.ndarray,
    output_file: Path,
    lines: np.ndarray,
    direction_centers: np.ndarray,
    direction_phis: np.ndarray,
    uv_u: np.ndarray,
    uv_v: np.ndarray,
    uv_offsets: np.ndarray,
    lr_l: np.ndarray,
    lr_r: np.ndarray,
    lr_offsets: np.ndarray,
    quantization_step: float,
    band_half_width: float,
    min_side_length: float,
    max_side_length: float,
    edges_i: np.ndarray | None = None,
    edges_j: np.ndarray | None = None,
    edge_coverages: np.ndarray | None = None,
    *,
    hover_radius_px: float | None = None,
    scale: float = 5.0,
) -> None:
    """Save a self-contained HTML hover viewer for UV/LR intervals around direction centers.

    Works for one direction per center (cluster outputs) and multiple directions per center.
    """
    if direction_centers.ndim != 2 or direction_centers.shape[1] < 2:
        raise ValueError("direction_centers must have shape (N,2)")
    if direction_phis.ndim != 1:
        raise ValueError("direction_phis must have shape (N,)")
    if direction_centers.shape[0] != direction_phis.shape[0]:
        raise ValueError(
            "direction_centers and direction_phis must have the same first dimension")

    base = cv2.resize(
        image,
        None,
        fx=scale,
        fy=scale,
        interpolation=cv2.INTER_NEAREST,
    )
    if base.ndim == 2:
        base = cv2.cvtColor(base, cv2.COLOR_GRAY2BGR)

    for line in lines:
        line = line * scale
        base = draw_line(line, base, color=(255, 255, 255), width=1)

    if direction_phis.size == 0:
        cv2.imwrite(str(output_file.with_suffix(".png")), base)
        return

    vis_edges = edges_i is not None and edges_j is not None and edge_coverages is not None

    arrow_len = max(8.0, 3.0 * scale)
    for i in range(direction_phis.shape[0]):
        cx = float(direction_centers[i, 0]) * scale
        cy = float(direction_centers[i, 1]) * scale
        phi = float(direction_phis[i])
        ex = int(round(cx + arrow_len * np.cos(phi)))
        ey = int(round(cy + arrow_len * np.sin(phi)))

        cxi = int(round(cx))
        cyi = int(round(cy))
        cv2.circle(base, (cxi, cyi), 2, (255, 255, 255), -1)
        cv2.arrowedLine(
            base,
            (cxi, cyi),
            (ex, ey),
            (40, 180, 255),
            1,
            line_type=cv2.LINE_AA,
            tipLength=0.25,
        )

    ok, png_buf = cv2.imencode(".png", base)
    if not ok:
        raise RuntimeError(
            "Failed to encode visualization image for HTML export")
    png_b64 = base64.b64encode(png_buf.tobytes()).decode("ascii")

    centers = []
    center_to_dirs: list[list[int]] = []

    if vis_edges:
        # We step by 2 to process one cluster at a time (since direction_centers has 2N elements).
        N = direction_centers.shape[0] // 2
        for cluster_id in range(N):
            cx = float(direction_centers[2 * cluster_id, 0])
            cy = float(direction_centers[2 * cluster_id, 1])
            centers.append({"x": cx, "y": cy})
            center_to_dirs.append([2 * cluster_id, 2 * cluster_id + 1])
    else:
        # Group by unique center positions (for cell-based pairs)
        center_map = {}
        for i in range(direction_centers.shape[0]):
            cx = float(direction_centers[i, 0])
            cy = float(direction_centers[i, 1])
            key = (round(cx, 3), round(cy, 3))
            if key not in center_map:
                center_map[key] = len(centers)
                centers.append({"x": cx, "y": cy})
                center_to_dirs.append([])
            center_to_dirs[center_map[key]].append(i)

    # Build adjacency mapping including coverages
    if vis_edges:
        center_neighbors = [[] for _ in range(len(centers))]
        for u, v, cov in zip(edges_i, edges_j, edge_coverages):
            if u != v:
                cov_pct = int(round(cov * 100))
                # Store neighbor ID and the coverage percentage
                center_neighbors[u].append({"id": int(v), "cov": cov_pct})
                center_neighbors[v].append({"id": int(u), "cov": cov_pct})

    for i in range(len(centers)):
        centers[i]["dirs"] = center_to_dirs[i]
        if vis_edges:
            centers[i]["neighbors"] = center_neighbors[i]

    directions = []
    for i in range(direction_phis.shape[0]):
        ua = int(uv_offsets[i])
        ub = int(uv_offsets[i + 1])
        la = int(lr_offsets[i])
        lb = int(lr_offsets[i + 1])
        directions.append({
            "phi": float(direction_phis[i]),
            "uv": [[float(uv_u[k]), float(uv_v[k])] for k in range(ua, ub)],
            "lr": [[float(lr_l[k]), float(lr_r[k])] for k in range(la, lb)],
        })

    payload = {
        "width": int(base.shape[1]),
        "height": int(base.shape[0]),
        "quantizationStep": float(quantization_step),
        "bandHalfWidth": float(band_half_width),
        "minSideLength": float(min_side_length),
        "maxSideLength": float(max_side_length),
        "hoverRadiusPx": float((hover_radius_px if hover_radius_px is not None else max(4.0, 0.45 * quantization_step)) * scale),
        "scale": float(scale),
        "arrowLen": float(arrow_len),
        "centers": centers,
        "directions": directions,
        "imagePngBase64": png_b64,
    }

    html = f"""<!doctype html>
<html>
<head>
    <meta charset=\"utf-8\" />
    <title>Direction Intervals Hover</title>
    <style>
        body {{ margin: 0; background: #0f1115; color: #e7eaf0; font-family: ui-sans-serif, system-ui, -apple-system, Segoe UI, sans-serif; }}
        .wrap {{ display: grid; grid-template-rows: auto 1fr; height: 100vh; }}
        .top {{ padding: 10px 14px; border-bottom: 1px solid #222831; font-size: 13px; }}
        .view {{ overflow: auto; display: grid; place-items: start center; padding: 10px; }}
        canvas {{ border: 1px solid #2a2f3a; image-rendering: pixelated; background: #000; }}
    </style>
</head>
<body>
    <div class=\"wrap\">
        <div id=\"info\" class=\"top\">Hover near a center to inspect intervals.</div>
        <div class=\"view\"><canvas id=\"c\"></canvas></div>
    </div>
    <script>
        const data = {json.dumps(payload)};
        const canvas = document.getElementById('c');
        const ctx = canvas.getContext('2d');
        canvas.width = data.width;
        canvas.height = data.height;

        const img = new Image();
        img.src = 'data:image/png;base64,' + data.imagePngBase64;

        function drawLine(x1, y1, x2, y2, color, width) {{
            ctx.strokeStyle = color;
            ctx.lineWidth = width;
            ctx.beginPath();
            ctx.moveTo(x1, y1);
            ctx.lineTo(x2, y2);
            ctx.stroke();
        }}
        
        function drawCenterNode(center, color, radius, arrowWidth) {{
            const cx = center.x * data.scale;
            const cy = center.y * data.scale;

            ctx.fillStyle = color;
            ctx.beginPath();
            ctx.arc(cx, cy, radius, 0, 2 * Math.PI);
            ctx.fill();

            const dirIdxs = center.dirs || [];
            for (const dIdx of dirIdxs) {{
                const d = data.directions[dIdx];
                const ex = cx + data.arrowLen * Math.cos(d.phi);
                const ey = cy + data.arrowLen * Math.sin(d.phi);
                drawLine(cx, cy, ex, ey, color, arrowWidth);
                
                const headLen = data.arrowLen * 0.25;
                const angle1 = d.phi + Math.PI - Math.PI / 6;
                const angle2 = d.phi + Math.PI + Math.PI / 6;
                drawLine(ex, ey, ex + headLen * Math.cos(angle1), ey + headLen * Math.sin(angle1), color, arrowWidth);
                drawLine(ex, ey, ex + headLen * Math.cos(angle2), ey + headLen * Math.sin(angle2), color, arrowWidth);
            }}
        }}

        function drawCenter(center, centerIdx, reset) {{
            if (reset) {{
                ctx.drawImage(img, 0, 0);
            }}
            const cx = center.x * data.scale;
            const cy = center.y * data.scale;

            const dirIdxs = center.dirs || [];
            
            for (const dIdx of dirIdxs) {{
                const d = data.directions[dIdx];
                const ux = Math.cos(d.phi);
                const uy = Math.sin(d.phi);
                const nx = -uy;
                const ny = ux;
                const offX = data.bandHalfWidth * data.scale * nx;
                const offY = data.bandHalfWidth * data.scale * ny;

                for (const t of [data.minSideLength, data.maxSideLength]) {{
                    const bx = cx + t * ux * data.scale;
                    const by = cy + t * uy * data.scale;
                    drawLine(bx - offX, by - offY, bx + offX, by + offY, 'rgb(0,220,220)', 1);
                }}

                for (const seg of d.lr) {{
                    const xA = cx + seg[0] * ux * data.scale;
                    const yA = cy + seg[0] * uy * data.scale; 
                    const xB = cx + seg[1] * ux * data.scale;
                    const yB = cy + seg[1] * uy * data.scale;
                    drawLine(xA + offX, yA + offY, xB + offX, yB + offY, 'rgb(180,180,180)', 1);
                    drawLine(xA - offX, yA - offY, xB - offX, yB - offY, 'rgb(180,180,180)', 1);
                    drawLine(xA, yA, xB, yB, 'rgb(0,0,255)', 5);
                }}

                for (const seg of d.uv) {{
                    const xA = cx + seg[0] * ux * data.scale;
                    const yA = cy + seg[0] * uy * data.scale;
                    const xB = cx + seg[1] * ux * data.scale;
                    const yB = cy + seg[1] * uy * data.scale;
                    drawLine(xA + offX, yA + offY, xB + offX, yB + offY, 'rgb(180,180,180)', 1);
                    drawLine(xA - offX, yA - offY, xB - offX, yB - offY, 'rgb(180,180,180)', 1);
                    drawLine(xA, yA, xB, yB, 'rgb(0,255,0)', 2);
                }}
            }}
            const neighbors = center.neighbors || [];
            for (const n of neighbors) {{
                const neighborNode = data.centers[n.id];
                drawCenterNode(neighborNode, '#ff3366', 4, 2);
                
                // Draw Coverage Percentage Text
                const nCx = neighborNode.x * data.scale;
                const nCy = neighborNode.y * data.scale;
                const covStr = n.cov + '%';
                
                ctx.font = 'bold 12px monospace';
                ctx.strokeStyle = '#000000'; // Black outline for readability
                ctx.lineWidth = 3;
                ctx.strokeText(covStr, nCx + 8, nCy - 4);
                ctx.fillStyle = '#ff3366';
                ctx.fillText(covStr, nCx + 8, nCy - 4);
            }}

            drawCenterNode(center, '#ffffff', 5, 2);

            ctx.strokeStyle = 'rgba(255,255,255,0.4)';
            ctx.lineWidth = 1;
            ctx.beginPath();
            ctx.arc(cx, cy, data.hoverRadiusPx, 0, 2 * Math.PI);
            ctx.stroke();

            document.getElementById('info').textContent =
                'center #' + centerIdx + ' = (' + center.x.toFixed(2) + ', ' + center.y.toFixed(2) + ') dirs=' + dirIdxs.length + ' connected=' + neighbors.length;
        }}

        function centersWithinRadius(x, y) {{
            const within = [];
            const maxDistSq = data.hoverRadiusPx * data.hoverRadiusPx;
            for (let i = 0; i < data.centers.length; i++) {{
                const c = data.centers[i];
                const cx = c.x * data.scale;
                const cy = c.y * data.scale;
                const dx = x - cx;
                const dy = y - cy;
                const d2 = dx * dx + dy * dy;
                if (d2 <= maxDistSq) {{
                    within.push(i);
                }}
            }}
            return within;
        }}

        img.onload = () => {{
            ctx.drawImage(img, 0, 0);
        }};

        canvas.addEventListener('mousemove', (ev) => {{
            const rect = canvas.getBoundingClientRect();
            const x = ev.clientX - rect.left;
            const y = ev.clientY - rect.top;
            const centerIdxs = centersWithinRadius(x, y);
            if (centerIdxs.length > 0) {{
                ctx.drawImage(img, 0, 0);
                for (const idx of centerIdxs) {{
                    drawCenter(data.centers[idx], idx, false);
                }}
                document.getElementById('info').textContent =
                    'centers in radius: ' + centerIdxs.length + ' [' + centerIdxs.join(', ') + ']';
            }} else {{
                ctx.drawImage(img, 0, 0);
                document.getElementById('info').textContent = 'Hover near a center to inspect intervals.';
            }}
        }});
    </script>
</body>
</html>
"""

    output_file.parent.mkdir(parents=True, exist_ok=True)
    output_file.write_text(html, encoding="utf-8")
    logger.debug(f"Saved {os.path.basename(output_file)}")


def visualize_corner_pair_axis_heatmaps(
    image: np.ndarray,
    output_file: Path,
    quantization_step: float,
    phis: np.ndarray,
    scores: np.ndarray,
    cell_ids: np.ndarray,
    pair_indicies: np.ndarray,
    scale: float = 4.0,
) -> None:
    """Save one concatenated image with x-like and y-like pair-peak heatmaps.

    Left panel accumulates scores of pair peaks closer to x-axis.
    Right panel accumulates scores of pair peaks closer to y-axis.
    """
    h, w = image.shape[:2]
    n_x = int(round(w / quantization_step))
    n_y = int(round(h / quantization_step))

    base = cv2.resize(
        image,
        None,
        fx=scale,
        fy=scale,
        interpolation=cv2.INTER_NEAREST,
    )
    if base.ndim == 2:
        base = cv2.cvtColor(base, cv2.COLOR_GRAY2BGR)

    n_cells = n_x * n_y
    x_scores = np.zeros(n_cells, dtype=np.float32)
    y_scores = np.zeros(n_cells, dtype=np.float32)
    sum_scores = np.zeros(n_cells, dtype=np.float32)

    pair_count = pair_indicies.shape[0]
    for pair_idx in range(pair_count):
        phi1_id, phi2_id = pair_indicies[pair_idx]
        cell_idx = cell_ids[phi1_id]

        pair_score = 0.0
        for phi_id in (phi1_id, phi2_id):
            score = float(scores[phi_id])
            if score <= 0.0:
                continue

            phi = float(phis[phi_id])
            dist_x, dist_y = _axis_distances(phi)
            if dist_x <= dist_y:
                if score > x_scores[cell_idx]:
                    x_scores[cell_idx] = score
            else:
                if score > y_scores[cell_idx]:
                    y_scores[cell_idx] = score
            pair_score += score

        if pair_score > sum_scores[cell_idx]:
            sum_scores[cell_idx] = pair_score

    x_grid = x_scores.reshape(n_y, n_x)
    y_grid = y_scores.reshape(n_y, n_x)
    sum_grid = sum_scores.reshape(n_y, n_x)

    x_max = float(np.max(x_grid))
    y_max = float(np.max(y_grid))
    sum_max = float(np.max(sum_grid))
    if x_max > 0.0:
        x_grid = x_grid / x_max
    if y_max > 0.0:
        y_grid = y_grid / y_max
    if sum_max > 0.0:
        sum_grid = sum_grid / sum_max

    x_heat = cv2.resize(x_grid, (base.shape[1], base.shape[0]),
                        interpolation=cv2.INTER_NEAREST)
    y_heat = cv2.resize(y_grid, (base.shape[1], base.shape[0]),
                        interpolation=cv2.INTER_NEAREST)
    sum_heat = cv2.resize(sum_grid, (base.shape[1], base.shape[0]),
                          interpolation=cv2.INTER_NEAREST)

    left_panel = _render_heatmap_panel(base, x_heat, "x-axis-like peaks")
    right_panel = _render_heatmap_panel(base, y_heat, "y-axis-like peaks")

    combined = np.concatenate([left_panel, right_panel], axis=1)
    cv2.imwrite(str(output_file).replace(".png", "_axis.png"), combined)
    sum_panel = _render_heatmap_panel(base, sum_heat, "Sum of pair scores")
    cv2.imwrite(str(output_file).replace(".png", "_sum.png"), sum_panel)

    logger.debug(
        f"Saved {os.path.basename(output_file)}")


def _circular_mean_angle(angles: np.ndarray) -> float:
    if angles.size == 0:
        return 0.0
    s = float(np.sum(np.sin(angles)))
    c = float(np.sum(np.cos(angles)))
    if s == 0.0 and c == 0.0:
        return float(angles[0])
    return float(np.arctan2(s, c))


def _cluster_color(cluster_id: int) -> tuple[int, int, int]:
    """Return a deterministic bright BGR color for a cluster id."""
    hue = int((cluster_id * 29) % 180)
    hsv = np.array([[[hue, 220, 255]]], dtype=np.uint8)
    bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0]
    return int(bgr[0]), int(bgr[1]), int(bgr[2])


def _darken_color(color: tuple[int, int, int], factor: float = 0.45) -> tuple[int, int, int]:
    return (
        int(np.clip(round(color[0] * factor), 0, 255)),
        int(np.clip(round(color[1] * factor), 0, 255)),
        int(np.clip(round(color[2] * factor), 0, 255)),
    )


def _circular_angle_distance(a: float, b: float) -> float:
    diff = abs(float(a) - float(b))
    if diff > np.pi:
        diff = 2.0 * np.pi - diff
    return diff


def _axis_distances(phi: float) -> tuple[float, float]:
    """Return angular distances to x-axis and y-axis in radians."""
    phi_mod = float(np.mod(phi, np.pi))
    dist_x = min(phi_mod, np.pi - phi_mod)
    dist_y = abs(phi_mod - 0.5 * np.pi)
    return dist_x, dist_y


def _render_heatmap_panel(base: np.ndarray, heat: np.ndarray, title: str) -> np.ndarray:
    """Render a colored heatmap overlay panel with a title."""
    heat_u8 = np.clip(np.round(255.0 * heat), 0, 255).astype(np.uint8)
    heat_color = cv2.applyColorMap(heat_u8, cv2.COLORMAP_TURBO)

    alpha = (0.15 + 0.75 * heat.astype(np.float32))[..., np.newaxis]
    panel = (base.astype(np.float32) * (1.0 - alpha) +
             heat_color.astype(np.float32) * alpha).astype(np.uint8)
    cv2.putText(
        panel,
        title,
        (10, 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    return panel


def visualize_corner_pair_clusters(
    image: np.ndarray,
    output_dir: Path,
    lines: np.ndarray,
    pair_cell_indices: np.ndarray,
    active_labels: np.ndarray,
    cluster_centers: np.ndarray,
    cluster_dirs: np.ndarray,
    pair_phis: np.ndarray | None,
    pair_direction_scores: np.ndarray | None,
    quantization_step: float,
    scale: float = 4.0,
) -> None:
    """Save active-corner-pair cluster visualizations (Optimized)."""
    h, w = image.shape[:2]
    n_x = int(round(w / quantization_step))
    n_y = int(round(h / quantization_step))

    image = cv2.resize(
        image,
        None,
        fx=scale,
        fy=scale,
        interpolation=cv2.INTER_NEAREST,
    )
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

    output_dir.mkdir(parents=True, exist_ok=True)
    base = image.copy()

    for line in lines:
        line = line * scale
        base = draw_line(line, base, color=(255, 255, 255), width=1)

    if n_x <= 0 or pair_cell_indices.size == 0 or active_labels.size == 0:
        base_file = output_dir / "corner_pair_clusters_combined.png"
        cv2.imwrite(str(base_file), base)
        return

    pair_cell_indices = np.asarray(pair_cell_indices, dtype=np.int32)
    active_labels = np.asarray(active_labels, dtype=np.int32)
    n_pairs = int(min(pair_cell_indices.shape[0], active_labels.shape[0]))

    if n_pairs <= 0:
        cv2.imwrite(str(output_dir / "corner_pair_clusters_combined.png"), base)
        return

    # 1. OPTIMIZATION: Vectorized Center Calculation
    cells = pair_cell_indices[:n_pairs]
    yi_arr = cells // n_x
    xi_arr = cells - yi_arr * n_x

    centers = np.empty((n_pairs, 2), dtype=np.int32)
    centers[:, 0] = np.round(
        (xi_arr + 0.5) * quantization_step * scale).astype(np.int32)
    centers[:, 1] = np.round(
        (yi_arr + 0.5) * quantization_step * scale).astype(np.int32)

    valid_labels = sorted(
        int(label) for label in np.unique(active_labels[:n_pairs]) if int(label) >= 0
    )
    if not valid_labels:
        cv2.imwrite(str(output_dir / "corner_pair_clusters_combined.png"), base)
        return

    base_arrow_len = max(10.0, 2.0 * quantization_step * scale)
    extra_arrow_len = max(10.0, 2.5 * quantization_step * scale)

    pair_phis_arr = np.asarray(
        pair_phis, dtype=np.float32) if pair_phis is not None else None

    pair_dir_scores_arr = None
    max_dir_score = 0.0
    if pair_direction_scores is not None:
        pair_dir_scores_arr = np.asarray(
            pair_direction_scores, dtype=np.float32)
        if pair_dir_scores_arr.ndim >= 2 and pair_dir_scores_arr.shape[1] >= 2:
            max_dir_score = float(np.max(pair_dir_scores_arr[:n_pairs, :2]))

    # --- Color Helpers ---
    def _muted_color(color: tuple[int, int, int]) -> tuple[int, int, int]:
        hsv = cv2.cvtColor(
            np.array([[color]], dtype=np.uint8), cv2.COLOR_BGR2HSV)[0, 0]
        hsv[1] = np.uint8(max(25, int(round(float(hsv[1]) * 0.50))))
        hsv[2] = np.uint8(max(55, int(round(float(hsv[2]) * 0.70))))
        out = cv2.cvtColor(
            np.array([[hsv]], dtype=np.uint8), cv2.COLOR_HSV2BGR)[0, 0]
        return int(out[0]), int(out[1]), int(out[2])

    def _vivid_arrow_color(color: tuple[int, int, int]) -> tuple[int, int, int]:
        hsv = cv2.cvtColor(
            np.array([[color]], dtype=np.uint8), cv2.COLOR_BGR2HSV)[0, 0]
        hsv[1], hsv[2] = 255, 255
        out = cv2.cvtColor(
            np.array([[hsv]], dtype=np.uint8), cv2.COLOR_HSV2BGR)[0, 0]
        return int(out[0]), int(out[1]), int(out[2])

    # 2. OPTIMIZATION: Prepare Single-Pass Small Heatmap Overlays
    small_color_overlay = np.zeros((n_y, n_x, 3), dtype=np.uint8)
    small_alpha_mask = np.zeros((n_y, n_x, 1), dtype=np.float32)

    has_cluster_dirs = (cluster_dirs.ndim == 2 and cluster_dirs.shape[1] >= 2)
    has_pair_phis = (pair_phis_arr is not None and pair_phis_arr.ndim >= 2
                     and pair_phis_arr.shape[1] >= 2 and pair_phis_arr.shape[0] >= n_pairs)

    arrows_to_draw = []

    for cluster_id in valid_labels:
        cluster_indices = np.flatnonzero(active_labels[:n_pairs] == cluster_id)
        if cluster_indices.size == 0:
            continue

        # NOTE: Assumes _cluster_color(cluster_id) exists in your outer scope
        base_color = _cluster_color(cluster_id)
        muted_c = _muted_color(base_color)
        arrow_c = _vivid_arrow_color(base_color)

        # Batch fill the heatmap for this cluster
        cluster_cells = np.unique(pair_cell_indices[cluster_indices])
        yi = cluster_cells // n_x
        xi = cluster_cells - yi * n_x
        valid_mask = (yi >= 0) & (yi < n_y) & (xi >= 0) & (xi < n_x)

        small_color_overlay[yi[valid_mask], xi[valid_mask]] = muted_c
        small_alpha_mask[yi[valid_mask], xi[valid_mask]] = 0.22

        # Center logic
        if has_cluster_dirs and 0 <= cluster_id < cluster_centers.shape[0]:
            cx = float(cluster_centers[cluster_id, 0]) * scale
            cy = float(cluster_centers[cluster_id, 1]) * scale
            if np.isfinite(cx) and np.isfinite(cy):
                cxi, cyi = int(round(cx)), int(round(cy))
            else:
                mean_xy = np.mean(centers[cluster_indices], axis=0)
                cxi, cyi = int(round(mean_xy[0])), int(round(mean_xy[1]))
        else:
            mean_xy = np.mean(centers[cluster_indices], axis=0)
            cxi, cyi = int(round(mean_xy[0])), int(round(mean_xy[1]))

        # 3. OPTIMIZATION: Vectorized Direction Means
        mean0, mean1 = 0.0, 0.0
        if pair_dir_scores_arr is not None and pair_dir_scores_arr.ndim >= 2:
            s0 = pair_dir_scores_arr[cluster_indices, 0]
            s1 = pair_dir_scores_arr[cluster_indices, 1]

            if has_cluster_dirs and has_pair_phis and 0 <= cluster_id < cluster_dirs.shape[0]:
                ref0, ref1 = cluster_dirs[cluster_id,
                                          0], cluster_dirs[cluster_id, 1]
                p0 = pair_phis_arr[cluster_indices, 0]
                p1 = pair_phis_arr[cluster_indices, 1]

                # Vectorized circular distance inline
                def circ_dist(a, b): return np.abs(
                    (a - b + np.pi) % (2 * np.pi) - np.pi)

                keep_dist = np.maximum(
                    circ_dist(p0, ref0), circ_dist(p1, ref1))
                swap_dist = np.maximum(
                    circ_dist(p0, ref1), circ_dist(p1, ref0))

                swap_mask = swap_dist < keep_dist
                s0_final = np.where(swap_mask, s1, s0)
                s1_final = np.where(swap_mask, s0, s1)
            else:
                s0_final, s1_final = s0, s1

            mean0 = float(np.mean(np.maximum(0.0, s0_final)))
            mean1 = float(np.mean(np.maximum(0.0, s1_final)))

        # Store arrow data to draw after the background blend
        arrows_to_draw.append((cluster_id, cxi, cyi, arrow_c, mean0, mean1))

    # --- EXECUTE SINGLE-PASS ALPHA BLEND ---
    target_w = int(round(n_x * quantization_step * scale))
    target_h = int(round(n_y * quantization_step * scale))

    large_overlay_scaled = cv2.resize(
        small_color_overlay, (target_w, target_h), interpolation=cv2.INTER_NEAREST)
    large_alpha_scaled = cv2.resize(
        small_alpha_mask, (target_w, target_h), interpolation=cv2.INTER_NEAREST)

    if large_alpha_scaled.ndim == 2:
        large_alpha_scaled = large_alpha_scaled[..., np.newaxis]

    large_overlay = np.zeros_like(base)
    large_alpha = np.zeros((base.shape[0], base.shape[1], 1), dtype=np.float32)

    ch = min(base.shape[0], target_h)
    cw = min(base.shape[1], target_w)

    large_overlay[:ch, :cw] = large_overlay_scaled[:ch, :cw]
    large_alpha[:ch, :cw] = large_alpha_scaled[:ch, :cw]

    combined = (base.astype(np.float32) * (1.0 - large_alpha) +
                large_overlay.astype(np.float32) * large_alpha).astype(np.uint8)

    # --- Draw Arrows on top of the blended image ---
    for (cluster_id, cxi, cyi, arrow_c, mean0, mean1) in arrows_to_draw:
        cv2.circle(combined, (cxi, cyi), 1, (245, 245, 245), -1)

        norm0 = np.clip(mean0 / max_dir_score, 0.0,
                        1.0) if max_dir_score > 0 else 0.75
        norm1 = np.clip(mean1 / max_dir_score, 0.0,
                        1.0) if max_dir_score > 0 else 0.75

        if has_cluster_dirs and 0 <= cluster_id < cluster_dirs.shape[0]:
            phi0 = float(cluster_dirs[cluster_id, 0])
            phi1 = float(cluster_dirs[cluster_id, 1])
            len0 = base_arrow_len + extra_arrow_len * float(norm0)
            len1 = base_arrow_len + extra_arrow_len * float(norm1)

            ex0 = int(round(cxi + len0 * np.cos(phi0)))
            ey0 = int(round(cyi + len0 * np.sin(phi0)))
            ex1 = int(round(cxi + len1 * np.cos(phi1)))
            ey1 = int(round(cyi + len1 * np.sin(phi1)))

            cv2.arrowedLine(combined, (cxi, cyi), (ex0, ey0),
                            arrow_c, 1, line_type=cv2.LINE_AA, tipLength=0.35)
            cv2.arrowedLine(combined, (cxi, cyi), (ex1, ey1),
                            arrow_c, 1, line_type=cv2.LINE_AA, tipLength=0.35)

    combined_file = output_dir / "corner_pair_clusters_combined.png"
    cv2.imwrite(str(combined_file), combined)

    # clusters_dir = output_dir / "clusters"
    # clusters_dir.mkdir(parents=True, exist_ok=True)

    # for cluster_id in valid_labels:
    #     cluster_indices = np.flatnonzero(active_labels[:n_pairs] == cluster_id)
    #     if cluster_indices.size == 0:
    #         continue

    #     cluster_img = base.copy()
    #     base_color = _cluster_color(cluster_id)
    #     color = _muted_color(base_color)
    #     arrow_color = _vivid_arrow_color(base_color)

    #     cluster_cells = np.unique(pair_cell_indices[cluster_indices])
    #     cluster_img = _render_cluster_pixel_overlay(
    #         cluster_img,
    #         cluster_cells,
    #         color,
    #         alpha_strength=0.30,
    #     )

    #     cxi, cyi = _cluster_center_px(cluster_id, cluster_indices)
    #     cv2.circle(cluster_img, (cxi, cyi), 3, (245, 245, 245), -1)

    #     mean0, mean1 = _cluster_direction_means(cluster_id, cluster_indices)
    #     if max_dir_score > 0.0:
    #         norm0 = np.clip(mean0 / max_dir_score, 0.0, 1.0)
    #         norm1 = np.clip(mean1 / max_dir_score, 0.0, 1.0)
    #     else:
    #         norm0 = 0.75
    #         norm1 = 0.75

    #     if (
    #         cluster_dirs.ndim == 2
    #         and cluster_dirs.shape[1] >= 2
    #         and 0 <= cluster_id < cluster_dirs.shape[0]
    #     ):
    #         phi0 = float(cluster_dirs[cluster_id, 0])
    #         phi1 = float(cluster_dirs[cluster_id, 1])
    #         len0 = base_arrow_len + extra_arrow_len * float(norm0)
    #         len1 = base_arrow_len + extra_arrow_len * float(norm1)
    #         ex0 = int(round(cxi + len0 * np.cos(phi0)))
    #         ey0 = int(round(cyi + len0 * np.sin(phi0)))
    #         ex1 = int(round(cxi + len1 * np.cos(phi1)))
    #         ey1 = int(round(cyi + len1 * np.sin(phi1)))

    #         cv2.arrowedLine(
    #             cluster_img,
    #             (cxi, cyi),
    #             (ex0, ey0),
    #             arrow_color,
    #             1,
    #             line_type=cv2.LINE_AA,
    #             tipLength=0.35,
    #         )
    #         cv2.arrowedLine(
    #             cluster_img,
    #             (cxi, cyi),
    #             (ex1, ey1),
    #             arrow_color,
    #             1,
    #             line_type=cv2.LINE_AA,
    #             tipLength=0.35,
    #         )

    #     cv2.putText(
    #         cluster_img,
    #         f"C{cluster_id}",
    #         (cxi + 3, cyi - 3),
    #         cv2.FONT_HERSHEY_SIMPLEX,
    #         0.35,
    #         (230, 230, 230),
    #         1,
    #         cv2.LINE_AA,
    #     )

    #     cluster_file = clusters_dir / f"cluster_{cluster_id:03d}.png"
    #     cv2.imwrite(str(cluster_file), cluster_img)


def visualize_cluster_edge_connections(
    image: np.ndarray,
    output_file: Path,
    cluster_centers: np.ndarray,
    cluster_dirs: np.ndarray,
    edges_i: np.ndarray,
    edges_j: np.ndarray,
    edge_coverages: np.ndarray | None = None,
    scale: float = 4.0,
) -> None:
    """Render cluster centers, their direction vectors, and extracted edge links."""
    base = cv2.resize(
        image,
        None,
        fx=scale,
        fy=scale,
        interpolation=cv2.INTER_NEAREST,
    )
    if base.ndim == 2:
        base = cv2.cvtColor(base, cv2.COLOR_GRAY2BGR)

    centers = np.asarray(cluster_centers, dtype=np.float32)
    dirs = np.asarray(cluster_dirs, dtype=np.float32)
    edge_i = np.asarray(edges_i, dtype=np.int32).reshape(-1)
    edge_j = np.asarray(edges_j, dtype=np.int32).reshape(-1)
    coverages = None if edge_coverages is None else np.asarray(
        edge_coverages, dtype=np.float32).reshape(-1)

    n_clusters = 0
    if centers.ndim == 2 and centers.shape[1] >= 2 and dirs.ndim == 2 and dirs.shape[1] >= 2:
        n_clusters = int(min(centers.shape[0], dirs.shape[0]))

    if n_clusters <= 0:
        cv2.imwrite(str(output_file), base)
        logger.debug(f"Saved {os.path.basename(output_file)}")
        return

    canvas = base.copy()

    for edge_idx in range(min(edge_i.size, edge_j.size)):
        i = int(edge_i[edge_idx])
        j = int(edge_j[edge_idx])
        if i < 0 or j < 0 or i >= n_clusters or j >= n_clusters:
            continue

        x1 = int(round(float(centers[i, 0]) * scale))
        y1 = int(round(float(centers[i, 1]) * scale))
        x2 = int(round(float(centers[j, 0]) * scale))
        y2 = int(round(float(centers[j, 1]) * scale))

        if coverages is not None and edge_idx < coverages.size:
            c = float(np.clip(coverages[edge_idx], 0.0, 1.0))
            edge_color = (
                int(round(20 + 30 * (1.0 - c))),
                int(round(120 + 120 * c)),
                int(round(220 - 60 * c)),
            )
            thickness = 1 if c < 0.6 else 2
        else:
            edge_color = (80, 200, 255)
            thickness = 1

        cv2.line(
            canvas,
            (x1, y1),
            (x2, y2),
            edge_color,
            thickness,
            cv2.LINE_AA,
        )

    arrow_len = max(10.0, 18.0 * scale / 4.0)
    for cluster_id in range(n_clusters):
        cx = int(round(float(centers[cluster_id, 0]) * scale))
        cy = int(round(float(centers[cluster_id, 1]) * scale))
        base_color = _cluster_color(cluster_id)
        arrow_color = (
            int(np.clip(base_color[0] + 30, 0, 255)),
            int(np.clip(base_color[1] + 30, 0, 255)),
            int(np.clip(base_color[2] + 30, 0, 255)),
        )

        cv2.circle(canvas, (cx, cy), 3, (245, 245, 245), -1)

        for dir_idx in range(2):
            phi = float(dirs[cluster_id, dir_idx])
            ex = int(round(cx + arrow_len * np.cos(phi)))
            ey = int(round(cy + arrow_len * np.sin(phi)))
            cv2.arrowedLine(
                canvas,
                (cx, cy),
                (ex, ey),
                arrow_color,
                1,
                line_type=cv2.LINE_AA,
                tipLength=0.35,
            )

    output_file.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_file), canvas)
    logger.debug(f"Saved {os.path.basename(output_file)}")
