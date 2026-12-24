from __future__ import annotations

import base64
import io
import math

import numpy as np

from .theta_score_geometry import rho_t_to_xy, theta_bin_center


def save_theta_score_rectangle_overlays(
    output_dir: str,
    debug_image: np.ndarray | None,
    expanded_records: np.ndarray,
    theta_offsets: np.ndarray,
    combined_rectangles: np.ndarray,
    theta_count: int,
    theta_bin_size: float,
) -> None:
    from pathlib import Path

    from PIL import Image, ImageDraw

    output_path = Path(output_dir)
    if output_path.suffix.lower() == ".png":
        output_path = output_path.with_suffix("")
    output_path.mkdir(parents=True, exist_ok=True)

    background = debug_background_image(debug_image)
    width, height = background.size
    by_theta = expanded_records_to_debug_by_theta(
        expanded_records, theta_offsets)
    for theta_idx in range(theta_count):
        theta = theta_bin_center(theta_idx, theta_bin_size)
        image = background.copy().convert("RGBA")
        overlay = Image.new("RGBA", (width, height), (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)

        rows = combined_rectangles[combined_rectangles[:, 0] == theta_idx]
        for _, rho_start, rho_end, t_start, t_end in rows:
            polygon = [
                rho_t_to_xy(rho_start, t_start, theta),
                rho_t_to_xy(rho_start, t_end, theta),
                rho_t_to_xy(rho_end, t_end, theta),
                rho_t_to_xy(rho_end, t_start, theta),
            ]
            draw.polygon(
                polygon,
                fill=(76, 120, 168, 58),
                outline=(25, 45, 70, 170),
            )

        for record in by_theta[theta_idx]:
            _, _, _, _, quality, rho1, t1, rho2, t2 = record
            strength = int(80 + 175 * max(0.0, min(1.0, quality)))
            draw.line(
                [rho_t_to_xy(rho1, t1, theta), rho_t_to_xy(rho2, t2, theta)],
                fill=(230, strength, 40, 230),
                width=2,
            )

        image = Image.alpha_composite(image, overlay).convert("RGB")
        image.save(output_path / f"theta_{theta_idx:03d}.png")


def expanded_records_to_debug_by_theta(
    expanded_records: np.ndarray,
    theta_offsets: np.ndarray,
) -> list[list[tuple[float, float, float, float, float, float, float, float, float]]]:
    by_theta = []
    for theta_idx in range(theta_offsets.shape[0] - 1):
        start = int(theta_offsets[theta_idx])
        end = int(theta_offsets[theta_idx + 1])
        by_theta.append([
            tuple(float(value) for value in expanded_records[row_idx])
            for row_idx in range(start, end)
        ])
    return by_theta


def debug_background_image(debug_image: np.ndarray | None):
    from PIL import Image

    if debug_image is None:
        return Image.new("RGB", (1024, 1024), (18, 20, 24))

    image = np.asarray(debug_image)
    if image.ndim == 2:
        return Image.fromarray(to_uint8_image(image), mode="L").convert("RGB")
    if image.ndim == 3 and image.shape[2] == 1:
        return Image.fromarray(to_uint8_image(image[:, :, 0]), mode="L").convert("RGB")
    if image.ndim == 3 and image.shape[2] >= 3:
        rgb_image = np.ascontiguousarray(to_uint8_image(image[:, :, :3])[:, :, ::-1])
        return Image.fromarray(rgb_image, mode="RGB")
    raise ValueError(
        f"debug_image must be 2D grayscale or 3D BGR, got {image.shape}")


def to_uint8_image(image: np.ndarray) -> np.ndarray:
    if image.dtype == np.uint8:
        return image
    finite = image[np.isfinite(image)]
    if finite.size == 0:
        return np.zeros(image.shape, dtype=np.uint8)
    min_value = float(np.min(finite))
    max_value = float(np.max(finite))
    if max_value <= min_value:
        return np.zeros(image.shape, dtype=np.uint8)
    scaled = (image.astype(np.float64) - min_value) * \
        (255.0 / (max_value - min_value))
    return np.clip(scaled, 0.0, 255.0).astype(np.uint8)


def save_theta_score_heatmap(
    output_path: str,
    debug_image: np.ndarray | None,
    minus_pieces: np.ndarray,
    plus_pieces: np.ndarray,
    theta_bin_size: float,
    *,
    debug_hover_html_path: str | None = None,
) -> None:
    from pathlib import Path

    from PIL import Image

    background = debug_background_image(debug_image)
    heatmap, argmax_theta, argmax_side = build_theta_score_heatmap_arrays(
        background,
        minus_pieces,
        plus_pieces,
        theta_bin_size,
    )

    heat_rgb = heatmap_to_rgb(heatmap)
    heat_image = Image.fromarray(heat_rgb, mode="RGB")
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    heat_image.save(path)

    if debug_image is not None:
        base = background.convert("RGB")
        scale = heatmap_display_scale(heatmap)
        mask = np.clip(heatmap / max(scale, 1e-12), 0.0, 1.0)
        alpha = (0.78 * mask)[:, :, None]
        blended = (
            np.asarray(base, dtype=np.float64) * (1.0 - alpha)
            + heat_rgb.astype(np.float64) * alpha
        )
        overlay = Image.fromarray(
            np.clip(blended, 0, 255).astype(np.uint8), mode="RGB")
        overlay.save(path.with_name(f"{path.stem}_overlay{path.suffix}"))

    if debug_hover_html_path is not None:
        save_theta_score_hover_html(
            debug_hover_html_path,
            background,
            heatmap,
            argmax_theta,
            argmax_side,
            theta_bin_size,
        )


def save_theta_score_sample_heatmap(
    output_path: str,
    debug_image: np.ndarray | None,
    minus_samples: np.ndarray,
    plus_samples: np.ndarray,
    theta_bin_size: float,
    *,
    debug_hover_html_path: str | None = None,
) -> None:
    from pathlib import Path

    from PIL import Image

    background = debug_background_image(debug_image)
    heatmap, argmax_theta, argmax_side = build_theta_score_sample_heatmap_arrays(
        background,
        minus_samples,
        plus_samples,
        theta_bin_size,
    )

    heat_rgb = heatmap_to_rgb(heatmap)
    heat_image = Image.fromarray(heat_rgb, mode="RGB")
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    heat_image.save(path)

    if debug_image is not None:
        base = background.convert("RGB")
        scale = heatmap_display_scale(heatmap)
        mask = np.clip(heatmap / max(scale, 1e-12), 0.0, 1.0)
        alpha = (0.78 * mask)[:, :, None]
        blended = (
            np.asarray(base, dtype=np.float64) * (1.0 - alpha)
            + heat_rgb.astype(np.float64) * alpha
        )
        overlay = Image.fromarray(
            np.clip(blended, 0, 255).astype(np.uint8), mode="RGB")
        overlay.save(path.with_name(f"{path.stem}_overlay{path.suffix}"))

    if debug_hover_html_path is not None:
        save_theta_score_hover_html(
            debug_hover_html_path,
            background,
            heatmap,
            argmax_theta,
            argmax_side,
            theta_bin_size,
        )


def save_theta_score_run_heatmap(
    output_path: str,
    debug_image: np.ndarray | None,
    theta_offsets: np.ndarray,
    rho_offsets: np.ndarray,
    offsets: np.ndarray,
    rhos: np.ndarray,
    t0: np.ndarray,
    t1: np.ndarray,
    dirs: np.ndarray,
    values: np.ndarray,
    theta_bin_size: float,
    *,
    debug_hover_html_path: str | None = None,
) -> None:
    from pathlib import Path

    from PIL import Image

    background = debug_background_image(debug_image)
    heatmap, argmax_theta, argmax_side = build_theta_score_run_heatmap_arrays(
        background,
        theta_offsets,
        rho_offsets,
        offsets,
        rhos,
        t0,
        t1,
        dirs,
        values,
        theta_bin_size,
    )

    heat_rgb = heatmap_to_rgb(heatmap)
    heat_image = Image.fromarray(heat_rgb, mode="RGB")
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    heat_image.save(path)

    if debug_image is not None:
        base = background.convert("RGB")
        scale = heatmap_display_scale(heatmap)
        mask = np.clip(heatmap / max(scale, 1e-12), 0.0, 1.0)
        alpha = (0.78 * mask)[:, :, None]
        blended = (
            np.asarray(base, dtype=np.float64) * (1.0 - alpha)
            + heat_rgb.astype(np.float64) * alpha
        )
        overlay = Image.fromarray(
            np.clip(blended, 0, 255).astype(np.uint8), mode="RGB")
        overlay.save(path.with_name(f"{path.stem}_overlay{path.suffix}"))

    if debug_hover_html_path is not None:
        save_theta_score_hover_html(
            debug_hover_html_path,
            background,
            heatmap,
            argmax_theta,
            argmax_side,
            theta_bin_size,
        )


def save_theta_score_run_space_images(
    output_dir: str,
    theta_offsets: np.ndarray,
    rho_offsets: np.ndarray,
    offsets: np.ndarray,
    rhos: np.ndarray,
    t0: np.ndarray,
    t1: np.ndarray,
    dirs: np.ndarray,
    values: np.ndarray,
    *,
    max_width: int = 1800,
    rho_pixels_per_bin: int = 3,
    endpoint_radius: int = 2,
) -> float:
    """Write one rho-vs-t score-run image per theta bin.

    X is t, Y is rho. Run samples are normalized by the global max score
    sqrt(area) across all values. Plus samples use a warm color, minus samples
    use a cool color, and run start/end points are drawn as small
    white/black outlined points.

    Returns the global max score used for normalization.
    """
    from pathlib import Path

    from PIL import Image, ImageDraw

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    max_area = float(np.max(values)) if values.size > 0 else 0.0
    max_score = math.sqrt(max_area) if max_area > 0.0 else 1.0

    theta_count = theta_offsets.shape[0] - 1
    for theta_idx in range(theta_count):
        run0, run1 = _theta_run_slice(
            theta_idx,
            theta_offsets,
            rho_offsets,
        )
        if run1 <= run0:
            continue

        rho_min, rho_max, t_min, t_max = _theta_run_bounds(
            run0,
            run1,
            rhos,
            t0,
            t1,
        )
        if rho_max < rho_min or t_max <= t_min:
            continue

        rho_min_i = int(math.floor(rho_min))
        rho_max_i = int(math.ceil(rho_max))
        t_min_i = int(math.floor(t_min))
        t_max_i = int(math.ceil(t_max))
        t_span = max(1, t_max_i - t_min_i + 1)
        rho_span = max(1, rho_max_i - rho_min_i + 1)
        t_scale = min(1.0, float(max_width) / float(t_span))
        width = max(1, int(math.ceil(t_span * t_scale)))
        height = max(1, int(rho_span * rho_pixels_per_bin))

        image = Image.new("RGB", (width, height), (13, 15, 18))
        draw = ImageDraw.Draw(image)
        _draw_rho_grid(draw, width, height, rho_span, rho_pixels_per_bin)

        _draw_run_space_runs(
            draw,
            run0,
            run1,
            offsets,
            rhos,
            t0,
            t1,
            dirs,
            values,
            max_score,
            t_min_i,
            t_scale,
            rho_min_i,
            rho_pixels_per_bin,
            endpoint_radius,
        )
        _draw_run_space_label(
            draw,
            theta_idx,
            rho_min_i,
            rho_max_i,
            t_min_i,
            t_max_i,
            max_score,
        )

        image.save(output_path / f"theta_{theta_idx:03d}.png")

    return max_score


def _theta_run_slice(
    theta_idx: int,
    theta_offsets: np.ndarray,
    rho_offsets: np.ndarray,
) -> tuple[int, int]:
    if theta_idx < 0 or theta_idx + 1 >= theta_offsets.shape[0]:
        return 0, 0
    group0 = int(theta_offsets[theta_idx])
    group1 = int(theta_offsets[theta_idx + 1])
    if group1 <= group0:
        return 0, 0
    return int(rho_offsets[group0]), int(rho_offsets[group1])


def _theta_run_bounds(
    run0: int,
    run1: int,
    rhos: np.ndarray,
    t0: np.ndarray,
    t1: np.ndarray,
) -> tuple[float, float, float, float]:
    return (
        float(np.min(rhos[run0:run1])),
        float(np.max(rhos[run0:run1])),
        float(np.min(t0[run0:run1])),
        float(np.max(t1[run0:run1])),
    )


def _draw_rho_grid(
    draw,
    width: int,
    height: int,
    rho_span: int,
    rho_pixels_per_bin: int,
) -> None:
    if rho_pixels_per_bin <= 1:
        step = 10
    else:
        step = 1
    for rho_idx in range(0, rho_span, step):
        y = int((rho_idx + 0.5) * rho_pixels_per_bin)
        if y < 0 or y >= height:
            continue
        color = (28, 32, 38)
        if rho_idx % 10 == 0:
            color = (45, 51, 60)
        draw.line([(0, y), (width - 1, y)], fill=color)


def _draw_run_space_runs(
    draw,
    run0: int,
    run1: int,
    offsets: np.ndarray,
    rhos: np.ndarray,
    t0: np.ndarray,
    t1: np.ndarray,
    dirs: np.ndarray,
    values: np.ndarray,
    max_score: float,
    t_min: int,
    t_scale: float,
    rho_min: int,
    rho_pixels_per_bin: int,
    endpoint_radius: int,
) -> None:
    for run_idx in range(run0, run1):
        value_start = int(offsets[run_idx])
        if run_idx + 1 < offsets.shape[0]:
            value_end = int(offsets[run_idx + 1])
        else:
            value_end = int(values.shape[0])
        count = value_end - value_start
        if count <= 0:
            continue

        rho = float(rhos[run_idx])
        t_start = float(t0[run_idx])
        t_end = float(t1[run_idx])
        side = int(dirs[run_idx])
        run_t_bin_size = (t_end - t_start) / float(count)
        if run_t_bin_size <= 0.0:
            continue

        y = _rho_to_y(rho, rho_min, rho_pixels_per_bin)
        for value_idx in range(value_start, value_end):
            area = float(values[value_idx])
            if area <= 0.0:
                continue
            score = math.sqrt(area)
            t = t_start + (value_idx - value_start + 0.5) * run_t_bin_size
            x0 = int(math.floor((t - t_min) * t_scale))
            x1 = max(x0, int(math.ceil((t + run_t_bin_size - t_min) * t_scale)) - 1)
            color = _run_space_color(score / max_score, side)
            draw.rectangle((x0, y, x1, y), fill=color)

        start_x = int(round((t_start - t_min) * t_scale))
        end_x = int(round((t_end - t_min) * t_scale))
        _draw_endpoint(draw, start_x, y, endpoint_radius, side, is_start=True)
        _draw_endpoint(draw, end_x, y, endpoint_radius, side, is_start=False)


def _rho_to_y(rho: float, rho_min: int, rho_pixels_per_bin: int) -> int:
    return int(round((rho - float(rho_min)) * rho_pixels_per_bin))


def _run_space_color(value: float, side: int) -> tuple[int, int, int]:
    value = max(0.0, min(1.0, value))
    if side > 0:
        return (
            int(55 + 200 * value),
            int(35 + 155 * value),
            int(24 + 30 * value),
        )
    return (
        int(25 + 35 * value),
        int(75 + 160 * value),
        int(105 + 145 * value),
    )


def _draw_endpoint(
    draw,
    x: int,
    y: int,
    radius: int,
    side: int,
    *,
    is_start: bool,
) -> None:
    if radius <= 0:
        return
    fill = (245, 245, 235) if is_start else (12, 12, 12)
    outline = (255, 170, 60) if side > 0 else (80, 210, 255)
    draw.ellipse(
        (x - radius, y - radius, x + radius, y + radius),
        fill=fill,
        outline=outline,
    )


def _draw_run_space_label(
    draw,
    theta_idx: int,
    rho_min: int,
    rho_max: int,
    t_min: int,
    t_max: int,
    max_score: float,
) -> None:
    text = (
        f"theta={theta_idx}  rho=[{rho_min}, {rho_max}]  "
        f"t=[{t_min}, {t_max}]  max_score={max_score:.3f}"
    )
    margin = 6
    left, top, right, bottom = draw.textbbox((margin, margin), text)
    pad = 4
    draw.rectangle(
        (left - pad, top - pad, right + pad, bottom + pad),
        fill=(8, 10, 12),
        outline=(80, 86, 96),
    )
    draw.text((margin, margin), text, fill=(230, 235, 240))


def save_theta_score_hover_html_from_pieces(
    output_path: str,
    debug_image: np.ndarray | None,
    minus_pieces: np.ndarray,
    plus_pieces: np.ndarray,
    theta_bin_size: float,
) -> None:
    background = debug_background_image(debug_image)
    heatmap, argmax_theta, argmax_side = build_theta_score_heatmap_arrays(
        background,
        minus_pieces,
        plus_pieces,
        theta_bin_size,
    )
    save_theta_score_hover_html(
        output_path,
        background,
        heatmap,
        argmax_theta,
        argmax_side,
        theta_bin_size,
    )


def build_theta_score_heatmap_arrays(
    background,
    minus_pieces: np.ndarray,
    plus_pieces: np.ndarray,
    theta_bin_size: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    width, height = background.size
    heatmap = np.zeros((height, width), dtype=np.float64)
    argmax_theta = np.full((height, width), -1, dtype=np.int16)
    argmax_side = np.zeros((height, width), dtype=np.int8)

    if minus_pieces.shape[0] > 0:
        rasterize_score_pieces_to_heatmap(
            heatmap, argmax_theta, argmax_side, minus_pieces, theta_bin_size, -1)
    if plus_pieces.shape[0] > 0:
        rasterize_score_pieces_to_heatmap(
            heatmap, argmax_theta, argmax_side, plus_pieces, theta_bin_size, 1)
    return heatmap, argmax_theta, argmax_side


def build_theta_score_sample_heatmap_arrays(
    background,
    minus_samples: np.ndarray,
    plus_samples: np.ndarray,
    theta_bin_size: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    width, height = background.size
    heatmap = np.zeros((height, width), dtype=np.float64)
    argmax_theta = np.full((height, width), -1, dtype=np.int16)
    argmax_side = np.zeros((height, width), dtype=np.int8)

    if minus_samples.shape[0] > 0:
        rasterize_score_samples_to_heatmap(
            heatmap, argmax_theta, argmax_side, minus_samples, theta_bin_size, -1)
    if plus_samples.shape[0] > 0:
        rasterize_score_samples_to_heatmap(
            heatmap, argmax_theta, argmax_side, plus_samples, theta_bin_size, 1)
    return heatmap, argmax_theta, argmax_side


def build_theta_score_run_heatmap_arrays(
    background,
    theta_offsets: np.ndarray,
    rho_offsets: np.ndarray,
    offsets: np.ndarray,
    rhos: np.ndarray,
    t0: np.ndarray,
    t1: np.ndarray,
    dirs: np.ndarray,
    values: np.ndarray,
    theta_bin_size: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    width, height = background.size
    heatmap = np.zeros((height, width), dtype=np.float64)
    argmax_theta = np.full((height, width), -1, dtype=np.int16)
    argmax_side = np.zeros((height, width), dtype=np.int8)

    if offsets.shape[0] > 0:
        rasterize_score_runs_to_heatmap(
            heatmap,
            argmax_theta,
            argmax_side,
            theta_offsets,
            rho_offsets,
            offsets,
            rhos,
            t0,
            t1,
            dirs,
            values,
            theta_bin_size,
        )
    return heatmap, argmax_theta, argmax_side


def rasterize_score_runs_to_heatmap(
    heatmap: np.ndarray,
    argmax_theta: np.ndarray,
    argmax_side: np.ndarray,
    theta_offsets: np.ndarray,
    rho_offsets: np.ndarray,
    offsets: np.ndarray,
    rhos: np.ndarray,
    t0: np.ndarray,
    t1: np.ndarray,
    dirs: np.ndarray,
    values: np.ndarray,
    theta_bin_size: float,
) -> None:
    height, width = heatmap.shape
    for theta_idx in range(theta_offsets.shape[0] - 1):
        group0 = int(theta_offsets[theta_idx])
        group1 = int(theta_offsets[theta_idx + 1])
        if group1 <= group0:
            continue
        run0 = int(rho_offsets[group0])
        run1 = int(rho_offsets[group1])
        theta = theta_bin_center(theta_idx, theta_bin_size)
        for run_idx in range(run0, run1):
            value_start = int(offsets[run_idx])
            if run_idx + 1 < offsets.shape[0]:
                value_end = int(offsets[run_idx + 1])
            else:
                value_end = int(values.shape[0])
            count = value_end - value_start
            if count <= 0:
                continue

            rho = float(rhos[run_idx])
            t_start = float(t0[run_idx])
            t_end = float(t1[run_idx])
            run_t_bin_size = (t_end - t_start) / float(count)
            if run_t_bin_size <= 0.0:
                continue

            side = int(dirs[run_idx])
            for value_idx in range(value_start, value_end):
                area = float(values[value_idx])
                if area <= 0.0:
                    continue
                t = t_start + (value_idx - value_start + 0.5) * run_t_bin_size
                score = math.sqrt(area)
                x, y = rho_t_to_xy(rho, t, theta)
                px = int(round(x))
                py = int(round(y))
                if px < 0 or px >= width or py < 0 or py >= height:
                    continue

                for yy in range(max(0, py - 1), min(height, py + 2)):
                    for xx in range(max(0, px - 1), min(width, px + 2)):
                        if score > heatmap[yy, xx]:
                            heatmap[yy, xx] = score
                            argmax_theta[yy, xx] = theta_idx
                            argmax_side[yy, xx] = side


def rasterize_score_samples_to_heatmap(
    heatmap: np.ndarray,
    argmax_theta: np.ndarray,
    argmax_side: np.ndarray,
    samples: np.ndarray,
    theta_bin_size: float,
    side: int,
) -> None:
    height, width = heatmap.shape
    for sample in samples:
        theta_idx = int(round(float(sample[0])))
        rho = float(sample[1])
        t = float(sample[2])
        score = float(sample[3])
        if score <= 0.0:
            continue

        theta = theta_bin_center(theta_idx, theta_bin_size)
        x, y = rho_t_to_xy(rho, t, theta)
        px = int(round(x))
        py = int(round(y))
        if px < 0 or px >= width or py < 0 or py >= height:
            continue

        for yy in range(max(0, py - 1), min(height, py + 2)):
            for xx in range(max(0, px - 1), min(width, px + 2)):
                if score > heatmap[yy, xx]:
                    heatmap[yy, xx] = score
                    argmax_theta[yy, xx] = theta_idx
                    argmax_side[yy, xx] = side


def rasterize_score_pieces_to_heatmap(
    heatmap: np.ndarray,
    argmax_theta: np.ndarray,
    argmax_side: np.ndarray,
    pieces: np.ndarray,
    theta_bin_size: float,
    side: int,
) -> None:
    height, width = heatmap.shape
    for piece in pieces:
        theta_idx = int(round(float(piece[0])))
        rho_start = float(piece[1])
        rho_end = float(piece[2])
        t_start = float(piece[3])
        t_end = float(piece[4])
        c0 = float(piece[5])
        c1 = float(piece[6])
        c2 = float(piece[7])
        if rho_end <= rho_start or t_end <= t_start:
            continue

        theta = theta_bin_center(theta_idx, theta_bin_size)
        corners = [
            rho_t_to_xy(rho_start, t_start, theta),
            rho_t_to_xy(rho_start, t_end, theta),
            rho_t_to_xy(rho_end, t_start, theta),
            rho_t_to_xy(rho_end, t_end, theta),
        ]
        x_values = [corner[0] for corner in corners]
        y_values = [corner[1] for corner in corners]
        x0 = max(0, int(math.floor(min(x_values))))
        x1 = min(width - 1, int(math.ceil(max(x_values))))
        y0 = max(0, int(math.floor(min(y_values))))
        y1 = min(height - 1, int(math.ceil(max(y_values))))
        if x1 < x0 or y1 < y0:
            continue

        ys, xs = np.mgrid[y0:y1 + 1, x0:x1 + 1]
        normal_x = math.cos(theta)
        normal_y = math.sin(theta)
        tangent_x = -normal_y
        tangent_y = normal_x
        rho = xs * normal_x + ys * normal_y
        t = xs * tangent_x + ys * tangent_y
        mask = (
            (rho >= rho_start)
            & (rho <= rho_end)
            & (t >= t_start)
            & (t <= t_end)
        )
        if not np.any(mask):
            continue
        area = c0 + c1 * t + c2 * t * t
        values = np.sqrt(np.maximum(area, 0.0))
        target = heatmap[y0:y1 + 1, x0:x1 + 1]
        update = mask & (values > target)
        np.maximum(target, np.where(mask, values, 0.0), out=target)
        theta_target = argmax_theta[y0:y1 + 1, x0:x1 + 1]
        theta_target[update] = theta_idx
        side_target = argmax_side[y0:y1 + 1, x0:x1 + 1]
        side_target[update] = side


def heatmap_to_rgb(heatmap: np.ndarray) -> np.ndarray:
    max_value = heatmap_display_scale(heatmap)
    if max_value <= 1e-12:
        return np.zeros((*heatmap.shape, 3), dtype=np.uint8)

    value = np.clip(heatmap / max_value, 0.0, 1.0)
    stops = np.array(
        [
            [0, 0, 0],
            [33, 72, 185],
            [35, 168, 216],
            [246, 214, 73],
            [213, 63, 42],
        ],
        dtype=np.float64,
    )
    scaled = value * (stops.shape[0] - 1)
    idx = np.floor(scaled).astype(np.int64)
    idx = np.clip(idx, 0, stops.shape[0] - 2)
    frac = scaled - idx
    rgb = stops[idx] * (1.0 - frac[:, :, None]) + \
        stops[idx + 1] * frac[:, :, None]
    return np.clip(rgb, 0, 255).astype(np.uint8)


def save_theta_score_hover_html(
    output_path: str,
    background,
    heatmap: np.ndarray,
    argmax_theta: np.ndarray,
    argmax_side: np.ndarray,
    theta_bin_size: float,
) -> None:
    from pathlib import Path

    from PIL import Image

    width, height = background.size
    heat_rgb = heatmap_to_rgb(heatmap)
    background_uri = pil_image_data_uri(background.convert("RGB"))
    heatmap_uri = pil_image_data_uri(Image.fromarray(heat_rgb, mode="RGB"))
    score_b64 = base64.b64encode(
        np.ascontiguousarray(heatmap.astype("<f4")).tobytes()
    ).decode("ascii")
    theta_b64 = base64.b64encode(
        np.ascontiguousarray(argmax_theta.astype("<i2")).tobytes()
    ).decode("ascii")
    side_b64 = base64.b64encode(
        np.ascontiguousarray(argmax_side.astype("i1")).tobytes()
    ).decode("ascii")
    max_score = float(np.max(heatmap)) if heatmap.size else 0.0
    display_scale = max(
        1.0, min(5.0, 900.0 / max(float(width), float(height))))
    css_width = int(round(width * display_scale))
    css_height = int(round(height * display_scale))

    html = f"""<!doctype html>
<html>
<head>
<meta charset="utf-8">
<title>Hough score hover</title>
<style>
  html, body {{
    margin: 0;
    background: #111318;
    color: #f5f5f5;
    font-family: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
  }}
  body {{
    display: grid;
    grid-template-columns: minmax(0, 1fr) 260px;
    min-height: 100vh;
  }}
  #viewer {{
    overflow: auto;
    padding: 14px;
  }}
  canvas {{
    display: block;
    width: {css_width}px;
    height: {css_height}px;
    image-rendering: pixelated;
  }}
  #readout {{
    border-left: 1px solid rgba(255, 255, 255, 0.14);
    background: #171a21;
    padding: 14px;
    font: 13px ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    white-space: pre;
  }}
</style>
</head>
<body>
<div id="viewer"><canvas id="canvas" width="{width}" height="{height}"></canvas></div>
<aside id="readout">hover a pixel</aside>
<script>
const W = {width};
const H = {height};
const THETA_BIN_SIZE = {theta_bin_size:.17g};
const MAX_SCORE = {max_score:.17g};
const SCORE_B64 = "{score_b64}";
const THETA_B64 = "{theta_b64}";
const SIDE_B64 = "{side_b64}";
const BG_SRC = "{background_uri}";
const HEAT_SRC = "{heatmap_uri}";

function b64ToBuffer(b64) {{
  const binary = atob(b64);
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i++) bytes[i] = binary.charCodeAt(i);
  return bytes.buffer;
}}

const scores = new Float32Array(b64ToBuffer(SCORE_B64));
const thetaIdx = new Int16Array(b64ToBuffer(THETA_B64));
const side = new Int8Array(b64ToBuffer(SIDE_B64));
const canvas = document.getElementById("canvas");
const ctx = canvas.getContext("2d");
const readout = document.getElementById("readout");
const bg = new Image();
const heat = new Image();
let ready = 0;

function redraw(px = -1, py = -1) {{
  ctx.clearRect(0, 0, W, H);
  ctx.drawImage(bg, 0, 0);
  ctx.globalAlpha = 0.74;
  ctx.drawImage(heat, 0, 0);
  ctx.globalAlpha = 1.0;

  if (px < 0 || py < 0) return;
  const idx = py * W + px;
  const score = scores[idx];
  const ti = thetaIdx[idx];
  const sideValue = side[idx];
  if (!(score > 0) || ti < 0 || sideValue === 0) return;

  const theta = (ti * THETA_BIN_SIZE) % Math.PI;
  const dx = sideValue * -Math.sin(theta);
  const dy = sideValue * Math.cos(theta);
  const length = 28;
  const x0 = px;
  const y0 = py;
  const x1 = px + dx * length;
  const y1 = py + dy * length;

  ctx.lineWidth = 5;
  ctx.strokeStyle = "rgba(0,0,0,0.85)";
  ctx.beginPath();
  ctx.moveTo(x0, y0);
  ctx.lineTo(x1, y1);
  ctx.stroke();

  ctx.lineWidth = 3;
  ctx.strokeStyle = "rgba(255,255,255,0.98)";
  ctx.beginPath();
  ctx.moveTo(x0, y0);
  ctx.lineTo(x1, y1);
  ctx.stroke();

  const head = 8;
  const angle = Math.atan2(dy, dx);
  ctx.fillStyle = "rgba(255,255,255,0.98)";
  ctx.beginPath();
  ctx.moveTo(x1, y1);
  ctx.lineTo(x1 - head * Math.cos(angle - 0.55), y1 - head * Math.sin(angle - 0.55));
  ctx.lineTo(x1 - head * Math.cos(angle + 0.55), y1 - head * Math.sin(angle + 0.55));
  ctx.closePath();
  ctx.fill();
}}

function maybeReady() {{
  ready += 1;
  if (ready === 2) redraw();
}}

bg.onload = maybeReady;
heat.onload = maybeReady;
bg.src = BG_SRC;
heat.src = HEAT_SRC;

canvas.addEventListener("mousemove", (event) => {{
  const rect = canvas.getBoundingClientRect();
  const x = Math.max(0, Math.min(W - 1, Math.floor((event.clientX - rect.left) * W / rect.width)));
  const y = Math.max(0, Math.min(H - 1, Math.floor((event.clientY - rect.top) * H / rect.height)));
  const idx = y * W + x;
  const score = scores[idx];
  const ti = thetaIdx[idx];
  const sideValue = side[idx];
  if (score > 0 && ti >= 0) {{
    const theta = (ti * THETA_BIN_SIZE) % Math.PI;
    const label = sideValue < 0 ? "A-" : "A+";
    readout.textContent =
      `x=${{x}} y=${{y}}\\nscore=${{score.toFixed(6)}}\\nmax_score=${{MAX_SCORE.toFixed(6)}}\\nside=${{label}}\\ntheta_bin=${{ti}}\\ntheta=${{(theta * 180 / Math.PI).toFixed(3)}} deg`;
  }} else {{
    readout.textContent = `x=${{x}} y=${{y}}\\nscore=0\\nmax_score=${{MAX_SCORE.toFixed(6)}}`;
  }}
  redraw(x, y);
}});

canvas.addEventListener("mouseleave", () => {{
  readout.textContent = "hover a pixel";
  redraw();
}});
</script>
</body>
</html>
"""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(html, encoding="utf-8")


def pil_image_data_uri(image) -> str:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def heatmap_display_scale(heatmap: np.ndarray) -> float:
    if heatmap.size == 0:
        return 0.0
    positive = heatmap[heatmap > 0.0]
    if positive.size == 0:
        return 0.0
    return max(float(np.percentile(positive, 99.0)), 1e-12)
