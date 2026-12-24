from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any
import io
import os
import re
import sys
import xml.etree.ElementTree as ET

if sys.platform == "darwin":
    # Homebrew's cairo (brew install cairo) installs to /opt/homebrew on
    # Apple Silicon, which isn't on cairocffi's dlopen search path by
    # default -- without this, `import cairosvg` raises OSError("no library
    # called \"cairo-2\" was found...") even though cairo is installed.
    os.environ["DYLD_LIBRARY_PATH"] = (
        "/opt/homebrew/lib:" + os.environ.get("DYLD_LIBRARY_PATH", "")
    )

import cairosvg
import cv2
import numpy as np
from numpy.lib.stride_tricks import as_strided as _as_strided
from PIL import Image as PILImage

from annotation_classes import (
    BeginElevatedElectricityAttributes,
    CATEGORY_DEFAULT_ID,
    Category,
    CategoryAttribute,
    EndOfPlatformAttributes,
    LiftPantografAttributes,
    NoElectricityAttributes,
    PrepareForSemaphoreAttributes,
    PrepareLowElectricityAttributes,
    PrepareTurnOffElectricityAttributes,
    PutDownPantografAttributes,
    RadiovnikAttributes,
    SignBeforeStopAttributes,
    SklonovnikAttributes,
    TurnOffElectricityAttributes,
    TurnOnElectricityAttributes,
    WayProhibitedAttributes,
)
from .svg_manager import SvgManager, get_svg_manager


@dataclass(frozen=True)
class TemplateMetadata:
    key: str
    category: Category
    attributes: CategoryAttribute = None

    @property
    def category_id(self) -> int:
        return CATEGORY_DEFAULT_ID[self.category]

    @property
    def category_name(self) -> str:
        return self.category.value


@dataclass(frozen=True)
class RecognitionResult:
    polygon_index: int
    polygon: list[list[float]]
    category: Category
    attributes: CategoryAttribute
    template_key: str
    score: float
    scores: dict[str, float]

    @property
    def category_id(self) -> int:
        return CATEGORY_DEFAULT_ID[self.category]

    @property
    def category_name(self) -> str:
        return self.category.value

_EPS = 1e-6
_NEG_INF32 = np.float32(-1e30)


def load_svg_templates(
    templates_dir: Path | str = Path("templates"),
    manager: SvgManager | None = None,
) -> SvgManager:
    manager = manager or get_svg_manager()
    templates_path = Path(templates_dir)
    if not templates_path.exists():
        raise FileNotFoundError(f"SVG templates directory not found: {templates_path}")

    # recursive: templates may be nested one level under a per-sign-type
    # subfolder (e.g. templates/rychlostnik/rychlostnik_70.svg) as well as
    # sitting flat directly under templates/ -- key is always just the
    # filename stem either way, so this doesn't change any existing key
    for svg_path in sorted(templates_path.glob("**/*.svg")):
        manager.load_svg(str(svg_path), key=svg_path.stem)
    return manager


def recognize_polygons(
    image: np.ndarray,
    polygons: np.ndarray,
    svg_manager: SvgManager | None = None,
    *,
    aniso_threshold: float = 2.0,
    min_side: int = 32,
    margin_px: int = 1,
    step: int = 1,
    min_score: float | None = None,
) -> list[RecognitionResult]:
    manager = svg_manager or get_svg_manager()
    warped_regions, rendered_templates = warp_polygons_with_svgs(
        image,
        polygons,
        manager,
        aniso_threshold=aniso_threshold,
        min_side=min_side,
    )
    scores_by_polygon = score_warped_regions_tm(
        warped_regions,
        rendered_templates,
        margin_px=margin_px,
        step=step,
    )

    normalized_polygons = _normalize_polygons(polygons)
    results: list[RecognitionResult] = []
    for idx, scores in enumerate(scores_by_polygon):
        if not scores:
            continue
        best_key = max(scores, key=scores.get)
        best_score = float(scores[best_key])
        if min_score is not None and best_score < min_score:
            continue
        metadata = template_metadata(best_key)
        if metadata is None:
            continue
        results.append(
            RecognitionResult(
                polygon_index=idx,
                polygon=normalized_polygons[idx].astype(float).tolist(),
                category=metadata.category,
                attributes=metadata.attributes,
                template_key=best_key,
                score=best_score,
                scores=dict(scores),
            )
        )
    return results


def warp_polygons_with_svgs(
    image: np.ndarray,
    polygons: np.ndarray,
    svg_manager: SvgManager | None = None,
    *,
    aniso_threshold: float = 2.0,
    min_side: int = 32,
) -> tuple[list[dict[str, np.ndarray]], list[dict[str, np.ndarray]]]:
    manager = svg_manager or get_svg_manager()
    svg_keys = manager.loaded_keys()
    if not svg_keys:
        return [], []

    source = np.asarray(image)
    if source.ndim != 3:
        raise ValueError("recognition image must be a BGR color image")
    h_src, w_src = source.shape[:2]

    all_crops: list[dict[str, np.ndarray]] = []
    all_templates: list[dict[str, np.ndarray]] = []

    for polygon in _normalize_polygons(polygons):
        pts = order_polygon_corners(polygon)
        top_w = float(np.linalg.norm(pts[1] - pts[0]))
        bot_w = float(np.linalg.norm(pts[2] - pts[3]))
        left_h = float(np.linalg.norm(pts[3] - pts[0]))
        right_h = float(np.linalg.norm(pts[2] - pts[1]))
        width = max(top_w, bot_w)
        height = max(left_h, right_h)

        if width < min_side or height < min_side:
            all_crops.append({})
            all_templates.append({})
            continue

        pad_extra = 2
        x_min = int(np.floor(pts[:, 0].min()))
        y_min = int(np.floor(pts[:, 1].min()))
        x_max = int(np.ceil(pts[:, 0].max()))
        y_max = int(np.ceil(pts[:, 1].max()))
        pad_l = max(0, -x_min) + pad_extra
        pad_t = max(0, -y_min) + pad_extra
        pad_r = max(0, x_max - w_src + 1) + pad_extra
        pad_b = max(0, y_max - h_src + 1) + pad_extra
        padded = cv2.copyMakeBorder(
            source, pad_t, pad_b, pad_l, pad_r, cv2.BORDER_REPLICATE
        )
        warped_pts = pts + np.float32([pad_l, pad_t])

        crop_width = max(1, int(round(width)))
        crop_height = max(1, int(round(height)))
        destination = np.array(
            [[0, 0], [crop_width, 0], [crop_width, crop_height], [0, crop_height]],
            dtype=np.float32,
        )
        transform = cv2.getPerspectiveTransform(warped_pts, destination)
        crop = cv2.warpPerspective(padded, transform, (crop_width, crop_height))

        polygon_ratio = width / max(height, _EPS)
        crops_for_polygon: dict[str, np.ndarray] = {}
        templates_for_polygon: dict[str, np.ndarray] = {}
        for svg_key in svg_keys:
            svg_ratio = manager.get_ratio(svg_key)
            anisotropy = polygon_ratio / max(svg_ratio, _EPS)
            if anisotropy > aniso_threshold or anisotropy < 1.0 / aniso_threshold:
                continue

            rendered = render_svg_template(manager, svg_key, crop_width, crop_height)
            crops_for_polygon[svg_key] = crop
            templates_for_polygon[svg_key] = rendered

        all_crops.append(crops_for_polygon)
        all_templates.append(templates_for_polygon)

    return all_crops, all_templates


def render_svg_template(
    manager: SvgManager,
    svg_key: str,
    width: int,
    height: int,
) -> np.ndarray:
    tree = manager.get_svg(svg_key)
    if tree is None:
        raise KeyError(f"SVG template not loaded: {svg_key}")

    root = ET.fromstring(ET.tostring(tree.getroot(), encoding="unicode"))
    root.set("preserveAspectRatio", "none")
    svg_bytes = cairosvg.svg2png(
        bytestring=ET.tostring(root, encoding="unicode").encode(),
        output_width=width,
        output_height=height,
    )
    rgb = np.array(PILImage.open(io.BytesIO(svg_bytes)).convert("RGB"))
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def score_warped_regions_tm(
    warped_regions: list[dict[str, np.ndarray]],
    rendered_templates: list[dict[str, np.ndarray]],
    *,
    margin_px: int = 1,
    step: int = 1,
) -> list[dict[str, float]]:
    all_scores: list[dict[str, float]] = []
    for crops, templates in zip(warped_regions, rendered_templates):
        polygon_scores: dict[str, float] = {}
        for svg_key, crop in crops.items():
            template = templates.get(svg_key)
            if template is None:
                continue
            polygon_scores[svg_key] = _score_tm_single(
                _to_gray(crop),
                _to_gray(template),
                margin_px=margin_px,
                step=step,
            )
        all_scores.append(polygon_scores)
    return all_scores


def _grad_uv(gray_f32: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    gx = cv2.Sobel(gray_f32, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray_f32, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx * gx + gy * gy, dtype=np.float32)
    return gx, gy, mag


def _score_gradient_single(
    warped_gray: np.ndarray,
    template_gray: np.ndarray,
    margin_px: int = 1,
    step: int = 1,
) -> float:
    """Edge-based scorer: compares gradient *direction* (not intensity) at
    the template's own edge pixels only -- pixels where the template's own
    gradient magnitude is below its own average (i.e. flat/background
    regions) are excluded entirely, so a large solid-color region can't
    dominate the score the way it does in _score_tm_single. Same small
    ±margin_px search as the ZNCC scorer, to absorb warp jitter.
    """
    height, width = warped_gray.shape[:2]
    resized_template = cv2.resize(template_gray, (width, height), interpolation=cv2.INTER_AREA)
    t_gx, t_gy, t_mag = _grad_uv(resized_template.astype(np.float32))
    if t_mag.max() <= _EPS:
        return -1.0
    mask = t_mag > max(float(t_mag.mean()), _EPS)
    if not np.any(mask):
        return -1.0
    t_ux = t_gx[mask] / (t_mag[mask] + _EPS)
    t_uy = t_gy[mask] / (t_mag[mask] + _EPS)

    margin = int(margin_px)
    search = cv2.copyMakeBorder(warped_gray, margin, margin, margin, margin, cv2.BORDER_REPLICATE)
    s_gx, s_gy, s_mag = _grad_uv(search.astype(np.float32))

    best = -1.0
    for dy in range(0, 2 * margin + 1, step):
        for dx in range(0, 2 * margin + 1, step):
            sub_gx = s_gx[dy : dy + height, dx : dx + width][mask]
            sub_gy = s_gy[dy : dy + height, dx : dx + width][mask]
            sub_mag = s_mag[dy : dy + height, dx : dx + width][mask]
            s_ux = sub_gx / (sub_mag + _EPS)
            s_uy = sub_gy / (sub_mag + _EPS)
            score = float((t_ux * s_ux + t_uy * s_uy).mean())
            if score > best:
                best = score
    return best


_HOG_N_CELLS = 4
_HOG_N_BINS = 9  # unsigned orientation bins, 0-180deg -- standard HOG choice


def _hog_vector(gray_u8: np.ndarray, n_cells: int = _HOG_N_CELLS, n_bins: int = _HOG_N_BINS) -> np.ndarray:
    gray = gray_u8.astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx * gx + gy * gy)
    angle = np.degrees(np.arctan2(gy, gx)) % 180.0  # unsigned orientation

    h, w = gray.shape[:2]
    cell_h = max(1, h // n_cells)
    cell_w = max(1, w // n_cells)
    feats = []
    for cy in range(n_cells):
        y0 = cy * cell_h
        y1 = h if cy == n_cells - 1 else (cy + 1) * cell_h
        for cx in range(n_cells):
            x0 = cx * cell_w
            x1 = w if cx == n_cells - 1 else (cx + 1) * cell_w
            cell_mag = mag[y0:y1, x0:x1]
            cell_angle = angle[y0:y1, x0:x1]
            hist, _ = np.histogram(cell_angle, bins=n_bins, range=(0, 180), weights=cell_mag)
            hist = hist / (np.linalg.norm(hist) + _EPS)  # per-cell L2 normalize
            feats.append(hist)
    return np.concatenate(feats).astype(np.float32)


def _score_hog_single(warped_gray: np.ndarray, template_gray: np.ndarray) -> float:
    """Histogram-of-Oriented-Gradients scorer: pools gradient orientation
    into a spatial grid of cells (unlike _score_gradient_single's single
    unstructured point cloud), keeping the positional detail that separates
    near-identical templates (e.g. stanicnik's digits) -- the gap
    _score_gradient_single was found to have."""
    height, width = warped_gray.shape[:2]
    resized_template = cv2.resize(template_gray, (width, height), interpolation=cv2.INTER_AREA)
    fc = _hog_vector(warped_gray)
    ft = _hog_vector(resized_template)
    denom = float(np.linalg.norm(fc) * np.linalg.norm(ft) + _EPS)
    return float(np.dot(fc, ft) / denom)


# Winning weights from a step-0.2 simplex sweep over (ZNCC, gradient, HOG) on
# a 1061-crop held-out real-crop subsample (14 classes, capped at 150/class
# to bound runtime -- NOT the full, properly class-weighted real-crop test
# set): 88.1% accuracy vs 76.4% for ZNCC alone on the same subsample.
# Gradient's weight landed at 0 -- once HOG (which already encodes gradient
# orientation, just spatially organized into cells) is in the mix, the plain
# global gradient-direction scorer stops adding anything on this data. Full
# investigation, per-class breakdown, and the "not yet full-set-validated"
# caveat: explore/classical-template-matching branch, scripts/eval_triple_
# fusion.py and scripts/triple_fusion_results.json.
FUSION_WEIGHTS: tuple[float, float, float] = (0.4, 0.0, 0.6)  # (zncc, gradient, hog)


def _score_fused_single(
    warped_gray: np.ndarray,
    template_gray: np.ndarray,
    margin_px: int = 1,
    step: int = 1,
    weights: tuple[float, float, float] = FUSION_WEIGHTS,
) -> float:
    w_zncc, w_grad, w_hog = weights
    score = 0.0
    if w_zncc:
        score += w_zncc * _score_tm_single(warped_gray, template_gray, margin_px=margin_px, step=step)
    if w_grad:
        score += w_grad * _score_gradient_single(warped_gray, template_gray, margin_px=margin_px, step=step)
    if w_hog:
        score += w_hog * _score_hog_single(warped_gray, template_gray)
    return score


def score_warped_regions_fused(
    warped_regions: list[dict[str, np.ndarray]],
    rendered_templates: list[dict[str, np.ndarray]],
    *,
    margin_px: int = 1,
    step: int = 1,
    weights: tuple[float, float, float] = FUSION_WEIGHTS,
) -> list[dict[str, float]]:
    """Same shape/contract as score_warped_regions_tm -- drop-in replacement
    if/when the fused scorer is adopted for the live pipeline -- but scores
    with the ZNCC+gradient+HOG fusion instead of plain ZNCC."""
    all_scores: list[dict[str, float]] = []
    for crops, templates in zip(warped_regions, rendered_templates):
        polygon_scores: dict[str, float] = {}
        for svg_key, crop in crops.items():
            template = templates.get(svg_key)
            if template is None:
                continue
            polygon_scores[svg_key] = _score_fused_single(
                _to_gray(crop),
                _to_gray(template),
                margin_px=margin_px,
                step=step,
                weights=weights,
            )
        all_scores.append(polygon_scores)
    return all_scores


def score_warped_regions_zncc(
    warped_regions: list[dict[str, np.ndarray]],
    rendered_templates: list[dict[str, np.ndarray]],
) -> list[dict[str, float]]:
    all_scores: list[dict[str, float]] = []
    for crops, templates in zip(warped_regions, rendered_templates):
        polygon_scores: dict[str, float] = {}
        for svg_key, crop in crops.items():
            template = templates.get(svg_key)
            if template is None:
                continue
            h, w = crop.shape[:2]
            template_gray = cv2.resize(
                _to_gray(template), (w, h), interpolation=cv2.INTER_AREA
            )
            polygon_scores[svg_key] = _zncc(_to_gray(crop), template_gray)
        all_scores.append(polygon_scores)
    return all_scores


def template_metadata(svg_key: str) -> TemplateMetadata | None:
    key = svg_key.strip().lower()

    if key == "radiovnik":
        return _metadata(key, Category.RADIOVNIK, RadiovnikAttributes())
    if key == "sign_before_stop":
        return _metadata(key, Category.SIGN_BEFORE_STOP, SignBeforeStopAttributes())
    if key == "way_prohibited":
        return _metadata(key, Category.WAY_PROHIBITED, WayProhibitedAttributes())
    if key == "end_of_platform":
        return _metadata(key, Category.END_OF_PLATFORM, EndOfPlatformAttributes())
    if key == "begin_elevated_electricity":
        return _metadata(key, Category.BEGIN_ELEVATED_ELECTRICITY, BeginElevatedElectricityAttributes())
    if key == "lift_pantograf":
        return _metadata(key, Category.LIFT_PANTOGRAF, LiftPantografAttributes())
    if key == "put_down_pantograf":
        return _metadata(key, Category.PUT_DOWN_PANTOGRAF, PutDownPantografAttributes())
    if key == "prepare_low_electricity":
        return _metadata(key, Category.PREPARE_LOW_ELECTRICITY, PrepareLowElectricityAttributes())
    if key == "prepare_turn_off_electricity":
        return _metadata(key, Category.PREPARE_TURN_OFF_ELECTRICITY, PrepareTurnOffElectricityAttributes())
    if key in {"turn_on_electricity", "turm_on_electricity"}:
        return _metadata(key, Category.TURN_ON_ELECTRICITY, TurnOnElectricityAttributes())
    if key == "turn_off_electricity":
        return _metadata(key, Category.TURN_OFF_ELECTRICITY, TurnOffElectricityAttributes())

    if key.startswith("no_electricity"):
        direction = "none"
        for candidate in ("forward", "left", "right"):
            if key.endswith(f"_{candidate}"):
                direction = candidate
                break
        return _metadata(key, Category.NO_ELECTRICITY, NoElectricityAttributes(direction=direction))

    if key.startswith("sklonovnik"):
        increasing = "increase" in key
        return _metadata(key, Category.SKLONOVNIK, SklonovnikAttributes(increasing=increasing))

    match = re.match(r"prepare_semaphore_(\d+)_(triangle|line|tilted_line)$", key)
    if match:
        count = float(match.group(1))
        sign_type = match.group(2).replace("_", " ")
        return _metadata(
            key,
            Category.PREPARE_FOR_SEMAPHORE,
            PrepareForSemaphoreAttributes(type=sign_type, count_of_identifiers=count),
        )

    return None


def _metadata(
    key: str,
    category: Category,
    attributes: CategoryAttribute = None,
) -> TemplateMetadata:
    return TemplateMetadata(
        key=key,
        category=category,
        attributes=attributes,
    )


def order_polygon_corners(polygon: np.ndarray) -> np.ndarray:
    pts = np.asarray(polygon, dtype=np.float32)
    if pts.ndim != 2 or pts.shape[1] != 2 or pts.shape[0] != 4:
        raise ValueError("polygon recognition expects quadrilateral polygons shaped (4, 2)")

    center = pts.mean(axis=0)
    angles = np.arctan2(pts[:, 1] - center[1], pts[:, 0] - center[0])
    ordered = pts[np.argsort(angles)]
    sums = ordered[:, 0] + ordered[:, 1]
    top_left_idx = int(np.argmin(sums))
    ordered = np.roll(ordered, -top_left_idx, axis=0)

    # Ensure clockwise TL, TR, BR, BL in image coordinates.
    if ordered[1, 0] < ordered[3, 0]:
        ordered = ordered[[0, 3, 2, 1]]
    return np.ascontiguousarray(ordered, dtype=np.float32)


def _normalize_polygons(polygons: np.ndarray) -> list[np.ndarray]:
    arr = np.asarray(polygons, dtype=np.float32)
    if arr.size == 0:
        return []
    if arr.ndim == 2 and arr.shape == (4, 2):
        arr = arr.reshape(1, 4, 2)
    if arr.ndim != 3 or arr.shape[1:] != (4, 2):
        raise ValueError("polygons must be shaped (N, 4, 2)")
    return [np.ascontiguousarray(poly, dtype=np.float32) for poly in arr]


def _to_gray(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return img
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def _zncc(a: np.ndarray, b: np.ndarray) -> float:
    a = a.astype(np.float32).ravel()
    b = b.astype(np.float32).ravel()
    if min(len(a), len(b)) == 0:
        return -1.0
    za = (a - a.mean()) / (a.std() + _EPS)
    zb = (b - b.mean()) / (b.std() + _EPS)
    return float(np.mean(za * zb))


def _preprocess_template_for_tm(gray_u8: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    template = np.ascontiguousarray(gray_u8, dtype=np.float32)
    mu = float(template.mean())
    sigma = float(template.std())
    z_template = np.zeros_like(template) if sigma < _EPS else (template - mu) / sigma
    zabs = np.abs(z_template).astype(np.float32)
    zpos = z_template >= 0.0
    sum_z_template_2 = float((z_template * z_template).sum(dtype=np.float64))
    return zabs, zpos, sum_z_template_2


def _whitened_extrema(
    search_u8: np.ndarray,
    h: int,
    w: int,
    p: int = 1,
    step: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    search = np.ascontiguousarray(search_u8, dtype=np.float32)
    search_h, search_w = search.shape[:2]
    ny_full = search_h - h + 1
    nx_full = search_w - w + 1
    stride_y, stride_x = search.strides
    windows_full = _as_strided(
        search,
        shape=(ny_full, nx_full, h, w),
        strides=(stride_y, stride_x, stride_y, stride_x),
        writeable=False,
    )
    windows = windows_full[slice(0, 2 * p + 1, step), slice(0, 2 * p + 1, step), :, :]
    ny, nx = windows.shape[:2]
    flattened = windows.reshape(ny, nx, -1).astype(np.float32, copy=False)
    mu = flattened.mean(axis=2, dtype=np.float32)
    ex2 = (flattened * flattened).mean(axis=2, dtype=np.float32)
    sigma = np.sqrt(np.maximum(ex2 - mu * mu, 0.0) + _EPS, dtype=np.float32)
    inv_sigma = 1.0 / sigma
    bad = sigma <= _EPS
    whitened = windows.astype(np.float32, copy=True)
    whitened -= mu[:, :, None, None]
    whitened *= inv_sigma[:, :, None, None]
    whitened_max = np.where(bad[:, :, None, None], _NEG_INF32, whitened)
    flattened_whitened = whitened_max.reshape(ny * nx, h, w)
    imax = flattened_whitened.max(axis=0).astype(np.float32)
    imin = (-(-flattened_whitened).max(axis=0)).astype(np.float32)
    return imax, imin


def _score_tm_single(
    warped_gray: np.ndarray,
    template_gray: np.ndarray,
    margin_px: int = 1,
    step: int = 1,
) -> float:
    height, width = warped_gray.shape[:2]
    resized_template = cv2.resize(template_gray, (width, height), interpolation=cv2.INTER_AREA)
    zabs, zpos, sum_z_template_2 = _preprocess_template_for_tm(resized_template)
    margin = int(margin_px)
    search = cv2.copyMakeBorder(
        warped_gray, margin, margin, margin, margin, cv2.BORDER_REPLICATE
    )
    imax, imin = _whitened_extrema(search, height, width, p=margin, step=step)
    numerator = float((zabs * np.where(zpos, imax, -imin)).sum(dtype=np.float64))
    sum_values = float(np.where(zpos, imax * imax, imin * imin).sum(dtype=np.float64))
    denominator = float(np.sqrt(max(_EPS, sum_z_template_2 * sum_values)))
    return float(np.clip(numerator / denominator, -1.0, 1.0))
