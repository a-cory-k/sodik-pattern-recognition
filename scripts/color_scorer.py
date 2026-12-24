"""Adds color back into the masked ZNCC+HOG fusion, which is otherwise pure
grayscale. ZNCC's whitening (subtract mean, divide by std) is exactly what
lets it tolerate real-world brightness/contrast changes -- but that same
whitening throws hue away too: a red diamond and a blue circle with
identical edge/shape layout become indistinguishable once normalized. Some
classes are mainly told apart by color (e.g. stanicnik's plain vs _yellow
variants), so this is a real information gap, not just a nice-to-have.

Uses NORMALIZED CHROMATICITY (r=R/(R+G+B), g=G/(R+G+B), b=1-r-g) rather
than raw RGB: dividing out the per-pixel intensity sum cancels a global
brightness/exposure scale factor -- the same nuisance ZNCC's whitening
corrects for on grayscale -- while still preserving hue differences like
red-vs-blue-vs-yellow. Raw RGB ZNCC-per-channel would NOT have this
property (a global brightness scale shifts raw R,G,B together, and mean/std
whitening per-channel does not by itself disentangle hue from intensity the
way summing to 1 does).

Spatial layout mirrors the existing masked HOG scorer (eval_hog_scorer.py /
background_mask_exclude.py): an N_CELLS x N_CELLS grid, per-cell MEAN
chromaticity computed over foreground-mask pixels only, flattened +
L2-normalized, scored by cosine similarity -- so relative spatial color
layout (border vs center, top vs bottom) is preserved, not just one global
average color per image.
"""

import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))
from eval_hog_scorer import N_CELLS  # noqa: E402

_EPS = 1e-6


def chromaticity(rgb_u8: np.ndarray) -> np.ndarray:
    """(H, W, 3) float array; each pixel's 3 values sum to ~1 -- removes the
    per-pixel overall-intensity scale, keeps relative hue."""
    rgb = rgb_u8.astype(np.float32)
    s = rgb.sum(axis=2, keepdims=True) + _EPS
    return rgb / s


def _color_vector(rgb_u8: np.ndarray, fg_mask: np.ndarray, n_cells: int = N_CELLS) -> np.ndarray:
    chroma = chromaticity(rgb_u8)
    h, w = fg_mask.shape
    cell_h = max(1, h // n_cells)
    cell_w = max(1, w // n_cells)
    feats = []
    for cy in range(n_cells):
        y0 = cy * cell_h
        y1 = h if cy == n_cells - 1 else (cy + 1) * cell_h
        for cx in range(n_cells):
            x0 = cx * cell_w
            x1 = w if cx == n_cells - 1 else (cx + 1) * cell_w
            cell_mask = fg_mask[y0:y1, x0:x1]
            if not np.any(cell_mask):
                feats.append(np.zeros(3, dtype=np.float32))
                continue
            cell_chroma = chroma[y0:y1, x0:x1][cell_mask]
            feats.append(cell_chroma.mean(axis=0))
    v = np.concatenate(feats).astype(np.float32)
    norm = float(np.linalg.norm(v))
    return v / norm if norm > _EPS else v


def masked_color_score(
    crop_rgb: np.ndarray,
    template_rgb: np.ndarray,
    fg_mask: np.ndarray,
    n_cells: int = N_CELLS,
) -> float:
    """Same fg_mask used for both images, same convention as
    masked_zncc_score/masked_hog_score (background_mask_exclude.py)."""
    fc = _color_vector(crop_rgb, fg_mask, n_cells)
    ft = _color_vector(template_rgb, fg_mask, n_cells)
    denom = float(np.linalg.norm(fc) * np.linalg.norm(ft) + _EPS)
    return float(np.dot(fc, ft) / denom)


def _hsv_vector(rgb_u8: np.ndarray, fg_mask: np.ndarray, n_cells: int = N_CELLS) -> np.ndarray:
    """HSV variant of _color_vector: per-cell feature is the SATURATION-
    WEIGHTED circular mean hue (as a (cos, sin) pair, since hue wraps at
    360deg -- a plain average would be meaningless near the wrap) plus mean
    saturation itself. Weighting by saturation down-weights near-gray
    pixels, whose hue is numerically defined but not meaningful (a tiny RGB
    imbalance in a gray pixel can swing hue by a large angle for no real
    reason) -- chromaticity has no equivalent safeguard, which is the
    concrete way HSV can behave differently on desaturated regions (a wire
    occluder's dark-gray streak, a washed-out photo, etc). Value/brightness
    is deliberately excluded -- that's the intensity nuisance grayscale
    ZNCC already handles, keeping it out avoids re-leaking it here.
    OpenCV's 8-bit hue is 0-179 (already halved to fit a byte); *2 recovers
    degrees, then to radians for cos/sin.
    """
    hsv = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2HSV).astype(np.float32)
    hue_rad = hsv[..., 0] * (np.pi / 90.0)  # (0-179) -> (0-358deg) -> radians
    sat = hsv[..., 1] / 255.0
    cos_h = np.cos(hue_rad) * sat
    sin_h = np.sin(hue_rad) * sat

    h, w = fg_mask.shape
    cell_h = max(1, h // n_cells)
    cell_w = max(1, w // n_cells)
    feats = []
    for cy in range(n_cells):
        y0 = cy * cell_h
        y1 = h if cy == n_cells - 1 else (cy + 1) * cell_h
        for cx in range(n_cells):
            x0 = cx * cell_w
            x1 = w if cx == n_cells - 1 else (cx + 1) * cell_w
            cell_mask = fg_mask[y0:y1, x0:x1]
            if not np.any(cell_mask):
                feats.append(np.zeros(3, dtype=np.float32))
                continue
            cm_cos = float(cos_h[y0:y1, x0:x1][cell_mask].mean())
            cm_sin = float(sin_h[y0:y1, x0:x1][cell_mask].mean())
            cm_sat = float(sat[y0:y1, x0:x1][cell_mask].mean())
            feats.append(np.array([cm_cos, cm_sin, cm_sat], dtype=np.float32))
    v = np.concatenate(feats).astype(np.float32)
    norm = float(np.linalg.norm(v))
    return v / norm if norm > _EPS else v


def masked_hsv_color_score(
    crop_rgb: np.ndarray,
    template_rgb: np.ndarray,
    fg_mask: np.ndarray,
    n_cells: int = N_CELLS,
) -> float:
    fc = _hsv_vector(crop_rgb, fg_mask, n_cells)
    ft = _hsv_vector(template_rgb, fg_mask, n_cells)
    denom = float(np.linalg.norm(fc) * np.linalg.norm(ft) + _EPS)
    return float(np.dot(fc, ft) / denom)


N_HUE_BINS = 36  # 10deg per bin


def _hsv_histogram_vector(rgb_u8: np.ndarray, fg_mask: np.ndarray, n_bins: int = N_HUE_BINS) -> np.ndarray:
    """Alternative to _hsv_vector: a single GLOBAL saturation-weighted hue
    histogram over the whole foreground region, no spatial grid -- the
    "bin the hue, sum the saturation into each bin" approach. Throws away
    WHERE each color sits (border vs. center), keeping only how much of
    each hue is present overall. L2-normalized for cosine comparison, same
    convention as every other masked_*_score in this file."""
    hsv = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2HSV).astype(np.float32)
    hue = hsv[..., 0][fg_mask]  # 0-179 (OpenCV's halved hue)
    sat = hsv[..., 1][fg_mask] / 255.0
    hist, _ = np.histogram(hue, bins=n_bins, range=(0, 180), weights=sat)
    v = hist.astype(np.float32)
    norm = float(np.linalg.norm(v))
    return v / norm if norm > _EPS else v


def masked_hsv_histogram_score(
    crop_rgb: np.ndarray,
    template_rgb: np.ndarray,
    fg_mask: np.ndarray,
    n_bins: int = N_HUE_BINS,
) -> float:
    fc = _hsv_histogram_vector(crop_rgb, fg_mask, n_bins)
    ft = _hsv_histogram_vector(template_rgb, fg_mask, n_bins)
    denom = float(np.linalg.norm(fc) * np.linalg.norm(ft) + _EPS)
    return float(np.dot(fc, ft) / denom)


def render_all_templates_color() -> dict[str, dict[str, np.ndarray]]:
    """class_name -> {svg_key: RGB render}. Exact copy of
    eval_tm_type_classifier.render_all_templates's rendering logic (same
    RENDER_SIZE, same diamond-mount rotation), just skipping the _to_gray
    call so the 3 color channels survive."""
    from collections import defaultdict

    from eval_tm_type_classifier import (
        RENDER_SIZE,
        TEMPLATE_TO_CLASS,
        TEMPLATES_DIR,
        TYPE_CLASS_NAMES,
        base_rotation_deg,
    )
    from polygon_recognition.polygon_ops import get_svg_manager, load_svg_templates, render_svg_template

    manager = get_svg_manager()
    load_svg_templates(TEMPLATES_DIR, manager)

    def render_key(key: str) -> np.ndarray:
        ratio = manager.get_ratio(key)
        if ratio >= 1:
            w, h = RENDER_SIZE, round(RENDER_SIZE / ratio)
        else:
            w, h = round(RENDER_SIZE * ratio), RENDER_SIZE
        bgr = render_svg_template(manager, key, w, h)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        angle = base_rotation_deg(ratio)
        if angle:
            rgb = np.array(Image.fromarray(rgb).rotate(angle, expand=True, fillcolor=(114, 114, 114)))
        return rgb

    by_class: dict[str, dict[str, np.ndarray]] = defaultdict(dict)
    for key, class_name in TEMPLATE_TO_CLASS.items():
        try:
            by_class[class_name][key] = render_key(key)
        except Exception as e:
            print(f"  skipping template {key}: {e}")

    for class_name in ("sklonovnik", "stanicnik", "radiovnik", "rychlostnik"):
        if class_name not in TYPE_CLASS_NAMES:
            continue
        subdir = Path(TEMPLATES_DIR) / class_name
        if not subdir.is_dir():
            continue
        for svg_path in sorted(subdir.glob("*.svg")):
            key = svg_path.stem
            if key in by_class[class_name]:
                continue
            try:
                by_class[class_name][key] = render_key(key)
            except Exception as e:
                print(f"  skipping template {key}: {e}")

    return by_class
