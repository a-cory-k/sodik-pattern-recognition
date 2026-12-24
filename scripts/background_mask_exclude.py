"""Masked scorers that EXCLUDE the template's background region from the
score computation entirely, rather than filling it with a matching value
(background_whiteout.py's approach, which was found to backfire -- filling
manufactures a perfectly-correlating region that inflates every template's
score under a whole-image average, worse for templates whose background
covers more of the frame).

Here, background pixels (detected the same way, via flood-fill from the
template's corners) simply never enter the mean/std/correlation at all --
for both the template and the crop, at every shift of the small-margin
search. This is a different operation, not a parameter tweak on the filled
version.
"""

import sys
from pathlib import Path

import cv2
import numpy as np

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))
from background_whiteout import background_mask  # noqa: E402
from eval_hog_scorer import N_BINS, N_CELLS  # noqa: E402
from eval_gradient_vs_zncc import _grad_uv  # noqa: E402

_EPS = 1e-6


def masked_gradient_score(
    crop_gray: np.ndarray,
    template_gray: np.ndarray,
    fg_mask: np.ndarray,
    margin_px: int = 1,
    step: int = 1,
) -> float:
    """Same idea as eval_gradient_vs_zncc's _score_gradient_single (compares
    gradient direction only at the template's own edge pixels), but the
    point set is additionally restricted to fg_mask -- combines the existing
    edge-selection mask (ignore flat regions) with the background-exclusion
    mask (ignore real-world corner noise): only points that are BOTH an
    edge AND inside the sign region take part."""
    height, width = crop_gray.shape[:2]
    t_gx, t_gy, t_mag = _grad_uv(template_gray.astype(np.float32))
    if t_mag.max() <= _EPS:
        return -1.0
    edge_mask = t_mag > max(float(t_mag.mean()), _EPS)
    mask = edge_mask & fg_mask
    if not np.any(mask):
        return -1.0
    t_ux = t_gx[mask] / (t_mag[mask] + _EPS)
    t_uy = t_gy[mask] / (t_mag[mask] + _EPS)

    margin = int(margin_px)
    search = cv2.copyMakeBorder(crop_gray, margin, margin, margin, margin, cv2.BORDER_REPLICATE)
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


def masked_zncc_score(
    crop_gray: np.ndarray,
    template_gray: np.ndarray,
    fg_mask: np.ndarray,
    margin_px: int = 1,
    step: int = 1,
) -> float:
    """ZNCC computed only over fg_mask==True (foreground/sign) pixels --
    background pixels never enter the mean/std/correlation, for either
    image, at any shift of the small-margin search."""
    height, width = crop_gray.shape[:2]
    if not np.any(fg_mask):
        return -1.0
    t_vals = template_gray.astype(np.float32)[fg_mask]
    t_mu, t_sigma = float(t_vals.mean()), float(t_vals.std())
    if t_sigma < _EPS:
        return -1.0
    t_z = (t_vals - t_mu) / t_sigma

    margin = int(margin_px)
    search = cv2.copyMakeBorder(crop_gray, margin, margin, margin, margin, cv2.BORDER_REPLICATE)
    best = -1.0
    for dy in range(0, 2 * margin + 1, step):
        for dx in range(0, 2 * margin + 1, step):
            window = search[dy : dy + height, dx : dx + width]
            c_vals = window.astype(np.float32)[fg_mask]
            c_mu, c_sigma = float(c_vals.mean()), float(c_vals.std())
            if c_sigma < _EPS:
                continue
            c_z = (c_vals - c_mu) / c_sigma
            score = float(np.mean(t_z * c_z))
            if score > best:
                best = score
    return best


def masked_hog_vector(gray_u8: np.ndarray, fg_mask: np.ndarray, n_cells: int = N_CELLS, n_bins: int = N_BINS) -> np.ndarray:
    """Same as eval_hog_scorer's _hog_vector, but background pixels
    contribute zero weight to every cell's histogram (excluded, not filled)."""
    gray = gray_u8.astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx * gx + gy * gy)
    mag = np.where(fg_mask, mag, 0.0)  # background contributes nothing
    angle = np.degrees(np.arctan2(gy, gx)) % 180.0

    h, w = gray.shape[:2]
    cell_h = max(1, h // n_cells)
    cell_w = max(1, w // n_cells)
    # np.histogram carries general-purpose overhead (bin-edge validation,
    # sorting) that dominates this function's runtime for a fixed 9-bin
    # weighted case (profiled: 63% of classify_crop_classical's total
    # time). A bincount-based histogram computes the identical binning
    # (verified numerically equivalent, atol=1e-4, against np.histogram's
    # bins=n_bins/range=(0,180) convention) with far less overhead.
    bin_width = 180.0 / n_bins
    bin_idx_full = np.minimum((angle / bin_width).astype(np.intp), n_bins - 1)
    feats = []
    for cy in range(n_cells):
        y0 = cy * cell_h
        y1 = h if cy == n_cells - 1 else (cy + 1) * cell_h
        for cx in range(n_cells):
            x0 = cx * cell_w
            x1 = w if cx == n_cells - 1 else (cx + 1) * cell_w
            cell_mag = mag[y0:y1, x0:x1]
            cell_idx = bin_idx_full[y0:y1, x0:x1]
            hist = np.bincount(cell_idx.ravel(), weights=cell_mag.ravel(), minlength=n_bins)
            hist = hist / (np.linalg.norm(hist) + _EPS)
            feats.append(hist)
    return np.concatenate(feats).astype(np.float32)


def masked_hog_score(crop_gray: np.ndarray, template_gray: np.ndarray, fg_mask: np.ndarray) -> float:
    fc = masked_hog_vector(crop_gray, fg_mask)
    ft = masked_hog_vector(template_gray, fg_mask)
    denom = float(np.linalg.norm(fc) * np.linalg.norm(ft) + _EPS)
    return float(np.dot(fc, ft) / denom)


def foreground_mask_for_template(template_gray: np.ndarray) -> np.ndarray:
    """True = sign/foreground (the inverse of background_mask's background=True)."""
    return ~background_mask(template_gray)
