"""Parameterized variant of background_mask_exclude.masked_hog_vector /
masked_hog_score, using Gaussian-derivative gradients (same operator as
the core detection pipeline, src/processing.py) instead of Sobel, with
sigma/truncate exposed so they can be swept -- per user request, to find
out whether a different sigma actually helps classification accuracy,
rather than assuming it does because Gaussian-derivative "looks smoother."

Not a replacement for masked_hog_vector -- a separate, explicitly
parameterized function for this experiment. If a sigma is found that
measurably beats Sobel, that's the point where it would be worth
promoting into background_mask_exclude.py for real.

Usage: python gaussian_hog_scorer.py  (smoke test)
"""

import sys
from pathlib import Path

import numpy as np

SCRIPTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS_DIR.parent
SRC_DIR = REPO_ROOT / "src"
for p in (str(SCRIPTS_DIR), str(SRC_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from gradient_computation.di_zenzo import _gaussian_derivative_kernels, _gaussian_derivatives_gray  # noqa: E402
from eval_hog_scorer import N_BINS, N_CELLS  # noqa: E402

_EPS = 1e-6

# cache kernels per (sigma, truncate) -- rebuilding them per crop would
# dominate runtime otherwise, same reasoning as classical_predictor's
# lazy _get_state() cache
_kernel_cache: dict[tuple[float, float], tuple[np.ndarray, np.ndarray]] = {}


def _kernels(sigma: float, truncate: float) -> tuple[np.ndarray, np.ndarray]:
    key = (sigma, truncate)
    if key not in _kernel_cache:
        _kernel_cache[key] = _gaussian_derivative_kernels(sigma, truncate, normalize_derivatives=True)
    return _kernel_cache[key]


def masked_hog_vector_gaussian(
    gray_u8: np.ndarray,
    fg_mask: np.ndarray,
    sigma: float,
    truncate: float = 3.0,
    n_cells: int = N_CELLS,
    n_bins: int = N_BINS,
) -> np.ndarray:
    smooth_k, deriv_k = _kernels(sigma, truncate)
    gray_f32 = np.ascontiguousarray(gray_u8, dtype=np.float32)
    gx, gy = _gaussian_derivatives_gray(gray_f32, smooth_k, deriv_k)
    mag = np.sqrt(gx * gx + gy * gy)
    mag = np.where(fg_mask, mag, 0.0)
    angle = np.degrees(np.arctan2(gy, gx)) % 180.0

    h, w = gray_f32.shape[:2]
    cell_h = max(1, h // n_cells)
    cell_w = max(1, w // n_cells)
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


def masked_hog_score_gaussian(
    crop_gray: np.ndarray, template_gray: np.ndarray, fg_mask: np.ndarray, sigma: float, truncate: float = 3.0,
) -> float:
    fc = masked_hog_vector_gaussian(crop_gray, fg_mask, sigma, truncate)
    ft = masked_hog_vector_gaussian(template_gray, fg_mask, sigma, truncate)
    denom = float(np.linalg.norm(fc) * np.linalg.norm(ft) + _EPS)
    return float(np.dot(fc, ft) / denom)


if __name__ == "__main__":
    import cv2
    gray = cv2.imread("/tmp/misclass_crop_gray.png", cv2.IMREAD_GRAYSCALE)
    mask = cv2.imread("/tmp/misclass_mask.png", cv2.IMREAD_GRAYSCALE) > 0
    v = masked_hog_vector_gaussian(gray, mask, sigma=1.2247)
    print(f"vector shape={v.shape}, norm={np.linalg.norm(v):.3f}")
