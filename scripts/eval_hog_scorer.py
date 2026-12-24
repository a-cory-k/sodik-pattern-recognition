"""Test a HOG (Histogram of Oriented Gradients) similarity scorer -- from the
reading list, chosen because it pools gradient orientation into a spatial
grid of local cells (unlike the earlier gradient-direction scorer, which
averaged direction over one big unstructured point cloud and lost the fine
positional detail that separates near-identical templates like stanicnik's
digits). No external HOG library needed -- implemented directly with Sobel +
per-cell orientation histograms, since cv2.HOGDescriptor's fixed winSize/
blockSize constraints don't suit these small, varying-size crops.

Compares, on the same held-out real-crop test set (large classes subsampled
for speed, same convention as eval_gradient_vs_zncc.py):
  1. ZNCC/TM (existing baseline)
  2. HOG cosine similarity (this script)

Usage: python eval_hog_scorer.py
"""

import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))
from eval_tm_type_classifier import SEED, build_test_set, render_all_templates  # noqa: E402

SRC = Path.home() / "sodik" / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
from polygon_recognition.polygon_ops import _score_tm_single  # noqa: E402

MARGIN_PX = 1
STEP = 1
MAX_PER_CLASS = 150
N_CELLS = 4  # 4x4 spatial grid
N_BINS = 9   # unsigned orientation bins, 0-180deg -- standard HOG choice
_EPS = 1e-6


def _hog_vector(gray_u8: np.ndarray, n_cells: int = N_CELLS, n_bins: int = N_BINS) -> np.ndarray:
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


def _score_hog_single(crop_gray: np.ndarray, template_gray: np.ndarray) -> float:
    height, width = crop_gray.shape[:2]
    resized_template = cv2.resize(template_gray, (width, height), interpolation=cv2.INTER_AREA)
    fc = _hog_vector(crop_gray)
    ft = _hog_vector(resized_template)
    denom = float(np.linalg.norm(fc) * np.linalg.norm(ft) + _EPS)
    return float(np.dot(fc, ft) / denom)


def classify_both(crop_gray: np.ndarray, templates_by_class: dict) -> tuple[str, str]:
    tm_scores, hog_scores = {}, {}
    for class_name, templates in templates_by_class.items():
        tm_best, hog_best = -2.0, -2.0
        for template_gray in templates.values():
            tm_s = _score_tm_single(crop_gray, template_gray, margin_px=MARGIN_PX, step=STEP)
            if tm_s > tm_best:
                tm_best = tm_s
            hog_s = _score_hog_single(crop_gray, template_gray)
            if hog_s > hog_best:
                hog_best = hog_s
        tm_scores[class_name] = tm_best
        hog_scores[class_name] = hog_best
    return max(tm_scores, key=tm_scores.get), max(hog_scores, key=hog_scores.get)


def main() -> None:
    print("Rendering SVG templates...")
    templates_by_class = render_all_templates()

    print("Building test set...")
    test_by_class = build_test_set()
    rng = random.Random(SEED)

    items = []
    for class_name, paths in sorted(test_by_class.items()):
        if not paths:
            continue
        if len(paths) > MAX_PER_CLASS:
            paths = rng.sample(paths, MAX_PER_CLASS)
        for p in paths:
            items.append((class_name, p))
    total = len(items)
    print(f"  {total} test crops across {len(test_by_class)} classes "
          f"(classes over {MAX_PER_CLASS} subsampled for speed)")

    results = {c: [0, 0, 0] for c in test_by_class}
    t0 = time.time()
    for i, (class_name, p) in enumerate(items, 1):
        crop_gray = np.array(Image.open(p).convert("L"))
        tm_pred, hog_pred = classify_both(crop_gray, templates_by_class)
        n, tm_c, hog_c = results[class_name]
        results[class_name] = [n + 1, tm_c + int(tm_pred == class_name), hog_c + int(hog_pred == class_name)]
        if i % 100 == 0:
            elapsed = time.time() - t0
            rate = i / elapsed
            eta = (total - i) / rate
            print(f"  {i}/{total} classified ({elapsed:.0f}s elapsed, {rate:.1f}/s, eta {eta:.0f}s)")

    rows = [(c, *v) for c, v in results.items() if v[0] > 0]
    rows.sort(key=lambda r: (r[2] / r[1] if r[1] else 0))
    print(f"\n{'class':30s} {'n':>5s} {'ZNCC/TM':>10s} {'HOG':>10s}")
    tn = tc_tm = tc_hog = 0
    for class_name, n, tm_c, hog_c in rows:
        print(f"{class_name:30s} {n:5d} {100 * tm_c / n:9.1f}% {100 * hog_c / n:9.1f}%")
        tn += n
        tc_tm += tm_c
        tc_hog += hog_c
    print("-" * 58)
    print(f"{'TOTAL':30s} {tn:5d} {100 * tc_tm / tn:9.1f}% {100 * tc_hog / tn:9.1f}%")
    print(f"\n(elapsed: {time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
