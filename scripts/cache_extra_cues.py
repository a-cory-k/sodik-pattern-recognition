"""Compute many per-template cue scores once for the 709 annotated real crops
and cache them, so weight-free combination rules can be compared offline.

Cues per (crop, shape-surviving template), all inside the real mask:
  zncc      masked ZNCC (+-1 px shift)
  hog_s2    HOG 4x4 cells, Gaussian-derivative sigma=2 (deployed)
  hog_s1/s3 same at sigma 1 and 3          (scale space)
  hog_g2/g8 sigma=2 with 2x2 and 8x8 cells (spatial pyramid)
  color     HSV per-cell colour
  grad      masked gradient-magnitude score
  hue_hist  global HSV hue histogram score

Output: pickle {"labels": [...], "cues": [...names], "data": [per-crop dict class -> (n_templates, n_cues)]}

Usage: DYLD_LIBRARY_PATH=/opt/homebrew/lib uv run python scripts/cache_extra_cues.py OUT.pkl
"""

import multiprocessing as mp
import pickle
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from loguru import logger

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))
from background_mask_exclude import masked_gradient_score, masked_zncc_score  # noqa: E402
from color_scorer import masked_hsv_color_score, masked_hsv_histogram_score, render_all_templates_color  # noqa: E402
from eval_combined_real_mask_shape_filter import has_real_coverage  # noqa: E402
from eval_gradient_vs_zncc import MARGIN_PX, MAX_PER_CLASS, STEP  # noqa: E402
from eval_shape_filter_calibrated import calibrate_bands, shape_ok_calibrated  # noqa: E402
from eval_tm_type_classifier import SEED, build_test_set, render_all_templates  # noqa: E402
from gaussian_hog_scorer import masked_hog_score_gaussian  # noqa: E402
from real_annotation_mask import real_foreground_mask  # noqa: E402

CUES = ["zncc", "hog_s2", "hog_s1", "hog_s3", "hog_g2", "hog_g8", "color", "grad", "hue_hist"]
_STATE: dict = {}


def _hog_cells(crop, tmpl, mask, sigma, n_cells):
    from gaussian_hog_scorer import _EPS, masked_hog_vector_gaussian

    fc = masked_hog_vector_gaussian(crop, mask, sigma, n_cells=n_cells)
    ft = masked_hog_vector_gaussian(tmpl, mask, sigma, n_cells=n_cells)
    return float(np.dot(fc, ft) / (np.linalg.norm(fc) * np.linalg.norm(ft) + _EPS))


def _work(item):
    class_name, path = item
    cv2.setNumThreads(1)
    crop_bgr = cv2.imread(str(path))
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    mask = real_foreground_mask(path, gray.shape[:2])
    height, width = gray.shape[:2]
    ratio = width / height
    out = {}
    for cn, gray_templates in _STATE["gray"].items():
        rows = []
        for key, tg in gray_templates.items():
            t_h, t_w = tg.shape[:2]
            if not shape_ok_calibrated(ratio, cn, t_w / t_h, _STATE["bands"]):
                continue
            g = cv2.resize(tg, (width, height), interpolation=cv2.INTER_AREA)
            r = cv2.resize(_STATE["rgb"][cn][key], (width, height), interpolation=cv2.INTER_AREA)
            rows.append((
                masked_zncc_score(gray, g, mask, margin_px=MARGIN_PX, step=STEP),
                masked_hog_score_gaussian(gray, g, mask, 2.0),
                masked_hog_score_gaussian(gray, g, mask, 1.0),
                masked_hog_score_gaussian(gray, g, mask, 3.0),
                _hog_cells(gray, g, mask, 2.0, 2),
                _hog_cells(gray, g, mask, 2.0, 8),
                masked_hsv_color_score(rgb, r, mask),
                masked_gradient_score(gray, g, mask, margin_px=MARGIN_PX, step=STEP),
                masked_hsv_histogram_score(rgb, r, mask),
            ))
        if rows:
            out[cn] = np.asarray(rows, dtype=np.float32)
    return class_name, out


def main() -> None:
    out_path = Path(sys.argv[1])
    _STATE["gray"] = render_all_templates()
    _STATE["rgb"] = render_all_templates_color()
    test_by_class = build_test_set()
    _STATE["bands"] = calibrate_bands(test_by_class)
    rng = random.Random(SEED)
    items = []
    for class_name, paths in sorted(test_by_class.items()):
        if not paths:
            continue
        if len(paths) > MAX_PER_CLASS:
            paths = rng.sample(paths, MAX_PER_CLASS)
        items.extend((class_name, p) for p in paths)
    items = [(c, p) for c, p in items if has_real_coverage(p)]
    logger.info(f"{len(items)} crops, {len(CUES)} cues")

    t0 = time.time()
    labels, data, paths = [], [], []
    with mp.get_context("fork").Pool(4) as pool:
        for i, ((cn, per_class), (_, p)) in enumerate(zip(pool.imap(_work, items, chunksize=4), items), 1):
            labels.append(cn)
            data.append(per_class)
            paths.append(str(p))
            if i % 50 == 0:
                logger.info(f"{i}/{len(items)} ({time.time() - t0:.0f}s)")
    with open(out_path, "wb") as f:
        pickle.dump({"labels": labels, "paths": paths, "cues": CUES, "data": data}, f)
    logger.info(f"saved {out_path} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
