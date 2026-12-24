"""Combines the two independent, previously-unstacked improvements found
this session:
  1. Real annotation-polygon mask (real_annotation_mask.py) instead of the
     template-guessed flood-fill mask (background_mask_exclude.py), for
     ZNCC+HOG scoring.
  2. Calibrated per-class shape filter (eval_shape_filter_calibrated.py),
     restricting candidate templates by the crop's own aspect ratio.

Tests all 4 combinations (mask source x filter on/off) on the IDENTICAL
709-crop subset that actually has real annotation coverage (no fallback
dilution, same fairness fix as eval_all_methods_real_mask.py), so every
row is directly comparable.

Same 1061-crop subsample/SEED as every eval this session, restricted to
the real-annotation-covered items.

Usage: python eval_combined_real_mask_shape_filter.py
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
from eval_gradient_vs_zncc import MARGIN_PX, STEP, MAX_PER_CLASS  # noqa: E402
from background_mask_exclude import masked_zncc_score, masked_hog_score, foreground_mask_for_template  # noqa: E402
from eval_shape_filter_calibrated import calibrate_bands, shape_ok_calibrated  # noqa: E402
from real_annotation_mask import real_foreground_mask, _load_lookup, FRAME_TRACK_RE  # noqa: E402

W_ZNCC, W_HOG = 0.6, 0.4
COMBOS = [
    ("tmpl", False),
    ("tmpl", True),
    ("real", False),
    ("real", True),
]


def has_real_coverage(path: Path) -> bool:
    m = FRAME_TRACK_RE.match(path.name)
    if not m or m.group(1) != "merici_jizda_1":
        return False
    frame_idx, track_id = int(m.group(2)), int(m.group(3))
    return (frame_idx, track_id) in _load_lookup()


def classify(crop_gray, real_mask, templates_by_class, bands, mask_source: str, use_filter: bool,
             margin=MARGIN_PX, step=STEP):
    height, width = crop_gray.shape[:2]
    crop_ratio = width / height
    best_class, best_score = None, -2.0
    for class_name, templates in templates_by_class.items():
        class_best = -2.0
        for template_gray in templates.values():
            t_h, t_w = template_gray.shape[:2]
            if use_filter and not shape_ok_calibrated(crop_ratio, class_name, t_w / t_h, bands):
                continue
            resized = cv2.resize(template_gray, (width, height), interpolation=cv2.INTER_AREA)
            tmpl_mask = foreground_mask_for_template(resized)
            mask = real_mask if (mask_source == "real" and real_mask is not None) else tmpl_mask
            z = masked_zncc_score(crop_gray, resized, mask, margin_px=margin, step=step)
            h = masked_hog_score(crop_gray, resized, mask)
            s = W_ZNCC * z + W_HOG * h
            if s > class_best:
                class_best = s
        if class_best > best_score:
            best_score, best_class = class_best, class_name
    return best_class


def main() -> None:
    print("Rendering SVG templates...")
    templates_by_class = render_all_templates()

    print("Building test set...")
    test_by_class = build_test_set()
    bands = calibrate_bands(test_by_class)
    rng = random.Random(SEED)

    items = []
    for class_name, paths in sorted(test_by_class.items()):
        if not paths:
            continue
        if len(paths) > MAX_PER_CLASS:
            paths = rng.sample(paths, MAX_PER_CLASS)
        for p in paths:
            items.append((class_name, p))

    covered_items = [(c, p) for c, p in items if has_real_coverage(p)]
    print(f"  {len(items)} in the usual subsample; {len(covered_items)} have real annotation coverage\n")

    results = {c: {combo: [0, 0] for combo in COMBOS} for c in test_by_class}
    t0 = time.time()
    for i, (class_name, p) in enumerate(covered_items, 1):
        crop_gray = np.array(Image.open(p).convert("L"))
        real_mask = real_foreground_mask(p, crop_gray.shape[:2])
        assert real_mask is not None

        for combo in COMBOS:
            mask_source, use_filter = combo
            pred = classify(crop_gray, real_mask, templates_by_class, bands, mask_source, use_filter)
            row = results[class_name][combo]
            row[0] += 1
            row[1] += int(pred == class_name)

        if i % 20 == 0 or i == len(covered_items):
            elapsed = time.time() - t0
            rate = i / elapsed
            eta = (len(covered_items) - i) / rate
            print(f"  {i}/{len(covered_items)} ({elapsed:.0f}s elapsed, {rate:.2f}/s, eta {eta:.0f}s)")

    def label(combo):
        mask_source, use_filter = combo
        return f"{mask_source}-mask{'+filter' if use_filter else ''}"

    print(f"\n{'combo':20s} {'TOTAL acc':>10s}")
    totals = {}
    for combo in COMBOS:
        n = sum(v[combo][0] for v in results.values())
        c = sum(v[combo][1] for v in results.values())
        totals[combo] = (n, c)
        print(f"{label(combo):20s} {100 * c / n:9.1f}%  (n={n})")

    print(f"\n{'class':30s} " + " ".join(f"{label(c):>16s}" for c in COMBOS))
    rows = sorted(
        [(c, v) for c, v in results.items() if v[COMBOS[0]][0] > 0],
        key=lambda r: r[1][COMBOS[0]][1] / max(r[1][COMBOS[0]][0], 1),
    )
    for class_name, v in rows:
        n = v[COMBOS[0]][0]
        cells = " ".join(f"{100 * v[c][1] / n:15.1f}%" for c in COMBOS)
        print(f"{class_name:30s} n={n:4d}  {cells}")

    print(f"\n(elapsed: {time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
