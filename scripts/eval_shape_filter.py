"""Tests a shape pre-filter on top of the best masked fusion (ZNCC=0.6,
HOG=0.4): before scoring a crop against a class's templates, skip any
template whose own aspect ratio (width/height of its rendered array,
before resizing to match the crop) is too different from the CROP's own
aspect ratio. This is free information already sitting unused -- crops are
pre-cropped tight to the annotated bbox, so a crop's own w/h ratio is
already a strong shape signal (diamond vs wide rectangle vs narrow bar),
no new geometry detection needed.

Per-class template ratios (checked first):
  9 classes are pure diamonds, ratio exactly 1.0, 45deg-rotated:
    begin_elevated_electricity, lift_pantograf, no_electricity,
    prepare_low_electricity, prepare_turn_off_electricity,
    put_down_pantograf, turn_off_electricity, turn_on_electricity,
    way_prohibited
  5 classes are wide/narrow rectangles, unrotated:
    end_of_platform (1.5), prepare_for_semaphore (0.25),
    sign_before_stop (4.9)
  3 classes (radiovnik, sklonovnik, stanicnik) have BOTH a diamond-ish
  variant AND a rectangular variant depending on the printed value --
  filtering must allow a crop to match either shape for these classes.

Tolerance: template accepted if crop_ratio is within FACTOR of the
template's own ratio (multiplicative, symmetric in log-space) -- cleanly
separates the ~1.0 diamond cluster from the ~1.4-1.6 cluster from the
0.25/4.9 extremes, per eval_shape_filter's ratio dump.

Same 1061-crop subsample/SEED as every eval this session.

Usage: python eval_shape_filter.py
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

W_ZNCC, W_HOG = 0.6, 0.4
FACTOR = 1.35  # accept if crop_ratio in [template_ratio/FACTOR, template_ratio*FACTOR]


def shape_ok(crop_ratio: float, template_ratio: float, factor: float = FACTOR) -> bool:
    return (template_ratio / factor) <= crop_ratio <= (template_ratio * factor)


def classify(crop_gray, templates_by_class, use_filter: bool, margin=MARGIN_PX, step=STEP):
    height, width = crop_gray.shape[:2]
    crop_ratio = width / height
    best_class, best_score = None, -2.0
    n_scored, n_total = 0, 0
    for class_name, templates in templates_by_class.items():
        class_best = -2.0
        for template_gray in templates.values():
            n_total += 1
            t_h, t_w = template_gray.shape[:2]
            if use_filter and not shape_ok(crop_ratio, t_w / t_h):
                continue
            n_scored += 1
            resized = cv2.resize(template_gray, (width, height), interpolation=cv2.INTER_AREA)
            fg = foreground_mask_for_template(resized)
            z = masked_zncc_score(crop_gray, resized, fg, margin_px=margin, step=step)
            h = masked_hog_score(crop_gray, resized, fg)
            s = W_ZNCC * z + W_HOG * h
            if s > class_best:
                class_best = s
        if class_best > best_score:
            best_score, best_class = class_best, class_name
    return best_class, n_scored, n_total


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
    print(f"  {total} test crops across {len(test_by_class)} classes\n")

    results = {c: [0, 0, 0] for c in test_by_class}  # n, unfiltered_correct, filtered_correct
    templates_scored = [0, 0]  # unfiltered_total, filtered_total (sum across all items)
    t0 = time.time()
    for i, (class_name, p) in enumerate(items, 1):
        crop_gray = np.array(Image.open(p).convert("L"))
        pred_unf, n_scored_unf, _ = classify(crop_gray, templates_by_class, use_filter=False)
        pred_filt, n_scored_filt, _ = classify(crop_gray, templates_by_class, use_filter=True)

        row = results[class_name]
        row[0] += 1
        row[1] += int(pred_unf == class_name)
        row[2] += int(pred_filt == class_name)
        templates_scored[0] += n_scored_unf
        templates_scored[1] += n_scored_filt

        if i % 50 == 0 or i == total:
            elapsed = time.time() - t0
            rate = i / elapsed
            eta = (total - i) / rate
            print(f"  {i}/{total} ({elapsed:.0f}s elapsed, {rate:.2f}/s, eta {eta:.0f}s)")

    rows = [(c, *v) for c, v in results.items() if v[0] > 0]
    rows.sort(key=lambda r: (r[2] / r[1] if r[1] else 0))
    print(f"\n{'class':30s} {'n':>4s} {'unfiltered':>11s} {'shape-filtered':>15s}")
    totals = [0, 0, 0]
    for class_name, n, unf, filt in rows:
        print(f"{class_name:30s} {n:4d} {100*unf/n:10.1f}% {100*filt/n:14.1f}%")
        totals[0] += n
        totals[1] += unf
        totals[2] += filt
    print("-" * 65)
    print(
        f"{'TOTAL':30s} {totals[0]:4d} {100*totals[1]/totals[0]:10.1f}% "
        f"{100*totals[2]/totals[0]:14.1f}%"
    )
    print(f"\nAvg templates scored per crop: unfiltered={templates_scored[0]/total:.1f}, "
          f"shape-filtered={templates_scored[1]/total:.1f} "
          f"({100*(1 - templates_scored[1]/templates_scored[0]):.0f}% fewer)")
    print(f"\n(elapsed: {time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
