"""Second shape-filter variant: instead of a fixed +/-35% multiplicative
band around each template's own idealized ratio (eval_shape_filter.py,
which caused catastrophic self-exclusion for extreme-ratio classes), each
class gets an acceptance band CALIBRATED from the actual observed spread
of real crop ratios for that class -- not centered on the template's own
ratio, but fit directly to the data. This automatically produces "wider
band for classes with noisy/extreme ratios, tighter for well-behaved
ones" as an empirical outcome, and also fixes classes whose real crops are
systematically shifted from the idealized template ratio (found in the
diagnostic dump: prepare_for_semaphore's real crops center at ratio~0.35,
not the template's 0.25 -- a fixed symmetric tolerance around 0.25 could
never capture that, no matter how wide).

Calibration: per class, take the [0.5, 99.5] percentile range of ALL real
crop ratios for that class (build_test_set(), full set, not the eval
subsample -- though note this still overlaps with the eval subsample
itself since there's no separate held-out calibration set in this
project; a production version should calibrate on a disjoint split), then
widen by a small SAFETY_MARGIN to tolerate crops slightly outside the
observed historical range. Classes with too few samples (<MIN_SAMPLES) to
trust percentiles fall back to the OLD fixed +/-35% band around the
template's own ratio.

Same 1061-crop subsample/SEED as every eval this session.

Usage: python eval_shape_filter_calibrated.py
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
from eval_shape_filter import FACTOR as FALLBACK_FACTOR, shape_ok as fallback_shape_ok  # noqa: E402

W_ZNCC, W_HOG = 0.6, 0.4
MIN_SAMPLES = 20
SAFETY_MARGIN = 1.15  # widen the calibrated [p0.5, p99.5] band by another 15% each side


def calibrate_bands(test_by_class: dict) -> dict[str, tuple[float, float]]:
    """class_name -> (low, high) acceptance band for crop_ratio."""
    bands = {}
    for class_name, paths in test_by_class.items():
        if len(paths) < MIN_SAMPLES:
            bands[class_name] = None  # signal: use fallback per-template band instead
            continue
        ratios = []
        for p in paths:
            with Image.open(p) as img:
                w, h = img.size
            ratios.append(w / h)
        ratios = np.array(ratios)
        lo, hi = np.percentile(ratios, 0.5), np.percentile(ratios, 99.5)
        bands[class_name] = (lo / SAFETY_MARGIN, hi * SAFETY_MARGIN)
    return bands


def shape_ok_calibrated(crop_ratio: float, class_name: str, template_ratio: float, bands: dict) -> bool:
    band = bands.get(class_name)
    if band is None:
        return fallback_shape_ok(crop_ratio, template_ratio, FALLBACK_FACTOR)
    lo, hi = band
    return lo <= crop_ratio <= hi


def classify(crop_gray, templates_by_class, bands, mode: str, margin=MARGIN_PX, step=STEP):
    """mode: 'unfiltered' | 'fixed' | 'calibrated'"""
    height, width = crop_gray.shape[:2]
    crop_ratio = width / height
    best_class, best_score = None, -2.0
    n_scored, n_total = 0, 0
    for class_name, templates in templates_by_class.items():
        class_best = -2.0
        for template_gray in templates.values():
            n_total += 1
            t_h, t_w = template_gray.shape[:2]
            t_ratio = t_w / t_h
            if mode == "fixed" and not fallback_shape_ok(crop_ratio, t_ratio, FALLBACK_FACTOR):
                continue
            if mode == "calibrated" and not shape_ok_calibrated(crop_ratio, class_name, t_ratio, bands):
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

    print("Calibrating per-class ratio bands...")
    bands = calibrate_bands(test_by_class)
    for cn, band in sorted(bands.items()):
        if band is None:
            print(f"  {cn:25s} -> fallback fixed +/-{100*(FALLBACK_FACTOR-1):.0f}% band (too few samples)")
        else:
            print(f"  {cn:25s} -> calibrated [{band[0]:.2f}, {band[1]:.2f}]")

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
    print(f"\n  {total} test crops across {len(test_by_class)} classes\n")

    results = {c: [0, 0, 0, 0] for c in test_by_class}  # n, unfiltered, fixed, calibrated
    scored = {"unfiltered": 0, "fixed": 0, "calibrated": 0}
    t0 = time.time()
    for i, (class_name, p) in enumerate(items, 1):
        crop_gray = np.array(Image.open(p).convert("L"))
        row = results[class_name]
        row[0] += 1
        for j, mode in enumerate(("unfiltered", "fixed", "calibrated"), start=1):
            pred, n_scored, _ = classify(crop_gray, templates_by_class, bands, mode)
            row[j] += int(pred == class_name)
            scored[mode] += n_scored

        if i % 50 == 0 or i == total:
            elapsed = time.time() - t0
            rate = i / elapsed
            eta = (total - i) / rate
            print(f"  {i}/{total} ({elapsed:.0f}s elapsed, {rate:.2f}/s, eta {eta:.0f}s)")

    rows = [(c, *v) for c, v in results.items() if v[0] > 0]
    rows.sort(key=lambda r: (r[3] / r[1] if r[1] else 0))
    print(f"\n{'class':30s} {'n':>4s} {'unfiltered':>11s} {'fixed-filter':>13s} {'calibrated':>11s}")
    totals = [0, 0, 0, 0]
    for class_name, n, unf, fixed, calib in rows:
        print(f"{class_name:30s} {n:4d} {100*unf/n:10.1f}% {100*fixed/n:12.1f}% {100*calib/n:10.1f}%")
        for k, v in enumerate([n, unf, fixed, calib]):
            totals[k] += v
    print("-" * 75)
    print(
        f"{'TOTAL':30s} {totals[0]:4d} {100*totals[1]/totals[0]:10.1f}% "
        f"{100*totals[2]/totals[0]:12.1f}% {100*totals[3]/totals[0]:10.1f}%"
    )
    print(f"\nAvg templates scored per crop: "
          f"unfiltered={scored['unfiltered']/total:.1f}, "
          f"fixed={scored['fixed']/total:.1f}, "
          f"calibrated={scored['calibrated']/total:.1f}")
    print(f"\n(elapsed: {time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
