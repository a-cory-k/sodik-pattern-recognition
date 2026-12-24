"""Classical (non-neural) sign-type predictor for the annotation tool --
wraps eval_shape_filter_calibrated.py's calibrated shape filter and
background_mask_exclude.py's masked ZNCC+HOG(+Color) scoring behind a
single classify_crop_classical(crop_bgr, polygon=None, bbox=None) call,
matching annotation_tool/backend/app/inference.py's classify_crop/
_classify_tensor return shape.

TWO PATHS, chosen automatically per call:

1. POLYGON path (precise mask) -- used when the caller passes the
   detected/drawn polygon (original-image pixel coords) and the bbox it
   was cropped from. The polygon is rasterized into a real per-pixel
   mask (same technique as real_annotation_mask.py's ground-truth
   rasterization, just from a live detector/manual polygon instead of a
   database lookup -- see below for why that distinction matters).
   Classification: ZNCC=0.2/HOG=0.6/Color=0.2 (the real-mask weights,
   97.9%/97.7% on ground-truth masks -- eval_real_mask_triple_fusion_
   sweep_truehsv.py). Reject: ZNCC=0.8/HOG=0.2/Color=0.0, threshold=0.30
   (96.3% balanced, re-swept restricted to ONLY merici_jizda_1 track_id-
   verified real signs vs hard-negative junk -- eval_merici_trackid_full_
   sweep.py; only a 0.2pp gain over the prior 96.1% combo on that same
   population, within noise, not a meaningful improvement -- kept anyway
   per explicit request. That same sweep also confirmed no higher
   threshold beats this weight combo's own peak on this population).

2. FALLBACK path (template-guessed mask) -- used when no polygon is
   available. Classification: ZNCC=0.6/HOG=0.4, no color (92.5% --
   eval_shape_filter_calibrated.py). Reject: size-bucketed threshold
   (94.8% -- shape_filter_results.md's "Size-bucketed reject
   threshold" section).

IMPORTANT CORRECTION (this file previously claimed the polygon path was
impossible -- it isn't; the earlier reasoning conflated "database
ground-truth lookup" with "any precise mask," but the object detector /
manual-draw polygon is a different, always-available source of a
precise per-crop mask that needs no lookup at all):

The polygon path's 97.9%/96.6% numbers were measured using VERIFIED
GROUND-TRUTH polygons (from the annotation database), not the live
object detector's own predicted polygon. The detector's polygon is a
machine prediction with its own error, not verified truth -- real
accuracy with it has NOT been separately measured and is expected to
sit somewhere between the fallback path's numbers (92.5%/94.8%) and the
ground-truth ceiling (97.9%/96.6%), not necessarily at the ceiling
itself. Treat the polygon-path numbers in this file as the validated
upper bound for what precise-mask scoring can achieve, not a guarantee
of what this specific integration delivers in production.

COVERAGE GAP -- this pipeline only has SVG templates for the 14 classes
in eval_tm_type_classifier.TYPE_CLASS_NAMES. It cannot predict
kilometrovnik, station_name, or rychlostnik (photo-only reference
classes the neural checkpoint was retrained on 2026-08-17/09-08) -- those
three will never appear in all_scores or as category_name here.

Usage: python classical_predictor.py <image_path>  (smoke test on one crop, fallback path only)
"""

import sys
import time
from pathlib import Path

import cv2
import numpy as np

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from eval_tm_type_classifier import TYPE_CLASS_NAMES, build_test_set, render_all_templates  # noqa: E402
from eval_gradient_vs_zncc import MARGIN_PX, STEP  # noqa: E402
from background_mask_exclude import masked_zncc_score, masked_hog_score, foreground_mask_for_template  # noqa: E402
from color_scorer import masked_hsv_color_score, render_all_templates_color  # noqa: E402
from eval_shape_filter_calibrated import calibrate_bands, shape_ok_calibrated  # noqa: E402
from gaussian_hog_scorer import masked_hog_score_gaussian  # noqa: E402

# fallback path (template-guessed mask) -- 92.5% classification, 94.8% reject
# on junk_crops_diverse; re-calibrated on realistic hard-negative junk from
# real footage (eval_small_crop_floor_sweep.py) -- see REJECT_SMALL_FLOOR
FALLBACK_ZNCC, FALLBACK_HOG = 0.60, 0.40
REJECT_SIZE_SPLIT = 32   # px, shorter side
REJECT_THRESHOLD = 0.40  # applied to crops >= REJECT_SIZE_SPLIT
REJECT_SMALL_FLOOR = 0.34  # applied to crops < REJECT_SIZE_SPLIT (not just "not the -2.0 sentinel")

# polygon path (real per-pixel mask) -- 97.9%/97.7% classification, 96.6% reject
REAL_ZNCC, REAL_HOG, REAL_COLOR = 0.20, 0.60, 0.20
# Reject weights/threshold re-swept restricted to ONLY merici_jizda_1
# track_id-verified real signs (709 crops) vs hard-negative junk (2235
# crops) -- eval_merici_trackid_full_sweep.py. This combo (drop color, add
# HOG) scored 96.3% vs. the previous combo's 96.1% on that same population
# -- a 0.2pp gain, i.e. within noise, NOT a meaningful improvement. The
# same sweep also swept every threshold at the OLD weights and found 0.28
# already sat right at the balanced-accuracy peak for that combo -- a
# higher threshold is not a free win in general, this new value is just
# where the peak happens to sit for this specific weight combo.
REAL_REJECT_ZNCC, REAL_REJECT_HOG, REAL_REJECT_COLOR = 0.80, 0.20, 0.00
REAL_REJECT_THRESHOLD = 0.30

# HOG's gradient operator -- Gaussian-derivative (same operator the core
# detection pipeline uses, src/processing.py) instead of plain Sobel.
# eval_gaussian_hog_sigma_sweep.py swept sigma against REAL classification
# accuracy on 709 merici_jizda_1 track_id-verified signs: sigma=2.0 scored
# 98.3% (697/709) vs. Sobel's comparable 98.0%/97.5% depending on exact
# population -- a real but modest gain. CAVEAT, deployed anyway per
# explicit direction: this was validated for CLASSIFICATION only, on
# ground-truth masks. It has NOT been re-run through the same reject/junk
# validation suite (hard-negative footage, junk_crops_diverse) that every
# other deployed number in this file has been -- the reject weights above
# (REAL_REJECT_*) were calibrated against Sobel-based HOG, not this.
HOG_GAUSSIAN_SIGMA = 2.0

# The full set of classes this pipeline can predict -- deliberately NOT the
# annotation tool's 18-class CLASS_NAMES (inference.py): kilometrovnik,
# station_name, and rychlostnik have no SVG template here (kilometrovnik/
# station_name are photo-only reference classes; rychlostnik templates
# exist on disk but aren't in TYPE_CLASS_NAMES's mapping), so they can
# never appear in all_scores or as category_name.
CLASSICAL_CLASS_NAMES = TYPE_CLASS_NAMES

_state = None  # lazy: (templates_gray, templates_rgb, calibrated_bands) -- ~3.5s to build, cached after first call


def _get_state():
    global _state
    if _state is None:
        templates_gray = render_all_templates()
        templates_rgb = render_all_templates_color()
        test_by_class = build_test_set()
        bands = calibrate_bands(test_by_class)
        _state = (templates_gray, templates_rgb, bands)
    return _state


def warm_up() -> None:
    """Forces the lazy state to build now, so the first real request isn't
    the one that eats the ~3.5s setup cost. Call this once at server
    startup, not per-request."""
    _get_state()


def polygon_to_mask(polygon: np.ndarray, bbox: tuple[int, int, int, int], crop_shape: tuple[int, int]) -> np.ndarray:
    """Rasterizes a polygon (Nx2, ORIGINAL-image pixel coords) into a
    boolean mask in CROP-local coordinates. Same technique as real_
    annotation_mask.py's ground-truth rasterization -- just fed a live
    detected/drawn polygon instead of a database segmentation.

    bbox: (x0, y0, x1, y1) in original-image coords, the box the crop
    was sliced from (inference.py's _quad_to_bbox output).
    """
    x0, y0, x1, y1 = bbox
    height, width = crop_shape
    scale_x = width / max(1, x1 - x0)
    scale_y = height / max(1, y1 - y0)

    pts = np.asarray(polygon, dtype=np.float64).copy()
    pts[:, 0] = (pts[:, 0] - x0) * scale_x
    pts[:, 1] = (pts[:, 1] - y0) * scale_y

    mask = np.zeros((height, width), dtype=np.uint8)
    cv2.fillPoly(mask, [pts.astype(np.int32)], 255)
    return mask.astype(bool)


def _classify_fallback(crop_bgr: np.ndarray, margin: int, step: int, reject_threshold: float | None) -> dict:
    """Template-guessed mask, no color -- 92.5% classification / 94.8% reject."""
    templates_gray, _templates_rgb, bands = _get_state()
    crop_gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    height, width = crop_gray.shape[:2]
    crop_ratio = width / height

    all_scores: dict[str, float] = {}
    for class_name, templates in templates_gray.items():
        class_best = -2.0
        for template_gray in templates.values():
            t_h, t_w = template_gray.shape[:2]
            if not shape_ok_calibrated(crop_ratio, class_name, t_w / t_h, bands):
                continue
            resized = cv2.resize(template_gray, (width, height), interpolation=cv2.INTER_AREA)
            fg = foreground_mask_for_template(resized)
            z = masked_zncc_score(crop_gray, resized, fg, margin_px=margin, step=step)
            h = masked_hog_score(crop_gray, resized, fg)
            s = FALLBACK_ZNCC * z + FALLBACK_HOG * h
            if s > class_best:
                class_best = s
        all_scores[class_name] = class_best

    category_name = max(all_scores, key=lambda k: all_scores[k])
    score = all_scores[category_name]

    min_side = min(width, height)
    # BUGFIX HISTORY (found via hard-negative testing on real footage,
    # shape_filter_results.md's "Hard-negative junk from real footage"
    # section): the ORIGINAL small-crop rule accepted any crop <32px
    # unconditionally -- including ones where the -2.0 sentinel meant NO
    # template even passed the shape filter (category_name was a
    # meaningless argmax tie-break). Fixing that (require score > -2.0)
    # cut false accepts from 28.0% to 18.9% on 2235 realistic hard-negative
    # crops. The REMAINING gap was small crops getting a real-but-weak
    # score (0.02-0.53) still passing unconditionally -- REJECT_SMALL_FLOOR
    # (0.34) closes most of that: 97.6% real-sign recall / 93.0%
    # junk-reject on the small-crop subset specifically (vs. 100%/34.5%
    # with no floor at all), while staying below the known-good small
    # real-sign example's 0.420 score so that fix isn't undone.
    if min_side < REJECT_SIZE_SPLIT:
        floor = REJECT_SMALL_FLOOR if reject_threshold is None else reject_threshold
        is_garbage = score < floor
        reject_score = score if score > -2.0 else 0.0
    else:
        cutoff = REJECT_THRESHOLD if reject_threshold is None else reject_threshold
        is_garbage = score < cutoff
        reject_score = score

    return {
        "category_name": category_name,
        "score": round(float(score), 4),
        "is_garbage": bool(is_garbage),
        "reject_score": round(float(reject_score), 4),
        "all_scores": {k: round(float(v), 4) for k, v in all_scores.items()},
        "mask_source": "template_guessed",
    }


def _classify_with_polygon(
    crop_bgr: np.ndarray, real_mask: np.ndarray, margin: int, step: int, reject_threshold: float | None
) -> dict:
    """Real per-pixel mask (from the detector/manual polygon), with color --
    97.9%/97.7% classification / 96.6% reject, measured on VERIFIED ground
    truth masks (see module docstring -- real accuracy with a DETECTED
    polygon instead of verified truth has not been separately measured)."""
    templates_gray, templates_rgb, bands = _get_state()
    crop_gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    height, width = crop_gray.shape[:2]
    crop_ratio = width / height

    all_scores: dict[str, float] = {}
    reject_best = -2.0
    for class_name, gray_templates in templates_gray.items():
        rgb_templates = templates_rgb[class_name]
        class_best = -2.0
        for key, template_gray in gray_templates.items():
            t_h, t_w = template_gray.shape[:2]
            if not shape_ok_calibrated(crop_ratio, class_name, t_w / t_h, bands):
                continue
            resized_gray = cv2.resize(template_gray, (width, height), interpolation=cv2.INTER_AREA)
            resized_rgb = cv2.resize(rgb_templates[key], (width, height), interpolation=cv2.INTER_AREA)
            z = masked_zncc_score(crop_gray, resized_gray, real_mask, margin_px=margin, step=step)
            h = masked_hog_score_gaussian(crop_gray, resized_gray, real_mask, HOG_GAUSSIAN_SIGMA)
            c = masked_hsv_color_score(crop_rgb, resized_rgb, real_mask)

            s_class = REAL_ZNCC * z + REAL_HOG * h + REAL_COLOR * c
            if s_class > class_best:
                class_best = s_class

            s_reject = REAL_REJECT_ZNCC * z + REAL_REJECT_HOG * h + REAL_REJECT_COLOR * c
            if s_reject > reject_best:
                reject_best = s_reject
        all_scores[class_name] = class_best

    category_name = max(all_scores, key=lambda k: all_scores[k])
    score = all_scores[category_name]
    cutoff = REAL_REJECT_THRESHOLD if reject_threshold is None else reject_threshold
    is_garbage = reject_best < cutoff

    return {
        "category_name": category_name,
        "score": round(float(score), 4),
        "is_garbage": bool(is_garbage),
        "reject_score": round(float(reject_best), 4),
        "all_scores": {k: round(float(v), 4) for k, v in all_scores.items()},
        "mask_source": "polygon",
    }


def classify_crop_classical(
    crop_bgr: np.ndarray,
    polygon: np.ndarray | None = None,
    bbox: tuple[int, int, int, int] | None = None,
    margin: int = MARGIN_PX,
    step: int = STEP,
    reject_threshold: float | None = None,
) -> dict:
    """Same return shape as inference.py's classify_crop/_classify_tensor,
    plus a "mask_source" field ("polygon" or "template_guessed") so
    callers/logs can tell which path ran:
    {"category_name": str, "score": float, "is_garbage": bool,
     "reject_score": float, "all_scores": {name: float}, "mask_source": str}

    polygon: Nx2 array, ORIGINAL-image pixel coords (the detector's or a
    manually-drawn quad) -- pass this (with bbox) to use the real-mask
    path. Omit both to use the fallback (template-guessed) path.
    bbox: (x0, y0, x1, y1) in original-image coords, the box crop_bgr was
    sliced from. Required if polygon is given.

    reject_threshold: None (default) uses the three separately-calibrated
    is_garbage cutoffs (REJECT_SMALL_FLOOR=0.34 / REJECT_THRESHOLD=0.40 /
    REAL_REJECT_THRESHOLD=0.28 -- the combination validated at 96.4% on
    realistic hard-negative junk, see shape_filter_results.md). Passing a
    value (0-1 scale) OVERRIDES all three uniformly with that one number --
    a manual knob for live experimentation, not a calibrated result. Since
    all three defaults sit below 0.5, an override of 0.5 is a STRICTER
    setting than the validated default in every bucket, not an improvement
    -- it trades away real-sign recall for (per eval_large_crop_sweep_
    hard_negative.py's full sweep) no measured gain in junk-rejection on
    the large-crop bucket, where 0.40 was already confirmed optimal.

    score/all_scores are fused ZNCC+HOG(+Color) values (roughly in
    [-1, 1]), NOT calibrated probabilities like the neural path's softmax
    output -- don't compare magnitudes directly across the two model types.
    """
    if polygon is not None and bbox is not None:
        height, width = crop_bgr.shape[:2]
        real_mask = polygon_to_mask(polygon, bbox, (height, width))
        if real_mask.any():
            return _classify_with_polygon(crop_bgr, real_mask, margin, step, reject_threshold)
        # degenerate polygon (rasterized to nothing) -- fall through

    return _classify_fallback(crop_bgr, margin, step, reject_threshold)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python classical_predictor.py <image_path>")
        sys.exit(1)

    crop_bgr = cv2.imread(sys.argv[1])
    if crop_bgr is None:
        print(f"Could not read {sys.argv[1]}")
        sys.exit(1)

    print("Warming up (one-time template render + calibration)...")
    t0 = time.time()
    warm_up()
    print(f"  {time.time() - t0:.2f}s")

    t0 = time.time()
    result = classify_crop_classical(crop_bgr)  # fallback path -- no polygon in this smoke test
    dt = time.time() - t0
    print(f"\nPredicted: {result['category_name']}  (score={result['score']:.3f})")
    print(f"is_garbage={result['is_garbage']}  reject_score={result['reject_score']}  mask_source={result['mask_source']}")
    print(f"Time: {dt*1000:.1f}ms")
    print("\nAll scores:")
    for name, s in sorted(result["all_scores"].items(), key=lambda kv: -kv[1]):
        print(f"  {name:30s} {s:6.3f}")
