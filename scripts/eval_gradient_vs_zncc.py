"""Compare the existing whitened-ZNCC/TM scorer (_score_tm_single) against a
new gradient-orientation scorer, on the exact same held-out real-crop test
set eval_tm_type_classifier.py uses -- so the two accuracy numbers are
directly comparable, computed on the identical items in the same run.

The gradient scorer is the "Aurora Vision" edge-based idea in code: instead
of correlating raw pixel intensity (which lets a big solid-color region
dominate the score), it compares the *direction* of the intensity gradient
at each of the template's own edge pixels against the corresponding pixel
in the search window -- score = mean cosine similarity of the unit gradient
vectors. This is contrast-invariant and puts weight only on edge/stroke
pixels, not flat background, which is exactly the failure mode we saw in
tm_misclassifications.png (solid-color templates winning over the correct
thin-stroke one). It's the same idea behind Steger's oriented-gradient
"shape-based matching" and Hinterstoisser's LINE2D.

Large classes (stanicnik etc.) are randomly subsampled (same SEED) to keep
runtime reasonable -- this is a comparison run, not a final accuracy report.

Usage: python eval_gradient_vs_zncc.py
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
MAX_PER_CLASS = 150  # subsample classes bigger than this, for speed
_EPS = 1e-6


def _grad_uv(gray_f32: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    gx = cv2.Sobel(gray_f32, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray_f32, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx * gx + gy * gy, dtype=np.float32)
    return gx, gy, mag


def _score_gradient_single(
    search_gx: np.ndarray,
    search_gy: np.ndarray,
    search_mag: np.ndarray,
    template_gray: np.ndarray,
    width: int,
    height: int,
    margin: int,
    step: int,
) -> float:
    resized = cv2.resize(template_gray, (width, height), interpolation=cv2.INTER_AREA).astype(np.float32)
    t_gx, t_gy, t_mag = _grad_uv(resized)
    if t_mag.max() <= _EPS:
        return -1.0
    # only the template's own edge pixels vote -- this is what makes it
    # ignore flat/background regions instead of letting them dominate
    mask = t_mag > max(float(t_mag.mean()), _EPS)
    if not np.any(mask):
        return -1.0
    t_ux = t_gx[mask] / (t_mag[mask] + _EPS)
    t_uy = t_gy[mask] / (t_mag[mask] + _EPS)

    best = -1.0
    for dy in range(0, 2 * margin + 1, step):
        for dx in range(0, 2 * margin + 1, step):
            sub_gx = search_gx[dy : dy + height, dx : dx + width][mask]
            sub_gy = search_gy[dy : dy + height, dx : dx + width][mask]
            sub_mag = search_mag[dy : dy + height, dx : dx + width][mask]
            s_ux = sub_gx / (sub_mag + _EPS)
            s_uy = sub_gy / (sub_mag + _EPS)
            score = float((t_ux * s_ux + t_uy * s_uy).mean())
            if score > best:
                best = score
    return best


def classify_both(crop_gray: np.ndarray, templates_by_class: dict, margin=MARGIN_PX, step=STEP):
    height, width = crop_gray.shape[:2]
    search_u8 = cv2.copyMakeBorder(crop_gray, margin, margin, margin, margin, cv2.BORDER_REPLICATE)
    s_gx, s_gy, s_mag = _grad_uv(search_u8.astype(np.float32))

    tm_scores, grad_scores = {}, {}
    for class_name, templates in templates_by_class.items():
        tm_best, grad_best = -2.0, -2.0
        for template_gray in templates.values():
            tm_score = _score_tm_single(crop_gray, template_gray, margin_px=margin, step=step)
            if tm_score > tm_best:
                tm_best = tm_score
            grad_score = _score_gradient_single(s_gx, s_gy, s_mag, template_gray, width, height, margin, step)
            if grad_score > grad_best:
                grad_best = grad_score
        tm_scores[class_name] = tm_best
        grad_scores[class_name] = grad_best

    tm_pred = max(tm_scores, key=tm_scores.get)
    grad_pred = max(grad_scores, key=grad_scores.get)
    return tm_pred, grad_pred


def main() -> None:
    print("Rendering SVG templates...")
    templates_by_class = render_all_templates()

    print("Building test set (same split as eval_tm_type_classifier.py)...")
    test_by_class = build_test_set()
    rng = random.Random(SEED)

    items = []  # (class_name, path)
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

    results = {c: [0, 0, 0] for c in test_by_class}  # n, tm_correct, grad_correct
    t0 = time.time()
    for i, (class_name, p) in enumerate(items, 1):
        crop_gray = np.array(Image.open(p).convert("L"))
        tm_pred, grad_pred = classify_both(crop_gray, templates_by_class)
        n, tm_c, grad_c = results[class_name]
        results[class_name] = [
            n + 1,
            tm_c + (tm_pred == class_name),
            grad_c + (grad_pred == class_name),
        ]
        if i % 100 == 0:
            elapsed = time.time() - t0
            rate = i / elapsed
            eta = (total - i) / rate
            print(f"  {i}/{total} classified ({elapsed:.0f}s elapsed, {rate:.1f}/s, eta {eta:.0f}s)")

    rows = [(c, *v) for c, v in results.items() if v[0] > 0]
    rows.sort(key=lambda r: (r[2] / r[1] if r[1] else 0))
    print(f"\n{'class':30s} {'n':>5s} {'ZNCC/TM':>10s} {'gradient':>10s}")
    tm_total_n = tm_total_c = grad_total_c = 0
    for class_name, n, tm_c, grad_c in rows:
        print(f"{class_name:30s} {n:5d} {100 * tm_c / n:9.1f}% {100 * grad_c / n:9.1f}%")
        tm_total_n += n
        tm_total_c += tm_c
        grad_total_c += grad_c
    print("-" * 62)
    print(f"{'TOTAL':30s} {tm_total_n:5d} {100 * tm_total_c / tm_total_n:9.1f}% {100 * grad_total_c / tm_total_n:9.1f}%")
    print(f"\n(elapsed: {time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
