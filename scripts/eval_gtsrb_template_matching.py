"""Template matching on the GTSRB test set (12630 crops, 43 StVO templates),
same cues and weight-free fusion rules as the railway experiments.

Per (crop, template): cues computed inside the template's own silhouette mask
  zncc, zncc_blur (sigma 1.5), hog_s2 (4x4 cells), hog_g2, hog_g8 (sigma 2), colour (HSV).
Cached as an npy [n_crops, 43, 6]; fusion rules are then evaluated offline.

Usage:
  DYLD_LIBRARY_PATH=/opt/homebrew/lib uv run python scripts/eval_gtsrb_template_matching.py \
      SVG_DIR TEST_IMAGES_DIR GT_CSV OUT_DIR [N_CROPS]
"""

import multiprocessing as mp
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from loguru import logger

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))
from background_mask_exclude import masked_zncc_score  # noqa: E402
from color_scorer import masked_hsv_color_score  # noqa: E402
from gaussian_hog_scorer import _EPS, masked_hog_score_gaussian, masked_hog_vector_gaussian  # noqa: E402
from gtsrb_inputs import load_crop, load_templates, load_test_rows  # noqa: E402

CUES = ["zncc", "zncc_blur", "hog_s2", "hog_g2", "hog_g8", "color"]
_T: dict = {}


def _hog_cells(crop, tmpl, mask, sigma, n_cells):
    fc = masked_hog_vector_gaussian(crop, mask, sigma, n_cells=n_cells)
    ft = masked_hog_vector_gaussian(tmpl, mask, sigma, n_cells=n_cells)
    return float(np.dot(fc, ft) / (np.linalg.norm(fc) * np.linalg.norm(ft) + _EPS))


def _work(row):
    cv2.setNumThreads(1)
    path, _, roi = row
    gray, rgb = load_crop(path, roi)
    blur = cv2.GaussianBlur(gray, (0, 0), 1.5)
    out = np.zeros((len(_T["gray"]), len(CUES)), np.float32)
    for k, (tg, tr, tm, tb) in enumerate(zip(_T["gray"], _T["rgb"], _T["mask"], _T["blur"])):
        out[k] = (
            masked_zncc_score(gray, tg, tm, margin_px=1, step=1),
            masked_zncc_score(blur, tb, tm, margin_px=1, step=1),
            masked_hog_score_gaussian(gray, tg, tm, 2.0),
            _hog_cells(gray, tg, tm, 2.0, 2),
            _hog_cells(gray, tg, tm, 2.0, 8),
            masked_hsv_color_score(rgb, tr, tm),
        )
    return out


def compute(svg_dir, test_dir, gt_csv, out_dir, n_crops):
    ids, tg, trgb, tm = load_templates(svg_dir)
    _T.update(gray=tg, rgb=trgb, mask=tm, blur=np.stack([cv2.GaussianBlur(g, (0, 0), 1.5) for g in tg]))
    rows = load_test_rows(test_dir, gt_csv)
    if n_crops:
        rows = rows[:n_crops]
    labels = np.array([r[1] for r in rows])
    t0 = time.time()
    with mp.get_context("fork").Pool(4) as pool:
        res = []
        for i, a in enumerate(pool.imap(_work, rows, chunksize=16), 1):
            res.append(a)
            if i % 500 == 0:
                logger.info(f"{i}/{len(rows)} ({time.time() - t0:.0f}s)")
    cues = np.stack(res)
    np.save(out_dir / "cues.npy", cues)
    np.save(out_dir / "labels.npy", labels)
    np.save(out_dir / "template_ids.npy", np.array(ids))
    np.save(out_dir / "paths.npy", np.array([str(r[0]) for r in rows]))
    logger.info(f"saved {cues.shape} in {time.time() - t0:.0f}s")


def zs(c):  # standardise each cue over the 43 templates of the same crop
    return (c - c.mean(1, keepdims=True)) / (c.std(1, keepdims=True) + 1e-9)


def report(cues, labels, ids):
    ix = {n: i for i, n in enumerate(CUES)}
    sub = lambda names: [ix[n] for n in names]
    z = zs(cues)
    n = len(labels)
    ids = np.asarray(ids)

    def acc(score):
        return 100 * float((ids[score.argmax(1)] == labels).mean())

    res = {"tuned railway weights 0.2*zncc+0.6*hog_s2+0.2*color": acc(cues[..., sub(["zncc", "hog_s2", "color"])] @ np.array([.2, .6, .2]))}
    for name in CUES:
        res[f"single: {name}"] = acc(cues[..., ix[name]])
    for name, names in {
        "z-sum zncc+hog_s2+color": ["zncc", "hog_s2", "color"],
        "z-sum zncc+hog pyramid(g2,s2,g8)+color": ["zncc", "hog_g2", "hog_s2", "hog_g8", "color"],
        "z-sum zncc_blur+hog_g8+color": ["zncc_blur", "hog_g8", "color"],
        "z-sum zncc+hog_g8+color": ["zncc", "hog_g8", "color"],
        "z-sum all 6 cues": CUES,
    }.items():
        res[name] = acc(z[..., sub(names)].sum(-1))
    print(f"\n=== GTSRB test, {n} crops, {len(ids)} classes ===")
    for k, v in res.items():
        print(f"{k:62s} {v:5.1f}%")
    best = "z-sum zncc_blur+hog_g8+color"
    pred = ids[z[..., sub(["zncc_blur", "hog_g8", "color"])].sum(-1).argmax(1)]
    per = sorted((float((pred[labels == c] == c).mean()), int(c), int((labels == c).sum())) for c in ids)
    print(f"\nweakest classes for [{best}]: " + ", ".join(f"{c} {100 * a:.0f}% (n={m})" for a, c, m in per[:8]))
    print(f"macro (per-class mean) accuracy: {100 * np.mean([a for a, _, _ in per]):.1f}%")
    conf = {}
    for t, p in zip(labels, pred):
        if t != p:
            conf[(int(t), int(p))] = conf.get((int(t), int(p)), 0) + 1
    print("top confusions (true->pred: count): " + ", ".join(f"{t}->{p}: {c}" for (t, p), c in sorted(conf.items(), key=lambda kv: -kv[1])[:10]))


if __name__ == "__main__":
    svg_dir, test_dir, gt_csv, out_dir = (Path(a) for a in sys.argv[1:5])
    n_crops = int(sys.argv[5]) if len(sys.argv) > 5 else 0
    out_dir.mkdir(parents=True, exist_ok=True)
    if not (out_dir / "cues.npy").exists():
        compute(svg_dir, test_dir, gt_csv, out_dir, n_crops)
    report(np.load(out_dir / "cues.npy"), np.load(out_dir / "labels.npy"), np.load(out_dir / "template_ids.npy"))
