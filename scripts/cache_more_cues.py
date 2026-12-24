"""Second cue cache: template-matching measures beyond ZNCC / HOG / colour.
Same crops, same shape-filter survivors, same order as cache_extra_cues.py,
so the two caches can be merged column-wise.

  census    fraction of equal 3x3 census bits inside the mask (illumination-invariant local order)
  chamfer   -(mean edge distance crop<->template)/diagonal (contour shape, symmetric)
  ssim      mean masked structural similarity
  nmi       normalised mutual information of grey levels inside the mask
  zncc_blur ZNCC after Gaussian blur sigma=1.5 of both images (tolerates misregistration)
  bbs       Best-Buddies Similarity (Oron et al. 2018) on 3x3 patches + position, 24x24 grid

Usage: DYLD_LIBRARY_PATH=/opt/homebrew/lib uv run python scripts/cache_more_cues.py OUT.pkl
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
from background_mask_exclude import masked_zncc_score  # noqa: E402
from color_scorer import render_all_templates_color  # noqa: E402
from eval_combined_real_mask_shape_filter import has_real_coverage  # noqa: E402
from eval_gradient_vs_zncc import MARGIN_PX, MAX_PER_CLASS, STEP  # noqa: E402
from eval_shape_filter_calibrated import calibrate_bands, shape_ok_calibrated  # noqa: E402
from eval_tm_type_classifier import SEED, build_test_set, render_all_templates  # noqa: E402
from real_annotation_mask import real_foreground_mask  # noqa: E402

CUES = ["census", "chamfer", "ssim", "nmi", "zncc_blur", "bbs"]
_STATE: dict = {}
_NEIGH = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


def census_bits(gray_f):
    p = np.pad(gray_f, 1, mode="edge")
    h, w = gray_f.shape
    return np.stack([p[1 + dy:1 + dy + h, 1 + dx:1 + dx + w] > gray_f for dy, dx in _NEIGH])


def census_score(a, b, mask):
    ba, bb = census_bits(cv2.GaussianBlur(a.astype(np.float32), (0, 0), 1.0)), census_bits(cv2.GaussianBlur(b.astype(np.float32), (0, 0), 1.0))
    return float((ba == bb)[:, mask].mean()) if mask.any() else 0.0


def chamfer_score(a, b, mask):
    def edges(g):
        g = cv2.GaussianBlur(g, (0, 0), 1.0)
        med = float(np.median(g))
        return cv2.Canny(g, 0.66 * med, 1.33 * med) > 0

    ea, eb = edges(a) & mask, edges(b) & mask
    diag = float(np.hypot(*a.shape))
    if not ea.any() or not eb.any():
        return -1.0
    dt_a = cv2.distanceTransform((~ea).astype(np.uint8), cv2.DIST_L2, 3)
    dt_b = cv2.distanceTransform((~eb).astype(np.uint8), cv2.DIST_L2, 3)
    return -float((dt_a[eb].mean() + dt_b[ea].mean()) / 2 / diag)


def ssim_score(a, b, mask):
    a, b = a.astype(np.float32), b.astype(np.float32)
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    blur = lambda x: cv2.GaussianBlur(x, (0, 0), 1.5)
    ma, mb = blur(a), blur(b)
    va, vb, cov = blur(a * a) - ma * ma, blur(b * b) - mb * mb, blur(a * b) - ma * mb
    s = ((2 * ma * mb + c1) * (2 * cov + c2)) / ((ma * ma + mb * mb + c1) * (va + vb + c2))
    return float(s[mask].mean()) if mask.any() else 0.0


def nmi_score(a, b, mask, bins=16):
    if mask.sum() < 4:
        return 0.0
    ja, jb = (a[mask] // (256 // bins)).astype(int), (b[mask] // (256 // bins)).astype(int)
    joint = np.bincount(ja * bins + jb, minlength=bins * bins).reshape(bins, bins).astype(np.float64)
    joint /= joint.sum()

    def ent(p):
        p = p[p > 0]
        return float(-(p * np.log(p)).sum())

    hab = ent(joint.ravel())
    return (ent(joint.sum(1)) + ent(joint.sum(0))) / hab if hab > 0 else 0.0


def bbs_score(a, b, mask, side=24):
    ra = cv2.resize(a, (side, side), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    rb = cv2.resize(b, (side, side), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    rm = cv2.resize(mask.astype(np.uint8), (side, side), interpolation=cv2.INTER_NEAREST) > 0
    if rm.sum() < 4:
        return 0.0

    def patches(img):
        p = np.pad(img, 1, mode="edge")
        feats = [p[dy:dy + side, dx:dx + side] for dy in range(3) for dx in range(3)]
        yy, xx = np.mgrid[0:side, 0:side] / (side - 1)
        feats += [yy.astype(np.float32), xx.astype(np.float32)]
        return np.stack(feats, -1)[rm]

    pa, pb = patches(ra), patches(rb)
    d = (pa * pa).sum(1)[:, None] + (pb * pb).sum(1)[None] - 2 * pa @ pb.T
    nn_ab, nn_ba = d.argmin(1), d.argmin(0)
    return float((nn_ba[nn_ab] == np.arange(len(pa))).mean())


def _work(item):
    class_name, path = item
    cv2.setNumThreads(1)
    gray = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2GRAY)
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
            rows.append((
                census_score(gray, g, mask),
                chamfer_score(gray, g, mask),
                ssim_score(gray, g, mask),
                nmi_score(gray, g, mask),
                masked_zncc_score(cv2.GaussianBlur(gray, (0, 0), 1.5), cv2.GaussianBlur(g, (0, 0), 1.5), mask, margin_px=MARGIN_PX, step=STEP),
                bbs_score(gray, g, mask),
            ))
        if rows:
            out[cn] = np.asarray(rows, dtype=np.float32)
    return class_name, out


def main() -> None:
    out_path = Path(sys.argv[1])
    _STATE["gray"] = render_all_templates()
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
