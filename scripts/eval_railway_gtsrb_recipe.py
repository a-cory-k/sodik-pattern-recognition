"""Round 9: the GTSRB recipe (HOG cues over warped + translated templates, equal-weight z-sum) on the 709 railway crops.

Same test set, real annotation mask, calibrated shape filter and per-class template variants as
eval_real_mask_triple_fusion_sweep_truehsv.py. For every shape-filter-surviving template variant of a crop it stores a
vector of cues; analyze_railway_gtsrb_recipe.py then compares fusions offline (class score = max over its variants).

Crop, template and mask are resized to the crop's native size, then to 64x64 (both identically), so the GTSRB cue code is reused.
Usage: DYLD_LIBRARY_PATH=/opt/homebrew/lib python scripts/eval_railway_gtsrb_recipe.py OUT.pkl
"""

import multiprocessing as mp
import pickle
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np

SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS_DIR))
import gtsrb_cv_lab as L  # noqa: E402
from background_mask_exclude import masked_hog_score, masked_zncc_score  # noqa: E402
from color_scorer import masked_hsv_color_score, render_all_templates_color  # noqa: E402
from eval_combined_real_mask_shape_filter import has_real_coverage  # noqa: E402
from eval_gradient_vs_zncc import MARGIN_PX, MAX_PER_CLASS, STEP  # noqa: E402
from eval_shape_filter_calibrated import calibrate_bands, shape_ok_calibrated  # noqa: E402
from eval_tm_type_classifier import SEED, _track_group_key, build_test_set, render_all_templates  # noqa: E402
from real_annotation_mask import real_foreground_mask  # noqa: E402

S = L.S
AFFINE = L.WARPS                      # 9 affine warps (identity first)
WARPS17 = list(AFFINE) + L.TRANSL   # 9 affine + 8 translations of +-2 px
CUES = ["zncc", "hog_sobel", "color", "g4_1", "g4_9", "g4_17", "ss8_1", "ss8_9", "ss8_17", "s1_1", "s1_9", "s1_17"]
G = {}


def warp_stack(img, mask, warps, border):
    """img (S,S) float, mask (S,S) float -> arrays (W,S,S) warped by every warp tuple (about the centre)."""
    imgs, masks = [], []
    c = (S - 1) / 2
    for w in warps:
        rot, sx, sy, sh, tx, ty = (tuple(w) + (0, 0))[:6]
        R = cv2.getRotationMatrix2D((c, c), rot, 1.0)
        A = np.vstack([R, [0, 0, 1]]) @ np.array([[sx, sh, c - sx * c - sh * c], [0, sy, c - sy * c], [0, 0, 1]])
        A = A[:2].copy(); A[0, 2] += tx; A[1, 2] += ty
        imgs.append(cv2.warpAffine(img, A, (S, S), flags=cv2.INTER_LINEAR, borderValue=border))
    return np.stack(imgs)


def hog_cues(crop64, mask64, tmpl64):
    """GTSRB cues of one crop vs one template variant: dict cue -> (g_1, g_9, g_17)."""
    m1, a1 = L.grads(crop64, 1.0); m2, a2 = L.grads(crop64, 2.0)
    ts = warp_stack(tmpl64, None, WARPS17, 255)                       # (17,S,S)
    M = np.broadcast_to(mask64, ts.shape).astype(np.float32)
    tg = {}
    for sg in (1.0, 2.0):
        sk, dk = L._kernels(sg, 3.0)
        gxy = [L._gaussian_derivatives_gray(np.ascontiguousarray(t, np.float32), sk, dk) for t in ts]
        gx = np.stack([a for a, _ in gxy]); gy = np.stack([b for _, b in gxy])
        tg[sg] = (np.hypot(gx, gy), np.arctan2(gy, gx))
    out = {}
    out["g4"] = L.cos_rows(L.hog_vec(m2, a2, M, 4, False), L.hog_vec(*tg[2.0], M, 4, False))
    out["ss8"] = L.cos_rows(L.hog_vec(m2, a2, M, 8, True, True), L.hog_vec(*tg[2.0], M, 8, True, True))
    out["s1"] = L.cos_rows(L.hog_vec(m1, a1, M, 8, True), L.hog_vec(*tg[1.0], M, 8, True))
    return out   # each (17,)


def one_crop(item):
    cv2.setNumThreads(1)
    class_name, p = item
    crop_bgr = cv2.imread(str(p))
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY); rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    h, w = gray.shape
    real_mask = real_foreground_mask(p, gray.shape)
    ratio = w / h
    up = lambda im, interp=cv2.INTER_LINEAR: cv2.resize(im, (S, S), interpolation=interp)
    crop64 = up(gray.astype(np.float32))
    mask64 = up(real_mask.astype(np.uint8), cv2.INTER_NEAREST).astype(np.float32)
    rows = []
    for cn, variants in G["gray"].items():
        for key, tg in variants.items():
            th, tw = tg.shape[:2]
            if not shape_ok_calibrated(ratio, cn, tw / th, G["bands"]):
                continue
            rg = cv2.resize(tg, (w, h), interpolation=cv2.INTER_AREA)
            rr = cv2.resize(G["rgb"][cn][key], (w, h), interpolation=cv2.INTER_AREA)
            v = [masked_zncc_score(gray, rg, real_mask, margin_px=MARGIN_PX, step=STEP), masked_hog_score(gray, rg, real_mask),
                 masked_hsv_color_score(rgb, rr, real_mask)]
            hc = hog_cues(crop64, mask64, up(rg.astype(np.float32)))
            for k in ("g4", "ss8", "s1"):
                a = hc[k]
                v += [a[0], a[:9].max() if k == "s1" else a[:9].mean(), a.max() if k == "s1" else a.mean()]
            rows.append((cn, np.array(v, np.float32)))
    return str(p), class_name, _track_group_key(p), rows


if __name__ == "__main__":
    G["gray"] = render_all_templates(); G["rgb"] = render_all_templates_color()
    test_by_class = build_test_set(); G["bands"] = calibrate_bands(test_by_class)
    rng = random.Random(SEED); items = []
    for cn, paths in sorted(test_by_class.items()):
        if not paths:
            continue
        if len(paths) > MAX_PER_CLASS:
            paths = rng.sample(paths, MAX_PER_CLASS)
        items += [(cn, p) for p in paths]
    items = [(c, p) for c, p in items if has_real_coverage(p)]
    print(len(items), "covered crops", flush=True)
    res = []; t0 = time.time()
    with mp.get_context("fork").Pool(4) as pool:
        for i, r in enumerate(pool.imap(one_crop, items, chunksize=4), 1):
            res.append(r)
            if i % 50 == 0:
                print(f"{i}/{len(items)} {time.time() - t0:.0f}s", flush=True)
    pickle.dump({"cues": CUES, "res": res}, open(sys.argv[1], "wb"))
    print("saved", time.time() - t0)
