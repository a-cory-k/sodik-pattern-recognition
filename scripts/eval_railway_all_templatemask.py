"""Round 10: ALL real crops, no ground-truth mask (template-guessed mask, as in the deployed fallback path).

Stores per crop and per shape-filter-surviving template variant a cue vector; analyze_railway_all_templatemask.py compares fusions.
Mask of every cue = foreground of the (warped) template. Crops of classes without SVG templates (rychlostnik) are skipped.
Usage: DYLD_LIBRARY_PATH=/opt/homebrew/lib python scripts/eval_railway_all_templatemask.py OUT.pkl [real_numbers] [cheap]   (cheap = only the 4 deployed cues, no warped HOG)
"""

import multiprocessing as mp
import os
import pickle
import sys
import time
from pathlib import Path

import cv2
import numpy as np

SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS_DIR))
import gtsrb_cv_lab as L  # noqa: E402
from background_mask_exclude import foreground_mask_for_template, masked_hog_score, masked_zncc_score  # noqa: E402
from color_scorer import masked_hsv_color_score, render_all_templates_color  # noqa: E402
from eval_gradient_vs_zncc import MARGIN_PX, STEP  # noqa: E402
from eval_railway_gtsrb_recipe import WARPS17, warp_stack  # noqa: E402
from eval_shape_filter_calibrated import calibrate_bands, shape_ok_calibrated  # noqa: E402
from eval_tm_type_classifier import _track_group_key, build_test_set, render_all_templates  # noqa: E402
from gaussian_hog_scorer import masked_hog_score_gaussian  # noqa: E402

S = L.S
CUES = ["zncc", "hog_sobel", "color", "hog_gauss", "g4_1", "g4_17", "ss8_1", "ss8_17", "s1_1", "s1_17"]
ROOT = Path.home() / "Desktop" / "cropped_signs"   # tight crops: the same files build_test_set() / the shape filter use
G = {}


def hog_cues(crop64, tmpl64, mask_t):
    m1, a1 = L.grads(crop64, 1.0); m2, a2 = L.grads(crop64, 2.0)
    ts = warp_stack(tmpl64, None, WARPS17, 255)
    M = warp_stack(mask_t, None, WARPS17, 0)
    M = (M > 0.5).astype(np.float32)
    tg = {}
    for sg in (1.0, 2.0):
        sk, dk = L._kernels(sg, 3.0)
        gxy = [L._gaussian_derivatives_gray(np.ascontiguousarray(t, np.float32), sk, dk) for t in ts]
        gx = np.stack([a for a, _ in gxy]); gy = np.stack([b for _, b in gxy])
        tg[sg] = (np.hypot(gx, gy), np.arctan2(gy, gx))
    return {"g4": L.cos_rows(L.hog_vec(m2, a2, M, 4, False), L.hog_vec(*tg[2.0], M, 4, False)),
            "ss8": L.cos_rows(L.hog_vec(m2, a2, M, 8, True, True), L.hog_vec(*tg[2.0], M, 8, True, True)),
            "s1": L.cos_rows(L.hog_vec(m1, a1, M, 8, True), L.hog_vec(*tg[1.0], M, 8, True))}


def one_crop(item):
    cv2.setNumThreads(1)
    class_name, p = item
    bgr = cv2.imread(str(p))
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY); rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    h, w = gray.shape; ratio = w / h
    up = lambda im, interp=cv2.INTER_LINEAR: cv2.resize(im, (S, S), interpolation=interp)
    crop64 = up(gray.astype(np.float32))
    rows = []
    for cn, variants in G["gray"].items():
        for key, tg in variants.items():
            th, tw = tg.shape[:2]
            if not os.environ.get("NO_FILTER") and not (shape_ok_calibrated(ratio, cn, tw / th, G["bands"]) or shape_ok_calibrated(ratio, cn, tw / th, {})):   # keep what either rule keeps; filtered again in the analysis
                continue
            rg = cv2.resize(tg, (w, h), interpolation=cv2.INTER_AREA)
            rr = cv2.resize(G["rgb"][cn][key], (w, h), interpolation=cv2.INTER_AREA)
            fg = foreground_mask_for_template(rg)
            v = [masked_zncc_score(gray, rg, fg, margin_px=MARGIN_PX, step=STEP), masked_hog_score(gray, rg, fg),
                 masked_hsv_color_score(rgb, rr, fg), masked_hog_score_gaussian(gray, rg, fg, 2.0)]
            if not G.get("cheap"):   # warped-template HOG cues (expensive); the real-numbers gallery run only needs the deployed cues
                hc = hog_cues(crop64, up(rg.astype(np.float32)), up(fg.astype(np.float32)))
                for k in ("g4", "ss8", "s1"):
                    a = hc[k]
                    v += [a[0], a.max() if k == "s1" else a.mean()]
            rows.append((cn, key, np.array(v, np.float32)))
    return str(p), class_name, _track_group_key(p), min(h, w), rows


if __name__ == "__main__":
    FLAGS = set(sys.argv[2:])
    if "cheap" in FLAGS:
        G["cheap"] = True
    if "real_numbers" in FLAGS:
        # swap only the stanicnik gallery for the numbers that really occur (see make_real_number_templates.py)
        import shutil
        import tempfile
        import eval_tm_type_classifier as E
        tmp = Path(tempfile.mkdtemp(prefix="tpl_real_"))
        shutil.copytree(E.TEMPLATES_DIR, tmp / "t", ignore=shutil.ignore_patterns("stanicnik"))
        shutil.copytree(SCRIPTS_DIR.parent / "templates_real_numbers" / "stanicnik", tmp / "t" / "stanicnik")
        E.TEMPLATES_DIR = tmp / "t"
    if "add_numbers" in FLAGS:
        from real_gallery import add_real_numbers
        print("stanicnik templates:", add_real_numbers(), flush=True)
    G["gray"] = render_all_templates(); G["rgb"] = render_all_templates_color()
    G["bands"] = calibrate_bands(build_test_set())
    items = [(c, p) for c in sorted(G["gray"]) for p in sorted((ROOT / c).glob("**/*.png"))]
    only = os.environ.get("ONLY_JSON")  # score only the test crops of a ResNet result file (scores are per crop, so unchanged)
    if only:
        import json
        keep = {Path(q).resolve() for q in json.load(open(only))["test_paths"]}
        items = [(c, q) for c, q in items if q.resolve() in keep]
        assert len(items) == len(keep), f"{len(items)} of {len(keep)} test crops found"
    skip = os.environ.get("EXCEPT_JSON")  # the complement: every crop that is NOT a test crop (for choosing a recipe)
    if skip:
        import json
        drop = {Path(q).resolve() for q in json.load(open(skip))["test_paths"]}
        items = [(c, q) for c, q in items if q.resolve() not in drop]
    if only or skip:   # the shape filter must not be calibrated on test crops
        import json
        test = {Path(q).resolve() for q in json.load(open(only or skip))["test_paths"]}
        G["bands"] = calibrate_bands({c: [q for q in ps if q.resolve() not in test] for c, ps in build_test_set().items()})
    new_class = os.environ.get("ONLY_CLASS")  # score one added class only (every crop of it is test: the method has no training); the other classes keep their old scores
    if new_class:
        import json
        import eval_tm_type_classifier as E
        items = [(c, q) for c, q in items if c == new_class]
        test = {Path(q).resolve() for q in json.load(open(os.environ["SPLIT_JSON"]))["test_paths"]}
        E.TYPE_CLASS_NAMES.remove(new_class)   # build_test_set() then draws exactly the old split, so the old shape bands are reproduced
        G["bands"] = calibrate_bands({c: [q for q in ps if q.resolve() not in test] for c, ps in build_test_set().items()})
        E.TYPE_CLASS_NAMES.append(new_class)
    out = Path(sys.argv[1])
    res = pickle.load(open(out, "rb"))["res"] if out.exists() else []   # resume an interrupted run
    done = {r[0] for r in res}
    items = [(c, q) for c, q in items if str(q) not in done]
    print(len(items), "crops to do,", len(done), "already done", flush=True)

    def save():
        tmp = out.with_suffix(".tmp")
        pickle.dump({"cues": CUES[:4] if G.get("cheap") else CUES, "res": res}, open(tmp, "wb"))
        tmp.replace(out)

    t0 = time.time()
    with mp.get_context("fork").Pool(4) as pool:
        for i, r in enumerate(pool.imap(one_crop, items, chunksize=2), 1):
            res.append(r)
            if i % 50 == 0 or i == len(items):
                save()
                print(f"{i}/{len(items)} {time.time() - t0:.0f}s", flush=True)
    print("saved", time.time() - t0)
