"""Extra classical cues on the railway crops: the base scores of eval_railway_all_templatemask.one_crop plus, per template and over the same
17 warps, the cues tested on GTSRB (gtsrb_extra_cues.py, gtsrb_more_cues.py):
  chamfer mean/max, Gabor mean/max, colour-gradient HOG (cg_ss8, cg_g4, cg_s1), ring colour, ink topology, projection profiles, stroke width, Hu moments.

Usage: DYLD_LIBRARY_PATH=/opt/homebrew/lib uv run python scripts/eval_railway_more_cues.py dev|test OUT.pkl
  dev  = up to DEV_PER_CLASS (default 45) non-test crops per class, fixed seed (recipe choice must not use test crops)
  test = the test crops of railway_split_c16.json plus every crop of the added class (prepare_turn_off_electricity)
Templates are those the calibrated or the fallback shape rule keeps (analysis applies the calibrated rule). Resumable, saves every 50 crops.
"""

import json
import multiprocessing as mp
import os
import pickle
import sys
import time
from pathlib import Path

import cv2
import numpy as np

import eval_railway_all_templatemask as R
import eval_tm_type_classifier as E
import gtsrb_cv_lab as L
import gtsrb_extra_cues as X
import gtsrb_more_cues as M9
from background_mask_exclude import foreground_mask_for_template
from eval_railway_gtsrb_recipe import WARPS17, warp_stack
from eval_shape_filter_calibrated import calibrate_bands, shape_ok_calibrated
from eval_tm_type_classifier import build_test_set, render_all_templates
from color_scorer import render_all_templates_color

S = L.S
NEW = "prepare_turn_off_electricity"
SPLIT = Path(__file__).resolve().parents[1] / "docs/paper_draft/resnet_results/railway_split_c16.json"
EXTRA = ["cham_mean", "cham_max", "gab_mean", "gab_max"] + M9.NAMES
CUES = R.CUES + EXTRA


def extras(crop, tg_rg, rr, fg):
    """Extra cues of one crop vs one template (resized to crop size) over 17 warps -> (len(EXTRA),) float32. crop: dict of crop-side features."""
    up = lambda im: cv2.resize(im, (S, S), interpolation=cv2.INTER_LINEAR)
    t64 = up(tg_rg.astype(np.float32))
    trgb = up(rr)
    ts = warp_stack(t64, None, WARPS17, 255)
    tsrgb = warp_stack(trgb, None, WARPS17, (255, 255, 255))
    Mk = (warp_stack(up(fg.astype(np.float32)), None, WARPS17, 0) > 0.5).astype(np.float32)   # (17,S,S)
    n = len(ts)
    Mf = Mk.reshape(n, -1)
    # chamfer
    E_ = np.stack([X.edge_channels(ts[i], Mk[i]) for i in range(n)])
    D_ = np.stack([[X.trunc_dt(E_[i, c]) for c in range(X.NCH)] for i in range(n)])
    fwd = np.einsum("wcp,cp->w", E_, crop["CD"]) / (E_.sum((1, 2)) + 1e-6)
    ce = crop["CE"][None] * Mf[:, None, :]
    rev = np.einsum("wcp,wcp->w", ce, D_) / (ce.sum((1, 2)) + 1e-6)
    rev = np.where(ce.sum((1, 2)) < 1, X.TAU, rev)
    cham = -(fwd + rev) / 2
    # gabor
    W = (Mf[:, None, :] * X.PCELL[None]).reshape(n * 16, -1)
    GV = np.stack([X.cell_vec(W[i * 16:(i + 1) * 16], X.gabor_energy(ts[i])) for i in range(n)])
    cv = (W @ crop["CG"].T).reshape(n, 16, 8)
    cv = (cv / (np.linalg.norm(cv, axis=2, keepdims=True) + 1e-6)).reshape(n, -1)
    gab = (cv * GV).sum(1) / 16
    # colour-gradient HOG
    g1 = [M9.color_grad(t.astype(np.float32), 1.0) for t in tsrgb]
    g2 = [M9.color_grad(t.astype(np.float32), 2.0) for t in tsrgb]
    m1t, a1t = np.stack([a for a, _ in g1]), np.stack([b for _, b in g1])
    m2t, a2t = np.stack([a for a, _ in g2]), np.stack([b for _, b in g2])
    cg_ss8 = L.cos_rows(L.hog_vec(crop["m2"], crop["a2"], Mk, 8, True, True), L.hog_vec(m2t, a2t, Mk, 8, True, True))
    cg_g4 = L.cos_rows(L.hog_vec(crop["m2"], crop["a2"], Mk, 4, False), L.hog_vec(m2t, a2t, Mk, 4, False))
    cg_s1 = L.cos_rows(L.hog_vec(crop["m1"], crop["a1"], Mk, 8, True), L.hog_vec(m1t, a1t, Mk, 8, True))
    # ring colour (rim and inner separately)
    dts = [cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, 3) for m in Mk]
    inner = np.stack([d > L.RIM_FRAC * S for d in dts]).astype(np.float32)
    rim = Mk * (1 - inner)
    pt = np.stack([L.color_planes(t) for t in tsrgb])
    ring = 0.5 * (L.cos_rows(L.color_vec(crop["planes"], rim), L.color_vec(pt, rim)) + L.cos_rows(L.color_vec(crop["planes"], inner), L.color_vec(pt, inner)))
    # ink topology, profiles, stroke, Hu
    ft = np.stack([M9.ink_feats(ts[i], inner[i]) for i in range(n)])
    fc = np.stack([M9.ink_feats(crop["gray"], inner[i]) for i in range(n)])
    topo, prof, stroke, hu = M9.ink_sim(ft, fc)
    return np.array([cham.mean(), cham.max(), gab.mean(), gab.max(), cg_ss8.mean(), cg_g4.mean(), cg_s1.max(), ring.mean(), topo.mean(), prof.mean(), prof.max(), stroke.mean(), hu.mean()], np.float32)


def work(item):
    cv2.setNumThreads(1)
    class_name, p = item
    path, cls, grp, side, rows = R.one_crop(item)
    bgr = cv2.imread(str(p))
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY); rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    h, w = gray.shape
    g64 = cv2.resize(gray.astype(np.float32), (S, S), interpolation=cv2.INTER_LINEAR)
    rgb64 = cv2.resize(rgb, (S, S), interpolation=cv2.INTER_LINEAR)
    CE = X.edge_channels(g64)
    crop = {"gray": g64, "CE": CE, "CD": np.stack([X.trunc_dt(CE[c]) for c in range(X.NCH)]), "CG": X.gabor_energy(g64), "planes": L.color_planes(rgb64)}
    crop["m1"], crop["a1"] = M9.color_grad(rgb64.astype(np.float32), 1.0)
    crop["m2"], crop["a2"] = M9.color_grad(rgb64.astype(np.float32), 2.0)
    out = []
    for cn, key, v in rows:
        tg = R.G["gray"][cn][key]
        rg = cv2.resize(tg, (w, h), interpolation=cv2.INTER_AREA)
        rr = cv2.resize(R.G["rgb"][cn][key], (w, h), interpolation=cv2.INTER_AREA)
        fg = foreground_mask_for_template(rg)
        out.append((cn, key, np.concatenate([v, extras(crop, rg, rr, fg)])))
    return path, cls, grp, side, out


if __name__ == "__main__":
    split, outp = sys.argv[1], Path(sys.argv[2])
    R.G["gray"] = render_all_templates(); R.G["rgb"] = render_all_templates_color()
    test = {Path(q).resolve() for q in json.load(open(SPLIT))["test_paths"]}
    items = [(c, q) for c in sorted(R.G["gray"]) for q in sorted((R.ROOT / c).glob("**/*.png"))]
    E.TYPE_CLASS_NAMES.remove(NEW)   # reproduces the old shape bands
    R.G["bands"] = calibrate_bands({c: [q for q in ps if q.resolve() not in test] for c, ps in build_test_set().items()})
    E.TYPE_CLASS_NAMES.append(NEW)
    if split == "test":
        items = [(c, q) for c, q in items if q.resolve() in test or c == NEW]
    else:
        rng = np.random.default_rng(0)
        per = int(os.environ.get("DEV_PER_CLASS", 45))
        keep = []
        for c in sorted({c for c, _ in items} - {NEW}):
            ps = [(cc, q) for cc, q in items if cc == c and q.resolve() not in test]
            keep += [ps[i] for i in sorted(rng.permutation(len(ps))[:per])]
        items = keep
    res = pickle.load(open(outp, "rb"))["res"] if outp.exists() else []
    done = {r[0] for r in res}
    items = [(c, q) for c, q in items if str(q) not in done]
    print(len(items), "crops to do,", len(done), "done", flush=True)

    def save():
        tmp = outp.with_suffix(".tmp")
        pickle.dump({"cues": CUES, "res": res}, open(tmp, "wb"))
        tmp.replace(outp)

    t0 = time.time()
    with mp.get_context("fork").Pool(int(os.environ.get("PROCS", 4))) as pool:
        for i, r in enumerate(pool.imap(work, items, chunksize=2), 1):
            res.append(r)
            if i % 50 == 0 or i == len(items):
                save(); print(f"{i}/{len(items)} {time.time() - t0:.0f}s", flush=True)
    save()
    print("saved", time.time() - t0)
