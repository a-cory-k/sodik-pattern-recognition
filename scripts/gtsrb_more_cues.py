"""More classical cues for GTSRB, scored with the same 17 warped, resolution-matched templates as the three-HOG recipe.
Per crop and template (aggregated over the 17 warps by mean, one by max):
  cg_ss8, cg_g4, cg_s1 : the three HOG cues, but on the Di Zenzo colour gradient (RGB structure tensor, sign taken from the summed channel gradient)
  ring                 : HSV colour cosine on the rim and on the inner area separately (mean of the two)
  topo                 : ink topology inside the inner area, -(|d holes| + 0.5 |d components|)
  prof_mean, prof_max  : ink row and column projection profiles (16 bins each), cosine
  stroke               : ink stroke width 2*area/perimeter, -|d| / (template stroke + 0.5)
  hu                   : log Hu moments 1-4 of the ink mask, -mean |d|
"Ink" = the minority class of an Otsu split of the grey values inside the inner area (polarity free), applied identically to template and crop.

Usage: DYLD_LIBRARY_PATH=/opt/homebrew/lib uv run python scripts/gtsrb_more_cues.py dev|test OUT.npz
Paths from GTSRB_SVG, GTSRB_TRAIN, GTSRB_TEST, GTSRB_GT; env PROCS (default 4), LIMIT.
"""

import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from loguru import logger

import gtsrb_cv_lab as L
from gaussian_hog_scorer import _kernels
from gradient_computation.di_zenzo import _gaussian_derivatives_gray
from gtsrb_inputs import load_crop, load_templates, load_test_rows

S = L.S
WARP_IDS = list(range(len(L.WARPS))) + L.TRANSL
NAMES = ["cg_ss8", "cg_g4", "cg_s1", "ring", "topo", "prof_mean", "prof_max", "stroke", "hu"]
EPS = 1e-6


def color_grad(rgb, sigma):
    """Di Zenzo gradient of an RGB image -> (magnitude, signed direction) like L.grads."""
    sk, dk = _kernels(sigma, 3.0)
    d = [_gaussian_derivatives_gray(np.ascontiguousarray(rgb[..., c], np.float32), sk, dk) for c in range(3)]
    gx = np.stack([a for a, _ in d]); gy = np.stack([b for _, b in d])
    jxx, jyy, jxy = (gx * gx).sum(0), (gy * gy).sum(0), (gx * gy).sum(0)
    lam = 0.5 * (jxx + jyy + np.sqrt((jxx - jyy) ** 2 + 4 * jxy ** 2))
    th = 0.5 * np.arctan2(2 * jxy, jxx - jyy)
    flip = (gx.sum(0) * np.cos(th) + gy.sum(0) * np.sin(th)) < 0
    return np.sqrt(np.maximum(lam, 0)), np.where(flip, th + np.pi, th)


def ink_feats(gray, M):
    """gray (S,S) float, M (S,S) 0/1 mask -> (holes, components, stroke, rowprof(16), colprof(16), hu(4))."""
    inside = M > 0
    px = gray[inside]
    out = np.zeros(3 + 32 + 4, np.float32)
    if px.size < 20:
        return out
    u = np.clip(px, 0, 255).astype(np.uint8).reshape(-1, 1)
    thr, _ = cv2.threshold(u, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    dark = px <= thr
    ink = dark if dark.sum() <= (~dark).sum() else ~dark
    b = np.zeros((S, S), np.uint8)
    b[inside] = ink.astype(np.uint8)
    area = int(b.sum())
    if area < 3:
        return out
    cs, hier = cv2.findContours(b, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    hier = hier[0]
    holes = sum(1 for c, h in zip(cs, hier) if h[3] != -1 and cv2.contourArea(c) >= 2)
    comps = sum(1 for c, h in zip(cs, hier) if h[3] == -1 and cv2.contourArea(c) >= 3)
    per = sum(cv2.arcLength(c, True) for c in cs)
    out[0], out[1], out[2] = holes, comps, 2.0 * area / (per + EPS)
    out[3:19] = b.reshape(16, S // 16, S).sum((1, 2)) / area
    out[19:35] = b.reshape(S, 16, S // 16).sum((0, 2)) / area
    hu = cv2.HuMoments(cv2.moments(b, True)).ravel()[:4]
    out[35:39] = -np.sign(hu) * np.log10(np.abs(hu) + 1e-12)
    return out


def ink_sim(ft, fc):
    """template features ft (43, 39) vs crop features fc (43, 39) -> topo, prof, stroke, hu similarities (43,)."""
    topo = -(np.abs(ft[:, 0] - fc[:, 0]) + 0.5 * np.abs(ft[:, 1] - fc[:, 1]))
    cosr = lambda a, b: (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + EPS)
    prof = 0.5 * (cosr(ft[:, 3:19], fc[:, 3:19]) + cosr(ft[:, 19:35], fc[:, 19:35]))
    stroke = -np.abs(ft[:, 2] - fc[:, 2]) / (ft[:, 2] + 0.5)
    hu = -np.abs(ft[:, 35:39] - fc[:, 35:39]).mean(1)
    return topo, prof, stroke, hu


_BF = {}


def bank_feats(bucket, warp):
    key = (bucket, warp)
    if key not in _BF:
        bk = L.get_bank(bucket, warp)
        rgb = bk._rgb
        if bucket < S:
            rgb = np.stack([cv2.resize(cv2.resize(t, (bucket, bucket), interpolation=cv2.INTER_AREA), (S, S), interpolation=cv2.INTER_LINEAR) for t in rgb])
        rgbf = rgb.astype(np.float32)
        g1 = [color_grad(t, 1.0) for t in rgbf]
        g2 = [color_grad(t, 2.0) for t in rgbf]
        c1 = (np.stack([a for a, _ in g1]), np.stack([b for _, b in g1]))
        c2 = (np.stack([a for a, _ in g2]), np.stack([b for _, b in g2]))
        h_ss8 = L.hog_vec(c2[0], c2[1], bk.M["sil"], 8, True, True)
        h_g4 = L.hog_vec(c2[0], c2[1], bk.M["sil"], 4, False)
        h_s1 = L.hog_vec(c1[0], c1[1], bk.M["sil"], 8, True)
        ft = np.stack([ink_feats(bk.T[t], bk.M["inner"][t]) for t in range(len(bk.T))])
        _BF[key] = (h_ss8, h_g4, h_s1, ft)
    return _BF[key]


def work(item):
    cv2.setNumThreads(1)
    path, roi = item
    _, rgb = load_crop(path, roi)
    bucket = min(L.BUCKETS, key=lambda b: abs(b - min(roi[2] - roi[0] + 1, roi[3] - roi[1] + 1, S)))
    rgbf = rgb.astype(np.float32)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    m1, a1 = color_grad(rgbf, 1.0)
    m2, a2 = color_grad(rgbf, 2.0)
    planes = L.color_planes(rgb)
    acc = {k: [] for k in NAMES}
    for w in WARP_IDS:
        bk = L.get_bank(bucket, w)
        h_ss8, h_g4, h_s1, ft = bank_feats(bucket, w)
        acc["cg_ss8"].append(L.cos_rows(L.hog_vec(m2, a2, bk.M["sil"], 8, True, True), h_ss8))
        acc["cg_g4"].append(L.cos_rows(L.hog_vec(m2, a2, bk.M["sil"], 4, False), h_g4))
        acc["cg_s1"].append(L.cos_rows(L.hog_vec(m1, a1, bk.M["sil"], 8, True), h_s1))
        acc["ring"].append(0.5 * (L.cos_rows(L.color_vec(planes, bk.M["rim"]), bk.colt("rim")) + L.cos_rows(L.color_vec(planes, bk.M["inner"]), bk.colt("inner"))))
        fc = np.stack([ink_feats(gray, bk.M["inner"][t]) for t in range(len(ft))])
        topo, prof, stroke, hu = ink_sim(ft, fc)
        acc["topo"].append(topo); acc["prof_mean"].append(prof); acc["prof_max"].append(prof); acc["stroke"].append(stroke); acc["hu"].append(hu)
    agg = {k: (np.max(v, 0) if k in ("cg_s1", "prof_max") else np.mean(v, 0)) for k, v in acc.items()}
    return np.stack([agg[k] for k in NAMES]).astype(np.float32)


def main():
    split, out = sys.argv[1], sys.argv[2]
    ids, tg, trgb, tm = load_templates(Path(os.environ["GTSRB_SVG"]))
    L._TPL.update(gray=tg, rgb=trgb, sil=tm)
    rows = L.dev_rows(os.environ["GTSRB_TRAIN"]) if split == "dev" else load_test_rows(Path(os.environ["GTSRB_TEST"]), Path(os.environ["GTSRB_GT"]))
    if os.environ.get("LIMIT"):
        rows = rows[:int(os.environ["LIMIT"])]
    logger.info(f"{split}: {len(rows)} crops, {len(ids)} templates")
    t0, res = time.time(), []
    with mp.get_context("fork").Pool(int(os.environ.get("PROCS", 4))) as pool:
        for i, r in enumerate(pool.imap(work, [(r[0], r[2]) for r in rows], chunksize=8), 1):
            res.append(r)
            if i % 250 == 0:
                logger.info(f"{i}/{len(rows)} {time.time() - t0:.0f}s")
    np.savez_compressed(out, more=np.stack(res), names=np.array(NAMES), labels=np.array([r[1] for r in rows]), ids=np.array(ids))
    logger.info(f"saved {out} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
