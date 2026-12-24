"""Two further classical cues for GTSRB, scored with the same 17 warped, resolution-matched templates as the three-HOG recipe:
  chamfer : oriented edge distance (4 orientation channels, truncated distance transform, both directions), negative mean distance
  gabor   : quadrature Gabor energy (4 orientations x 2 wavelengths), pooled on a 4x4 grid inside the silhouette, cosine per cell vector
Each is aggregated over the 17 warps by mean and by max, giving 4 extra cues per template next to the 3 HOG cues.

Usage: DYLD_LIBRARY_PATH=/opt/homebrew/lib uv run python scripts/gtsrb_extra_cues.py dev|test OUT.npz
Paths come from GTSRB_SVG, GTSRB_TRAIN, GTSRB_TEST, GTSRB_GT (same variables as gtsrb_cv_lab.py); env PROCS (default 4), LIMIT (first n crops).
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
from gtsrb_inputs import load_crop, load_templates, load_test_rows

S = L.S
WARP_IDS = list(range(len(L.WARPS))) + L.TRANSL
TAU = 8.0
EDGE_REL = 0.2
NCH = 4
LAMS = (4.0, 8.0)
GAB_K = [(lam, k) for lam in LAMS for k in range(4)]
YY, XX = np.mgrid[0:S, 0:S]
CELL = (YY * 4 // S) * 4 + (XX * 4 // S)
PCELL = np.stack([(CELL == c).ravel() for c in range(16)]).astype(np.float32)   # (16, S*S)


def gabor_kernels():
    ks = []
    for lam, k in GAB_K:
        th = k * np.pi / 4
        re = cv2.getGaborKernel((19, 19), 0.56 * lam, th, lam, 1.0, 0, ktype=cv2.CV_32F)
        im = cv2.getGaborKernel((19, 19), 0.56 * lam, th, lam, 1.0, np.pi / 2, ktype=cv2.CV_32F)
        ks.append((re - re.mean(), im - im.mean()))
    return ks


KERN = gabor_kernels()


def gabor_energy(gray):
    """(8, S*S) quadrature energy of a float gray image."""
    g = gray.astype(np.float32)
    return np.stack([np.sqrt(cv2.filter2D(g, -1, re, borderType=cv2.BORDER_REFLECT) ** 2 + cv2.filter2D(g, -1, im, borderType=cv2.BORDER_REFLECT) ** 2).ravel() for re, im in KERN])


def edge_channels(gray, mask=None):
    """(NCH, S*S) float edge map split by unsigned orientation; threshold relative to the strongest gradient (inside mask)."""
    mag, ang = L.grads(gray, 1.0)
    ref = (mag * mask).max() if mask is not None else mag.max()
    e = mag > EDGE_REL * (ref + 1e-6)
    if mask is not None:
        e &= mask > 0
    ch = np.minimum(((ang % np.pi) / (np.pi / NCH)).astype(int), NCH - 1)
    return np.stack([(e & (ch == c)).ravel() for c in range(NCH)]).astype(np.float32)


def trunc_dt(edge_flat):
    d = cv2.distanceTransform((edge_flat.reshape(S, S) == 0).astype(np.uint8), cv2.DIST_L2, 3)
    return np.minimum(d, TAU).ravel()


_BF = {}


def bank_feats(bucket, warp):
    """Per (resolution bucket, warp): template edge maps / distance maps / Gabor cell vectors, computed once per process."""
    key = (bucket, warp if isinstance(warp, int) else tuple(warp))
    if key not in _BF:
        bk = L.get_bank(bucket, warp)
        M = bk.M["sil"].astype(np.float32)
        n = len(bk.T)
        E = np.zeros((n, NCH, S * S), np.float32); D = np.zeros((n, NCH, S * S), np.float32); GV = np.zeros((n, 16 * len(GAB_K)), np.float32)
        W = (M.reshape(n, 1, -1) * PCELL[None]).reshape(n * 16, -1)   # (n*16, S*S): silhouette pooled in every cell
        for t in range(n):
            E[t] = edge_channels(bk.T[t], M[t])
            for c in range(NCH):
                D[t, c] = trunc_dt(E[t, c])
            GV[t] = cell_vec(W[t * 16:(t + 1) * 16], gabor_energy(bk.T[t]))
        _BF[key] = (M.reshape(n, -1), E, D, GV, W)
    return _BF[key]


def cell_vec(Wt, energy):
    """Wt (16, S*S) pooling weights, energy (8, S*S) -> (16*8,) with every cell's 8 channels L2-normalised."""
    v = Wt @ energy.T   # (16, 8)
    v = v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-6)
    return v.ravel()


def work(item):
    cv2.setNumThreads(1)
    path, roi = item
    _, rgb = load_crop(path, roi)
    bucket = min(L.BUCKETS, key=lambda b: abs(b - min(roi[2] - roi[0] + 1, roi[3] - roi[1] + 1, S)))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    m1, a1 = L.grads(gray, 1.0)
    m2, a2 = L.grads(gray, 2.0)
    CE = edge_channels(gray)                       # crop edges, whole crop (the template mask is applied per template)
    CD = np.stack([trunc_dt(CE[c]) for c in range(NCH)])   # (NCH, S*S)
    CG = gabor_energy(gray)
    per = ([], [], [])
    cham, gab = [], []
    for w in WARP_IDS:
        bk = L.get_bank(bucket, w)
        M = bk.M["sil"]
        per[0].append(L.cos_rows(L.hog_vec(m2, a2, M, 8, True, True), bk.hogt("sil", 8, True, True, 2.0)))
        per[1].append(L.cos_rows(L.hog_vec(m2, a2, M, 4, False), bk.hogt("sil", 4, False, False, 2.0)))
        per[2].append(L.cos_rows(L.hog_vec(m1, a1, M, 8, True), bk.hogt("sil", 8, True, False, 1.0)))
        Mf, E, D, GV, W = bank_feats(bucket, w)
        n = len(Mf)
        fwd = np.einsum("tcp,cp->t", E, CD) / (E.sum((1, 2)) + 1e-6)                      # template edges -> nearest crop edge
        ce = CE[None] * Mf[:, None, :]                                                    # crop edges inside the template silhouette
        rev = np.einsum("tcp,tcp->t", ce, D) / (ce.sum((1, 2)) + 1e-6)                    # crop edges -> nearest template edge
        rev = np.where(ce.sum((1, 2)) < 1, TAU, rev)                                       # no crop edge at all: worst distance
        cham.append(-(fwd + rev) / 2)
        cv = (W @ CG.T).reshape(n, 16, 8)
        cv = (cv / (np.linalg.norm(cv, axis=2, keepdims=True) + 1e-6)).reshape(n, -1)
        gab.append((cv * GV).sum(1) / 16)
    cues = np.stack([np.mean(per[0], 0), np.mean(per[1], 0), np.max(per[2], 0)]).astype(np.float32)
    extra = np.stack([np.mean(cham, 0), np.max(cham, 0), np.mean(gab, 0), np.max(gab, 0)]).astype(np.float32)
    return cues, extra


def main():
    split, out = sys.argv[1], sys.argv[2]
    ids, tg, trgb, tm = load_templates(Path(os.environ["GTSRB_SVG"]))
    L._TPL.update(gray=tg, rgb=trgb, sil=tm)
    rows = L.dev_rows(os.environ["GTSRB_TRAIN"]) if split == "dev" else load_test_rows(os.environ["GTSRB_TEST"], os.environ["GTSRB_GT"])
    if os.environ.get("LIMIT"):
        rows = rows[:int(os.environ["LIMIT"])]
    logger.info(f"{split}: {len(rows)} crops, {len(ids)} templates")
    t0, res = time.time(), []
    with mp.get_context("fork").Pool(int(os.environ.get("PROCS", 4))) as pool:
        for i, r in enumerate(pool.imap(work, [(r[0], r[2]) for r in rows], chunksize=8), 1):
            res.append(r)
            if i % 250 == 0:
                logger.info(f"{i}/{len(rows)} {time.time() - t0:.0f}s")
    np.savez_compressed(out, cues=np.stack([r[0] for r in res]), extra=np.stack([r[1] for r in res]), labels=np.array([r[1] for r in rows]), ids=np.array(ids))
    logger.info(f"saved {out} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
