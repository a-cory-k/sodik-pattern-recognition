"""HSV colour cue (4x4 cells inside the silhouette, cosine of (S cosH, S sinH, S) cell vectors) for GTSRB, resolution-matched templates.
  color   : identity warp (the recipe used on the railway data)
  color17 : mean over the 17 warps of the three-HOG recipe
Output cues (n, 2, 43). Usage: uv run python scripts/gtsrb_color_cue.py dev|test OUT.npz  (env as gtsrb_extra_cues.py)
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

WARP_IDS = list(range(len(L.WARPS))) + L.TRANSL


def work(item):
    cv2.setNumThreads(1)
    path, roi = item
    _, rgb = load_crop(path, roi)
    bucket = min(L.BUCKETS, key=lambda b: abs(b - min(roi[2] - roi[0] + 1, roi[3] - roi[1] + 1, L.S)))
    planes = L.color_planes(rgb)
    cs = []
    for w in WARP_IDS:
        bk = L.get_bank(bucket, w)
        cs.append(L.cos_rows(L.color_vec(planes, bk.M["sil"]), bk.colt("sil")))
    return np.stack([cs[0], np.mean(cs, 0)]).astype(np.float32)


def main():
    split, out = sys.argv[1], sys.argv[2]
    ids, tg, trgb, tm = load_templates(Path(os.environ["GTSRB_SVG"]))
    L._TPL.update(gray=tg, rgb=trgb, sil=tm)
    rows = L.dev_rows(os.environ["GTSRB_TRAIN"]) if split == "dev" else load_test_rows(Path(os.environ["GTSRB_TEST"]), Path(os.environ["GTSRB_GT"]))
    if os.environ.get("LIMIT"):
        rows = rows[:int(os.environ["LIMIT"])]
    t0, res = time.time(), []
    with mp.get_context("fork").Pool(int(os.environ.get("PROCS", 4))) as pool:
        for i, r in enumerate(pool.imap(work, [(r[0], r[2]) for r in rows], chunksize=8), 1):
            res.append(r)
            if i % 500 == 0:
                logger.info(f"{i}/{len(rows)} {time.time() - t0:.0f}s")
    np.savez_compressed(out, cues=np.stack(res), labels=np.array([r[1] for r in rows]), ids=np.array(ids))
    logger.info(f"saved {out} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
