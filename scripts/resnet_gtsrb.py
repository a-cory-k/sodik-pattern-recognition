"""ResNet-18 on GTSRB, same questions as the template matcher:
  synthetic      trained only on augmented renders of the 43 SVG templates (no real GTSRB image is used for training;
                 real train crops are used ONLY as a validation set to pick the checkpoint)
  real FRACTION  trained on a random FRACTION of the real training crops (80% of the training tracks; the other 20% are validation)
Evaluated once on the official test set (12630 crops). Results -> docs/paper_draft/resnet_results/gtsrb_<mode>.json

Usage: GTSRB_* env as in gtsrb_cv_lab.py (GTSRB_SVG, GTSRB_TRAIN, GTSRB_TEST, GTSRB_GT), DYLD_LIBRARY_PATH=/opt/homebrew/lib
       python scripts/resnet_gtsrb.py synthetic [SEED] | real FRACTION [SEED]
"""

import csv
import io
import json
import os
import random
import sys
from pathlib import Path

import cairosvg
import cv2
import numpy as np
from loguru import logger
from PIL import Image

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))
import augment_templates as AT  # noqa: E402  (photo_degrade, fade_sign, add_directional_shading, simulate_low_resolution, random_background_patch)
import resnet_engine as R  # noqa: E402

STORE = 64          # crops are stored as 64x64 RGB (GTSRB crops are 15-250 px, median ~40)
INPUT = 128         # network input size
N_CLASSES = 43
CACHE = Path(os.environ.get("GTSRB_CACHE", "/private/tmp/claude-501/s/266518884677/scratchpad/gtsrb_data"))
OUT = SCRIPTS.parent / "docs" / "paper_draft" / "resnet_results"


def crop64(path, roi):
    img = Image.open(path).convert("RGB")
    x1, y1, x2, y2 = roi
    img = img.crop((x1, y1, x2 + 1, y2 + 1))
    w, h = img.size
    if w != h:    # pad_to_square with the project's neutral grey, as in the railway classifier
        s = max(w, h); canvas = Image.new("RGB", (s, s), (114, 114, 114)); canvas.paste(img, ((s - w) // 2, (s - h) // 2)); img = canvas
    return np.asarray(img.resize((STORE, STORE), Image.BILINEAR))


def load_real():
    f = CACHE / "resnet_real64.npz"
    if f.exists():
        d = np.load(f); return {k: d[k] for k in d.files}
    xs, ys, tr = [], [], []
    for cdir in sorted(Path(os.environ["GTSRB_TRAIN"]).glob("[0-9][0-9][0-9][0-9][0-9]")):
        for r in csv.DictReader(open(cdir / f"GT-{cdir.name}.csv"), delimiter=";"):
            xs.append(crop64(cdir / r["Filename"], tuple(int(r[k]) for k in ("Roi.X1", "Roi.Y1", "Roi.X2", "Roi.Y2"))))
            ys.append(int(r["ClassId"])); tr.append(f"{cdir.name}_{r['Filename'][:5]}")
    xt, yt = [], []
    for r in csv.DictReader(open(os.environ["GTSRB_GT"]), delimiter=";"):
        xt.append(crop64(Path(os.environ["GTSRB_TEST"]) / r["Filename"], tuple(int(r[k]) for k in ("Roi.X1", "Roi.Y1", "Roi.X2", "Roi.Y2"))))
        yt.append(int(r["ClassId"]))
    d = dict(x_train=np.stack(xs), y_train=np.array(ys), track=np.array(tr), x_test=np.stack(xt), y_test=np.array(yt))
    np.savez_compressed(f, **d)
    return d


def split_tracks(track, seed=0):
    """80% of the tracks -> train pool, 20% -> validation (by physical sign)."""
    rng = np.random.default_rng(seed); ut = np.array(sorted(set(track))); rng.shuffle(ut)
    val = set(ut[: len(ut) // 5])
    return np.array([t not in val for t in track])


def load_backgrounds(n=60, width=960):
    files = []
    for d in ("merici_jizda_1_1300s_1000_frames", "merici_jizda_1_1580s_1000_frames", "merici_jizda_2026-04-02_part_2_frames"):
        files += sorted((Path.home() / "Desktop" / d).glob("*.jpg"))
    random.Random(0).shuffle(files); frames = []
    for p in files[:n]:
        im = cv2.imread(str(p)); frames.append(cv2.resize(im, (width, int(im.shape[0] * width / im.shape[1])), interpolation=cv2.INTER_AREA))
    return frames


def render_templates(svg_dir):
    out = []
    for svg in sorted(Path(svg_dir).glob("*.svg")):
        png = cairosvg.svg2png(url=str(svg), output_height=256)
        rgba = np.asarray(Image.open(io.BytesIO(png)).convert("RGBA"))
        ys, xs = np.nonzero(rgba[..., 3] > 127)
        out.append((int(svg.name[:2]), rgba[ys.min():ys.max() + 1, xs.min():xs.max() + 1]))
    return out


def synth_variant(rgba, frames, kind, canvas=160):
    """One augmented crop (BGR). kind: normal | hard (dark, noisy) | lowres (small distant sign) | lowvis (washed out, hue drift)."""
    h, w = rgba.shape[:2]
    frac = random.uniform(0.78, 1.0)                       # sign fills 78-100% of the canvas, like the tight GTSRB ROI
    s = frac * canvas / max(h, w)
    sign = cv2.resize(rgba, (max(2, round(w * s)), max(2, round(h * s))), interpolation=cv2.INTER_AREA)
    bgr, alpha = AT.fade_sign(sign[..., 2::-1].copy(), prob=0.35), sign[..., 3]
    bgr = AT.add_directional_shading(bgr, prob=0.45)
    bg = AT.random_background_patch(frames, canvas, canvas)
    layer = np.zeros((canvas, canvas, 3), np.uint8); a = np.zeros((canvas, canvas), np.uint8)
    y0, x0 = (canvas - bgr.shape[0]) // 2, (canvas - bgr.shape[1]) // 2
    layer[y0:y0 + bgr.shape[0], x0:x0 + bgr.shape[1]] = bgr; a[y0:y0 + bgr.shape[0], x0:x0 + bgr.shape[1]] = alpha
    j = canvas * 0.06                                       # small perspective + rotation jitter
    src = np.float32([[0, 0], [canvas, 0], [canvas, canvas], [0, canvas]])
    dst = src + np.random.uniform(-j, j, (4, 2)).astype(np.float32)
    ang = random.uniform(-8, 8); Rm = cv2.getRotationMatrix2D((canvas / 2, canvas / 2), ang, 1.0)
    P = np.vstack([Rm, [0, 0, 1]]) @ cv2.getPerspectiveTransform(src, dst)
    layer = cv2.warpPerspective(layer, P, (canvas, canvas)); a = cv2.warpPerspective(a, P, (canvas, canvas))
    al = (a.astype(np.float32) / 255)[..., None]
    img = (layer * al + bg * (1 - al)).astype(np.uint8)
    if kind == "hard":
        img = np.clip(img.astype(np.float32) * random.uniform(0.25, 0.7), 0, 255).astype(np.uint8)
        img = AT.photo_degrade(img, noise_sigma_range=(10, 30), blur_prob=0.98, blur_sigma_frac_range=(0.01, 0.04), jpeg_quality_range=(20, 55))
    elif kind == "lowvis":
        img = AT.photo_degrade(img, contrast_range=(0.35, 0.75), hue_shift_range=(-12, 12), noise_sigma_range=(10, 30), blur_prob=0.95,
                               blur_sigma_frac_range=(0.015, 0.04), jpeg_quality_range=(25, 65))
    else:
        img = AT.photo_degrade(img)
    if kind == "lowres":
        img = AT.simulate_low_resolution(img, (14, 64))
    return img


def make_synthetic(svg_dir, per_class=None, seed=0):
    per_class = per_class or {"normal": 50, "hard": 20, "lowres": 40, "lowvis": 20}
    random.seed(seed); np.random.seed(seed)
    frames = load_backgrounds(); xs, ys = [], []
    for cid, rgba in render_templates(svg_dir):
        for kind, n in per_class.items():
            for _ in range(n):
                im = cv2.resize(synth_variant(rgba, frames, kind), (STORE, STORE), interpolation=cv2.INTER_AREA)
                xs.append(im[..., ::-1]); ys.append(cid)
    return np.stack(xs), np.array(ys)


if __name__ == "__main__":
    mode = sys.argv[1]; OUT.mkdir(parents=True, exist_ok=True)
    d = load_real(); pool = split_tracks(d["track"])
    x_val, y_val = d["x_train"][~pool], d["y_train"][~pool]
    logger.info(f"real train pool {pool.sum()}, validation {(~pool).sum()}, test {len(d['y_test'])}")
    unfreeze = False
    if mode.startswith("synthetic"):
        # diagnostic variants of the synthetic-only setting (see docs): synthetic_x4 (4x more synthetic images), synthetic_unfrozen (all layers
        # trainable), synthetic_plus_real FRACTION (synthetic + a random FRACTION of the real train pool)
        seed = 0
        if mode == "synthetic":
            seed = int(sys.argv[2]) if len(sys.argv) > 2 else 0
        mult = 4 if mode == "synthetic_x4" else 1
        x_tr, y_tr = make_synthetic(os.environ["GTSRB_SVG"], per_class={"normal": 50 * mult, "hard": 20 * mult, "lowres": 40 * mult, "lowvis": 20 * mult}, seed=seed)
        name = f"gtsrb_{mode}_s{seed}"; unfreeze = mode == "synthetic_unfrozen"
        if mode == "synthetic_plus_real":
            frac = float(sys.argv[2]); rng = np.random.default_rng(0); take = []
            for c in range(N_CLASSES):
                ci = np.where(pool & (d["y_train"] == c))[0]; take += list(rng.choice(ci, max(1, round(frac * len(ci))), replace=False))
            x_tr = np.concatenate([x_tr, d["x_train"][take]]); y_tr = np.concatenate([y_tr, d["y_train"][take]]); name = f"gtsrb_synthetic_plus_real_{frac:g}_s0"
    else:
        frac = float(sys.argv[2]); seed = int(sys.argv[3]) if len(sys.argv) > 3 else 0
        idx = np.where(pool)[0]; rng = np.random.default_rng(seed); take = []
        for c in range(N_CLASSES):                       # stratified random sample of images, at least 1 per class
            ci = idx[d["y_train"][idx] == c]; take += list(rng.choice(ci, max(1, round(frac * len(ci))), replace=False))
        take = np.sort(np.array(take)); x_tr, y_tr = d["x_train"][take], d["y_train"][take]; name = f"gtsrb_real_{frac:g}_s{seed}"
    logger.info(f"{name}: {len(y_tr)} training images")
    model = R.fit(x_tr, y_tr, x_val, y_val, N_CLASSES, INPUT, seed=seed, unfreeze_all=unfreeze)
    pred = R.predict(model, d["x_test"], INPUT).argmax(1)
    acc, macro, per, support = R.report(d["y_test"], pred, N_CLASSES)
    logger.info(f"{name}: TEST accuracy {acc:.4f}  mean per-class {macro:.4f}")
    json.dump(dict(name=name, n_train=int(len(y_tr)), test_acc=acc, test_macro_acc=macro, per_class=[None if np.isnan(v) else float(v) for v in per],
                   support=support.tolist(), pred=pred.tolist()), open(OUT / f"{name}.json", "w"))
