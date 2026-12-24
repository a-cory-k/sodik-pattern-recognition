"""ResNet-18 on the railway crops (same questions as resnet_gtsrb.py).

Data: all tight crops in ~/Desktop/cropped_signs of the 15 template classes (rychlostnik has no template -> excluded, as for template matching).
Split by physical sign (track) inside every class: 50% train pool / 10% validation / 40% test. The split is saved with the results so the
template matcher can be scored on exactly the same test crops.
  synthetic      trained only on augmented renders of the SVG templates (scripts/augment_templates.py machinery, backgrounds from
                 our own unannotated-looking video frames); real crops are used ONLY as validation to pick the checkpoint
  real FRACTION  trained on a random FRACTION of the train-pool crops
Usage: DYLD_LIBRARY_PATH=/opt/homebrew/lib python scripts/resnet_railway.py synthetic [SEED] | real FRACTION [SEED]
"""

import json
import os
import random
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from loguru import logger
from PIL import Image

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))
import augment_templates as AT  # noqa: E402
import resnet_engine as R  # noqa: E402
from eval_tm_type_classifier import TEMPLATE_TO_CLASS, TYPE_CLASS_NAMES, _track_group_key  # noqa: E402
from polygon_recognition.polygon_ops import get_svg_manager, load_svg_templates, render_svg_template  # noqa: E402

STORE = INPUT = 128
ROOT = Path.home() / "Desktop" / "cropped_signs"
CACHE = Path(os.environ.get("SODIK_CACHE", "/Volumes/Elements/sodik_cache"))   # large arrays live on the external disk
OUT = SCRIPTS.parent / "docs" / "paper_draft" / "resnet_results"
CLASSES = sorted(TYPE_CLASS_NAMES); CIDX = {c: i for i, c in enumerate(CLASSES)}
NUMERIC = ("stanicnik", "sklonovnik", "radiovnik", "rychlostnik")
TAG = f"c{len(CLASSES)}"   # caches and results of different class sets must not mix
STANICNIK_SHARE = 1.0


def pad128(img: Image.Image) -> np.ndarray:
    w, h = img.size
    if w != h:
        s = max(w, h); canvas = Image.new("RGB", (s, s), (114, 114, 114)); canvas.paste(img, ((s - w) // 2, (s - h) // 2)); img = canvas
    return np.asarray(img.resize((STORE, STORE), Image.BILINEAR))


def load_real():
    f = CACHE / f"resnet_railway128_{TAG}.npz"
    if f.exists():
        d = np.load(f, allow_pickle=True); return {k: d[k] for k in d.files}
    paths, ys, xs = [], [], []
    for c in CLASSES:
        for p in sorted((ROOT / c).glob("**/*.png")):
            xs.append(pad128(Image.open(p).convert("RGB"))); ys.append(CIDX[c]); paths.append(str(p))
    d = dict(x=np.stack(xs), y=np.array(ys), path=np.array(paths))
    np.savez_compressed(f, **d)
    return d


def split_by_track(paths, y, seed=0):
    """-> role array: 0 train pool, 1 validation, 2 test (per class, by track, 50/10/40 of the crops)."""
    rng = random.Random(seed); role = np.full(len(y), 2)
    # rychlostnik was added last: splitting it last keeps the split of the other classes unchanged
    for c in sorted(range(len(CLASSES)), key=lambda c: (CLASSES[c] == "rychlostnik", c)):
        groups = defaultdict(list)
        for i in np.where(y == c)[0]:
            groups[_track_group_key(Path(paths[i]))].append(i)
        keys = sorted(groups); rng.shuffle(keys); n = sum(len(v) for v in groups.values()); got = 0
        for j, k in enumerate(keys):
            left = len(keys) - j
            if len(keys) == 1:
                r = 2
            elif got < 0.5 * n and left > 1:
                r = 0
            elif got < 0.6 * n and left > 1 and len(keys) >= 3:
                r = 1
            else:
                r = 2
            if len(keys) == 2:
                r = 0 if j == 0 else 2
            for i in groups[k]:
                role[i] = r
            got += len(groups[k])
    return role


def load_pools():
    pools = {}
    for name, d in (("day_a", "merici_jizda_1_1300s_1000_frames"), ("day_b", "merici_jizda_1_1580s_1000_frames"), ("day_c", "merici_jizda_2026-04-02_part_2_frames")):
        files = sorted((Path.home() / "Desktop" / d).glob("*.jpg")); random.Random(1).shuffle(files); ims = []
        for p in files[:15]:
            im = cv2.imread(str(p)); ims.append(cv2.resize(im, (1920, int(im.shape[0] * 1920 / im.shape[1])), interpolation=cv2.INTER_AREA))
        pools[name] = ims
    return pools


def make_synthetic(seed=0, scale=1.0, only=None):
    """The passes of augment_templates.main() kept in memory. Differences: (1) no darkened "night" backgrounds (we have no night footage and a darkened
    day frame gives black backgrounds that real crops never have) - the hard pass uses day backgrounds with heavier noise/blur/JPEG only;
    (2) canvases are TIGHT (rotated sign bbox x CANVAS_SCALE, not square) like the real cropped_signs the template matcher uses, and are padded to
    a square with the same grey as the real crops; the square-canvas pass is therefore folded into the normal pass."""
    random.seed(seed); np.random.seed(seed)
    pools = load_pools(); cond = ["day_a", "day_b", "day_c"]
    manager = get_svg_manager(); load_svg_templates(AT.TEMPLATES_DIR, manager)
    xs, ys = [], []
    captured = []
    orig_imwrite = cv2.imwrite
    cv2.imwrite = lambda path, img, *a: (captured.append(img), True)[1]
    try:
        for p in sorted(Path(AT.TEMPLATES_DIR).glob("**/*.svg")):
            key = p.stem
            cls = TEMPLATE_TO_CLASS.get(key) or next((c for c in NUMERIC if key.startswith(c)), None)
            if cls is None or cls not in CIDX or (only and cls != only):
                continue                                      # rychlostnik etc.: no template class
            ratio = manager.get_ratio(key); rw, rh = AT.get_render_size(ratio)
            rendered = render_svg_template(manager, key, rw, rh)
            ang = AT.base_rotation_deg(ratio); bw, bh = AT.rotated_bbox_size(rw, rh, ang)
            cw, ch = int(bw * AT.CANVAS_SCALE), int(bh * AT.CANVAS_SCALE); m = AT.WEAK_TEMPLATE_MULTIPLIER.get(key, 1.0)
            if cls == "stanicnik":
                m *= STANICNIK_SHARE   # more templates, same total number of stanicnik images
            n = lambda base: max(1, round(base * m * scale))
            common = dict(base_angle_deg=ang, skip_existing=False)
            AT.generate_variants(rendered, Path("x"), n(AT.VARIANTS_PER_TEMPLATE + AT.SQUARE_VARIANTS_PER_TEMPLATE), pools, cond, cw, ch, oblique_prob=0.0, **common)
            AT.generate_variants(rendered, Path("x"), n(AT.HARD_VARIANTS_PER_TEMPLATE), pools, cond, cw, ch, filename_suffix="hard",
                                 noise_sigma_range=(15, 40), blur_prob=0.98, blur_sigma_frac_range=(0.02, 0.05), jpeg_quality_range=(20, 55), **common)
            AT.generate_variants(rendered, Path("x"), n(AT.LOWVIS_VARIANTS_PER_TEMPLATE), pools, cond, cw, ch, filename_suffix="lowvis",
                                 aspect_squash_range=(0.28, 3.6), contrast_range=(0.35, 0.75), hue_shift_range=(-12, 12), noise_sigma_range=(10, 30),
                                 blur_prob=0.95, blur_sigma_frac_range=(0.015, 0.04), jpeg_quality_range=(25, 65), **common)
            AT.generate_variants(rendered, Path("x"), n(AT.LOWRES_VARIANTS_PER_TEMPLATE), pools, cond, cw, ch, filename_suffix="lowres",
                                 lowres_size_range=(28, 90), **common)
            for img in captured:
                xs.append(pad128(Image.fromarray(img[..., ::-1]))); ys.append(CIDX[cls])
            captured.clear()
    finally:
        cv2.imwrite = orig_imwrite
    return np.stack(xs), np.array(ys)


if __name__ == "__main__":
    mode = sys.argv[1]; OUT.mkdir(parents=True, exist_ok=True)
    d = load_real(); role = split_by_track(d["path"], d["y"])
    logger.info(f"crops {len(d['y'])}: train pool {(role == 0).sum()}, validation {(role == 1).sum()}, test {(role == 2).sum()}")
    va, te = role == 1, role == 2
    # crops added after the split was made (class prepare_turn_off_electricity, 22 crops from the server annotations): never train or validation crops,
    # scored only at the end as extra test crops. EXTRA=1 keeps the old split and the old cache untouched.
    extra_paths, x_extra = [], None
    if os.environ.get("EXTRA"):
        known = set(d["path"].tolist())
        extra_paths = [str(q) for c in CLASSES for q in sorted((ROOT / c).glob("**/*.png")) if str(q) not in known]
        x_extra = np.stack([pad128(Image.open(q).convert("RGB")) for q in extra_paths]); logger.info(f"{len(extra_paths)} extra test crops")
    if mode == "split":   # only write the test crops, so that methods without training can start first
        json.dump(dict(classes=CLASSES, test_paths=d["path"][te].tolist()), open(OUT / f"railway_split_{TAG}.json", "w"))
        sys.exit()
    if mode == "synthetic":
        seed = int(sys.argv[2]) if len(sys.argv) > 2 else 0
        suffix = ""
        if os.environ.get("ADD_NUMBERS"):
            from real_gallery import add_real_numbers
            STANICNIK_SHARE, suffix = 42 / add_real_numbers(), "_addnum"
        f = CACHE / f"resnet_railway_synth_tight128_s{seed}{suffix}_{TAG}.npz"
        if f.exists():
            z = np.load(f); x_tr, y_tr = z["x"], z["y"]
        else:
            x_tr, y_tr = make_synthetic(seed); np.savez_compressed(f, x=x_tr, y=y_tr)
        name = f"railway_synthetic_s{seed}{suffix}_{TAG}" + ("x" if os.environ.get("EXTRA") else "")
    else:
        frac = float(sys.argv[2]); seed = int(sys.argv[3]) if len(sys.argv) > 3 else 0
        rng = np.random.default_rng(seed); take = []
        for c in range(len(CLASSES)):
            ci = np.where((role == 0) & (d["y"] == c))[0]
            if len(ci):
                take += list(rng.choice(ci, max(1, round(frac * len(ci))), replace=False))
        take = np.sort(np.array(take)); x_tr, y_tr = d["x"][take], d["y"][take]; name = f"railway_real_{frac:g}_s{seed}_{TAG}" + ("x" if os.environ.get("EXTRA") else "")
    logger.info(f"{name}: {len(y_tr)} training images, classes present {len(set(y_tr.tolist()))}/{len(CLASSES)}")
    model = R.fit(x_tr, y_tr, d["x"][va], d["y"][va], len(CLASSES), INPUT, seed=seed)
    pred = R.predict(model, d["x"][te], INPUT).argmax(1)
    acc, macro, per, support = R.report(d["y"][te], pred, len(CLASSES))
    logger.info(f"{name}: TEST accuracy {acc:.4f}  mean per-class {macro:.4f}")
    json.dump(dict(name=name, classes=CLASSES, n_train=int(len(y_tr)), test_acc=acc, test_macro_acc=macro, per_class=[None if np.isnan(v) else float(v) for v in per],
                   support=support.tolist(), test_paths=d["path"][te].tolist(), pred=pred.tolist(),
                   extra_paths=extra_paths, extra_pred=([] if x_extra is None else R.predict(model, x_extra, INPUT).argmax(1).tolist())), open(OUT / f"{name}.json", "w"))
