"""Classical-CV baseline for the type classifier: normalized cross-correlation
(_score_tm_single, the same ZNCC-with-small-search-margin scorer used live in
polygon_recognition/video_pi.py's SAM3+template-matching pipeline) against
every rendered SVG template, scored on the exact same held-out real-crop test
set retrain_type_classifier_real_val_split.ipynb builds for finetuned_
resnet18.pt (same SEED, same track-grouped stratified split, same
VAL_CAP_PER_CLASS) -- so the two accuracy numbers are directly comparable.

For each test crop: score = max over a class's own templates of
_score_tm_single(crop, template) (template resized to the crop's own size,
same as score_warped_regions_tm does); predicted class = argmax over classes.
No perspective warp step -- these are already-saved rectangular real crops
with no recorded corner geometry to warp from, so this isolates the
classification step, not the full SAM3+warp+TM live pipeline.

Usage: python eval_tm_type_classifier.py
"""

import os
import random
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

SRC = Path.home() / "sodik" / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
from polygon_recognition.polygon_ops import _score_tm_single, _to_gray, get_svg_manager, load_svg_templates, render_svg_template  # noqa: E402

TEMPLATES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "templates")
REAL_CROPS_ROOT = Path.home() / "Desktop" / "cropped_signs"
RENDER_SIZE = 320
SEED = 0
REAL_VAL_FRACTION = 0.2
VAL_CAP_PER_CLASS = 60

random.seed(SEED)

# ---------- exact copy of the notebook's class mapping (must match, to get
# the same test_by_class split) ----------
TEMPLATE_TO_CLASS = {
    "begin_elevated_electricity": "begin_elevated_electricity",
    "end_of_platform": "end_of_platform",
    "no_electricity": "no_electricity",
    "no_electricity_forward": "no_electricity",
    "no_electricity_left": "no_electricity",
    "no_electricity_right": "no_electricity",
    "prepare_low_electricity": "prepare_low_electricity",
    "prepare_semaphore_1_line": "prepare_for_semaphore",
    "prepare_semaphore_1_tilted_line": "prepare_for_semaphore",
    "prepare_semaphore_1_triangle": "prepare_for_semaphore",
    "prepare_semaphore_2_line": "prepare_for_semaphore",
    "prepare_semaphore_2_tilted_line": "prepare_for_semaphore",
    "prepare_semaphore_2_triangle": "prepare_for_semaphore",
    "prepare_semaphore_3_line": "prepare_for_semaphore",
    "prepare_semaphore_3_tilted_line": "prepare_for_semaphore",
    "prepare_semaphore_3_triangle": "prepare_for_semaphore",
    "prepare_semaphore_4_line": "prepare_for_semaphore",
    "prepare_semaphore_4_tilted_line": "prepare_for_semaphore",
    "put_down_pantograf": "put_down_pantograf",
    "sign_before_stop": "sign_before_stop",
    "lift_pantograf": "lift_pantograf",
    "radiovnik": "radiovnik",
    "turn_off_electricity": "turn_off_electricity",
    "prepare_turn_off_electricity": "prepare_turn_off_electricity",
    "sklonovnik_decrease": "sklonovnik",
    "sklonovnik_increase": "sklonovnik",
    "sklonovnik": "sklonovnik",
    "turm_on_electricity": "turn_on_electricity",
    "way_prohibited": "way_prohibited",
    "stanicnik_split": "stanicnik",
    "stanicnik_comma": "stanicnik",
    "rychlostnik": "rychlostnik",   # per-value SVGs in templates/rychlostnik/
}
TYPE_CLASS_NAMES = sorted(set(TEMPLATE_TO_CLASS.values()))


def _track_group_key(path: Path) -> str:
    m = re.search(r"track\d+", path.stem)
    if m:
        return f"{path.parent.name}/{m.group(0)}"
    return f"{path.parent.name}/{path.stem}"


def build_test_set() -> dict[str, list[Path]]:
    rng = random.Random(SEED)
    test_by_class: dict[str, list[Path]] = {}
    for class_dir in sorted(p for p in REAL_CROPS_ROOT.iterdir() if p.is_dir()):
        class_name = class_dir.name
        if class_name not in TYPE_CLASS_NAMES:
            continue
        paths = [p for p in sorted(class_dir.glob("**/*.png")) if p.exists()]
        groups = defaultdict(list)
        for p in paths:
            groups[_track_group_key(p)].append(p)
        group_keys = list(groups.keys())
        rng.shuffle(group_keys)

        val_paths, test_paths = [], []
        target_val_n = min(round(len(paths) * REAL_VAL_FRACTION), VAL_CAP_PER_CLASS)
        for key in group_keys:
            bucket = val_paths if len(val_paths) < target_val_n else test_paths
            bucket.extend(groups[key])
        test_by_class[class_name] = test_paths
    return test_by_class


def base_rotation_deg(ratio: float) -> float:
    """Exact copy of augment_templates.py's base_rotation_deg -- exactly-
    square templates (begin_elevated_electricity, no_electricity,
    way_prohibited, put_down_pantograf, lift_pantograf, turn_off_electricity,
    turn_on_electricity, prepare_low_electricity, ...) are physically mounted
    "diamond"-style, rotated 45deg from how the raw SVG renders upright.
    render_svg_template on its own gives the unrotated icon -- comparing that
    directly against a real (diamond-mounted) photo is off by 45deg, which a
    small-search-margin ZNCC cannot recover from at all. Direction (+/-45)
    doesn't matter here: a square has 4-fold rotational symmetry, so +45 and
    -45 produce the same diamond silhouette.
    """
    return 45.0 if 0.98 <= ratio <= 1.02 else 0.0


def render_all_templates() -> dict[str, dict[str, np.ndarray]]:
    """class_name -> {svg_key: gray render}"""
    manager = get_svg_manager()
    load_svg_templates(TEMPLATES_DIR, manager)
    def render_key(key: str) -> np.ndarray:
        ratio = manager.get_ratio(key)
        if ratio >= 1:
            w, h = RENDER_SIZE, round(RENDER_SIZE / ratio)
        else:
            w, h = round(RENDER_SIZE * ratio), RENDER_SIZE
        gray = _to_gray(render_svg_template(manager, key, w, h))
        angle = base_rotation_deg(ratio)
        if angle:
            # expand=True auto-grows the canvas so the rotated corners
            # aren't clipped; fill matches PAD_FILL's neutral gray so the
            # new corner background doesn't read as a strong edge feature
            gray = np.array(Image.fromarray(gray).rotate(angle, expand=True, fillcolor=114))
        return gray

    by_class: dict[str, dict[str, np.ndarray]] = defaultdict(dict)

    # flat top-level templates -- one class may have several sibling SVGs
    # (e.g. no_electricity's 4 directions, prepare_for_semaphore's 12)
    for key, class_name in TEMPLATE_TO_CLASS.items():
        try:
            by_class[class_name][key] = render_key(key)
        except Exception as e:
            print(f"  skipping template {key}: {e}")

    # numeric classes (sklonovnik/stanicnik/radiovnik) live in their own
    # templates/<class>/ subfolder as dozens of per-value SVGs (e.g.
    # stanicnik_split_12_3.svg) -- TEMPLATE_TO_CLASS only has placeholder
    # keys for these (matches how the synthetic-augmentation pipeline uses
    # them, via a random-per-variant callable, not as literal directory
    # names), so those never actually rendered. A fixed single template
    # can't represent a class whose printed number varies per real sign
    # anyway -- every per-value SVG in the subfolder is added as its own
    # template variant instead, so TM at least gets the same "try every
    # known value" chance a real deployment would need.
    for class_name in ("sklonovnik", "stanicnik", "radiovnik", "rychlostnik"):
        if class_name not in TYPE_CLASS_NAMES:
            continue
        subdir = Path(TEMPLATES_DIR) / class_name
        if not subdir.is_dir():
            continue
        for svg_path in sorted(subdir.glob("*.svg")):
            key = svg_path.stem
            if key in by_class[class_name]:
                continue
            try:
                by_class[class_name][key] = render_key(key)
            except Exception as e:
                print(f"  skipping template {key}: {e}")

    return by_class


def classify_tm(crop_gray: np.ndarray, templates_by_class: dict[str, dict[str, np.ndarray]]) -> str:
    best_class, best_score = None, -2.0
    for class_name, templates in templates_by_class.items():
        class_best = -2.0
        for template_gray in templates.values():
            score = _score_tm_single(crop_gray, template_gray)
            if score > class_best:
                class_best = score
        if class_best > best_score:
            best_score = class_best
            best_class = class_name
    return best_class


def main() -> None:
    print("Rendering SVG templates...")
    templates_by_class = render_all_templates()
    n_templates = sum(len(v) for v in templates_by_class.values())
    print(f"  {n_templates} templates across {len(templates_by_class)} classes")

    print("Building test set (same split logic/seed as the ResNet notebook)...")
    test_by_class = build_test_set()
    total_test = sum(len(v) for v in test_by_class.values())
    print(f"  {total_test} test crops across {len(test_by_class)} classes")

    results = []
    total_n, total_correct = 0, 0
    t0 = time.time()
    done = 0
    for class_name, paths in sorted(test_by_class.items()):
        if not paths:
            continue
        n, correct = 0, 0
        for p in paths:
            img = Image.open(p).convert("L")
            crop_gray = np.array(img)
            pred = classify_tm(crop_gray, templates_by_class)
            if pred == class_name:
                correct += 1
            n += 1
            done += 1
            if done % 200 == 0:
                elapsed = time.time() - t0
                rate = done / elapsed
                eta = (total_test - done) / rate
                print(f"  {done}/{total_test} classified ({elapsed:.0f}s elapsed, "
                      f"{rate:.1f}/s, eta {eta:.0f}s)")
        results.append((class_name, n, correct))
        total_n += n
        total_correct += correct

    results.sort(key=lambda r: (r[2] / r[1] if r[1] else 0))
    print(f"\n{'class':30s} {'n':>5s} {'correct':>8s} {'acc':>7s}")
    for name, n, correct in results:
        print(f"{name:30s} {n:5d} {correct:8d} {100 * correct / n:6.1f}%")
    print("-" * 55)
    print(f"{'TOTAL':30s} {total_n:5d} {total_correct:8d} {100 * total_correct / total_n:6.1f}%")
    print(f"\n(elapsed: {time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
