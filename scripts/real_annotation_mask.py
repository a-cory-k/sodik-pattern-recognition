"""Builds the foreground (sign) mask for a real crop from its ACTUAL
ground-truth annotation polygon (COCO segmentation), instead of guessing it
via flood-fill on the matching SVG template (background_mask_exclude.py's
approach).

Two independent annotation sources, dispatched by filename pattern:
  1. merici_jizda_1 (FRAME_TRACK_RE): frame index + track_id looked up
     directly in MERICI_JIZDA_1_COCO's (frame_idx, track_id) table --
     unambiguous, no extra disambiguation needed.
  2. SZ_* sources (SZ_FRAME_RE): looked up in the master
     ground_truth_annotations.sqlite by (sequence, frame). This DB has NO
     track_id, so when a frame has multiple annotations of the expected
     category, the one whose bbox size most closely matches the crop's
     OWN pixel size is picked (crops are tight-cropped to bbox, confirmed
     for SZ sources the same way as merici_jizda_1 -- see
     shape_filter_results.md's SZ audit). Requires the crop's true class
     name (no way to infer it from the filename alone), and requires a
     name mapping since the DB's category names don't always match ours
     (e.g. lift_pantograph -> lift_pantograf). put_down_pantograf is
     EXCLUDED entirely -- audited to be 36/36 mislabeled at the source
     (every SZ crop filed under it is ground-truth lift_pantograph, never
     lower_pantograph -- see export_mislabeled_audit.py).

Every other source (merici_jizda_20260402_part3, Archive_2, good_light)
still has no recoverable original annotation.

Crops in ~/Desktop/cropped_signs/ are pre-cropped TIGHT to the annotated
bbox (no extra margin) -- confirmed empirically for both sources -- so the
polygon only needs a translate-and-scale into crop-local coordinates, not
a full re-derivation.

Usage: python real_annotation_mask.py  (visual validation on one example)
"""

import os
import json
import re
import sqlite3
import sys
from pathlib import Path

import cv2
import numpy as np

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

MERICI_JIZDA_1_COCO = Path.home() / "Desktop" / "merici_jizda_1_annotations.json"
FRAME_TRACK_RE = re.compile(r"^(.+?)_frame(\d+)_track(\d+)\.png$", re.IGNORECASE)

SZ_DB_PATH = Path(os.environ["SODIK_DATA_ROOT"]) / "Annotations" / "ground_truth_annotations.sqlite"
SZ_FRAME_RE = re.compile(r"^SZ_(.+?)_R_?0*(\d+)(?:_track\d+)?", re.IGNORECASE)
# our class name -> set of acceptable DB category_name values
SZ_CLASS_MAP = {
    "begin_elevated_electricity": {"begin_elevated_electricity"},
    "end_of_platform": {"end_of_platform"},
    "lift_pantograf": {"lift_pantograph"},
    "no_electricity": {"no_electricity"},
    "prepare_for_semaphore": {"prepare_semaphore"},
    "prepare_low_electricity": {"prepare_lower_pantograph"},
    "prepare_turn_off_electricity": {"prepare_turn_off_electricity"},
    # put_down_pantograf deliberately excluded -- audited 36/36 mislabeled,
    # every SZ crop under this folder is ground-truth lift_pantograph, see
    # export_mislabeled_audit.py / shape_filter_results.md
    "radiovnik": {"radiovnik"},
    "sign_before_stop": {"sign_before_stop"},
    "sklonovnik": {"sklonovnik"},
    "stanicnik": {"stanicnik"},
    "turn_off_electricity": {"turn_off_electricity"},
    "turn_on_electricity": {"turn_on_electricity"},
    "way_prohibited": {"way_prohibited"},
}

_lookup_cache: dict[tuple[int, int], tuple[list[float], list[float]]] | None = None
_sz_con: sqlite3.Connection | None = None


def _load_lookup() -> dict[tuple[int, int], tuple[list[float], list[float]]]:
    """(frame_idx, track_id) -> (bbox [x0,y0,w,h], segmentation [x1,y1,...])."""
    global _lookup_cache
    if _lookup_cache is not None:
        return _lookup_cache

    with open(MERICI_JIZDA_1_COCO) as f:
        data = json.load(f)

    frame_idx_re = re.compile(r"frame_(\d+)\.png$")
    frame_of_image_id = {}
    for im in data["images"]:
        m = frame_idx_re.search(im["file_name"])
        if m:
            frame_of_image_id[im["id"]] = int(m.group(1))

    lookup = {}
    for a in data["annotations"]:
        frame_idx = frame_of_image_id.get(a["image_id"])
        if frame_idx is None:
            continue
        track_id = a["attributes"].get("track_id")
        if track_id is None:
            continue
        lookup[(frame_idx, track_id)] = (a["bbox"], a["segmentation"][0])

    _lookup_cache = lookup
    return lookup


def _rasterize(bbox, seg: list[float], crop_shape: tuple[int, int]) -> np.ndarray:
    bbox_x0, bbox_y0, bbox_w, bbox_h = bbox
    height, width = crop_shape
    scale_x = width / bbox_w
    scale_y = height / bbox_h

    pts = np.array(seg, dtype=np.float64).reshape(-1, 2)
    pts[:, 0] = (pts[:, 0] - bbox_x0) * scale_x
    pts[:, 1] = (pts[:, 1] - bbox_y0) * scale_y

    mask = np.zeros((height, width), dtype=np.uint8)
    cv2.fillPoly(mask, [pts.astype(np.int32)], 255)
    return mask.astype(bool)


def _sz_connection() -> sqlite3.Connection:
    global _sz_con
    if _sz_con is None:
        _sz_con = sqlite3.connect(str(SZ_DB_PATH))
    return _sz_con


def _sz_lookup(sequence: str, frame_num: str, class_name: str, crop_w: int, crop_h: int):
    """Best-matching (bbox, segmentation) for an SZ-sourced crop: among all
    annotations at this (sequence, frame) whose category maps to
    class_name, picks the one whose bbox size is closest to the crop's own
    pixel size (no track_id in this DB to disambiguate directly)."""
    expected_cats = SZ_CLASS_MAP.get(class_name)
    if not expected_cats:
        return None
    if not SZ_DB_PATH.exists():
        return None

    cur = _sz_connection().cursor()
    cur.execute(
        """
        SELECT a.category_name, a.bbox_x, a.bbox_y, a.bbox_width, a.bbox_height, a.segmentation
        FROM annotations a
        JOIN images i ON a.image_id = i.id
        JOIN sequences s ON i.sequence_id = s.id
        WHERE s.name = ? AND i.file_name LIKE ?
        """,
        (sequence, f"%{frame_num}%"),
    )
    rows = cur.fetchall()
    candidates = [r for r in rows if r[0] in expected_cats]
    if not candidates:
        return None

    def size_dist(row) -> float:
        _, _, _, bw, bh, _ = row
        return (bw - crop_w) ** 2 + (bh - crop_h) ** 2

    best = min(candidates, key=size_dist)
    _, bx, by, bw, bh, seg_str = best
    seg = json.loads(seg_str)[0] if isinstance(seg_str, str) else seg_str[0]
    return (bx, by, bw, bh), seg


def real_foreground_mask(crop_path: Path, crop_shape: tuple[int, int], class_name: str | None = None) -> np.ndarray | None:
    """Returns a boolean foreground mask (True=sign) of shape crop_shape,
    rasterized from the real annotation polygon, or None if this crop isn't
    from a source with recoverable annotations. class_name is required for
    SZ-sourced crops (no track_id to disambiguate without it); merici_jizda_1
    doesn't need it (track_id alone is unambiguous)."""
    name = Path(crop_path).name

    m = FRAME_TRACK_RE.match(name)
    if m and m.group(1) == "merici_jizda_1":
        frame_idx, track_id = int(m.group(2)), int(m.group(3))
        entry = _load_lookup().get((frame_idx, track_id))
        if entry is None:
            return None
        bbox, seg = entry
        return _rasterize(bbox, seg, crop_shape)

    m = SZ_FRAME_RE.match(name)
    if m and class_name is not None:
        sequence, frame_num = m.group(1), m.group(2)
        height, width = crop_shape
        entry = _sz_lookup(sequence, frame_num, class_name, width, height)
        if entry is None:
            return None
        bbox, seg = entry
        return _rasterize(bbox, seg, crop_shape)

    return None


def _validate() -> None:
    crop_path = (
        Path.home() / "Desktop" / "cropped_signs" / "begin_elevated_electricity"
        / "merici_jizda_1" / "merici_jizda_1_frame019520_track78.png"
    )
    crop_rgb = cv2.cvtColor(cv2.imread(str(crop_path)), cv2.COLOR_BGR2RGB)
    h, w = crop_rgb.shape[:2]
    mask = real_foreground_mask(crop_path, (h, w))
    print("mask found:", mask is not None)
    if mask is not None:
        print(f"foreground fraction: {mask.mean():.3f}")

        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        overlay = crop_rgb.copy()
        overlay[~mask] = (overlay[~mask] * 0.3).astype(np.uint8)
        fig, axes = plt.subplots(1, 2, figsize=(6, 3.2))
        axes[0].imshow(crop_rgb)
        axes[0].set_title("Real crop")
        axes[1].imshow(overlay)
        axes[1].set_title("Real-annotation foreground mask\n(dimmed = excluded)")
        for ax in axes:
            ax.set_xticks([])
            ax.set_yticks([])
        plt.tight_layout()
        out_path = SCRIPTS_DIR / "real_annotation_mask_demo.png"
        fig.savefig(out_path, dpi=130)
        print(f"saved {out_path}")


if __name__ == "__main__":
    _validate()
