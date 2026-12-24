"""Collects REALISTIC hard-negative junk crops by running the actual
classical Hough polygon detector on real merici_jizda_1 footage --
motivated by a live screenshot showing many fence/wire/train-panel false
positives that junk_crops_diverse (weather/lighting-themed, no
structural railway imagery) never covered.

For each candidate polygon the detector proposes, crops its bounding box
and saves it. Does NOT attempt automated ground-truth cross-referencing
(the raw-frame numbering scheme's correspondence to the COCO annotation
file's image_id is uncertain) -- instead saves everything for visual
spot-check before being treated as confirmed junk, to avoid
contaminating the negative set with real signs the detector correctly
found.

Usage: python collect_hard_negative_junk.py
Output: scripts/hard_negative_junk/<frame>_<i>.png + candidates.json (metadata)
"""

import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from annotation_classes import ImageSample  # noqa: E402
from processing import process_image_debug  # noqa: E402

OUT_DIR = Path(__file__).resolve().parent / "hard_negative_junk"
OUT_DIR.mkdir(exist_ok=True)

FRAME_DIRS = [
    Path.home() / "Desktop" / "merici_jizda_1_1300s_1000_frames",
    Path.home() / "Desktop" / "merici_jizda_1_1580s_1000_frames",
]
N_FRAMES = 20  # per directory -- 7-8s/frame, so ~40 frames total ~5-6min


def quad_to_bbox(quad, w, h):
    x0, y0 = quad[:, 0].min(), quad[:, 1].min()
    x1, y1 = quad[:, 0].max(), quad[:, 1].max()
    x0, y0 = max(0, int(np.floor(x0))), max(0, int(np.floor(y0)))
    x1, y1 = min(w, int(np.ceil(x1))), min(h, int(np.ceil(y1)))
    if x1 <= x0 or y1 <= y0:
        return None
    return x0, y0, x1, y1


def main() -> None:
    frame_paths = []
    for d in FRAME_DIRS:
        paths = sorted(d.glob("*.jpg"))
        step = max(1, len(paths) // N_FRAMES)
        frame_paths.extend(paths[::step][:N_FRAMES])
    print(f"Processing {len(frame_paths)} frames...")

    metadata = []
    t0 = time.time()
    for fi, fp in enumerate(frame_paths, 1):
        img = cv2.imread(str(fp))
        if img is None:
            continue
        h, w = img.shape[:2]
        sample = ImageSample(image_path=str(fp), sequence_name="hard_negative_collect", filename=fp.name, image=img)
        try:
            _detections, _elapsed_ms, debug = process_image_debug(sample, output_dir=Path("/tmp/detector_debug"))
        except Exception as e:
            print(f"  [{fi}/{len(frame_paths)}] {fp.name}: FAILED ({e})")
            continue

        n_saved = 0
        for i, poly in enumerate(debug.polygons):
            bbox = quad_to_bbox(np.asarray(poly), w, h)
            if bbox is None:
                continue
            x0, y0, x1, y1 = bbox
            if min(x1 - x0, y1 - y0) < 10:
                continue
            crop = img[y0:y1, x0:x1]
            out_name = f"{fp.stem}_{i:03d}.png"
            cv2.imwrite(str(OUT_DIR / out_name), crop)
            metadata.append({"crop": out_name, "source_frame": fp.name, "bbox": [x0, y0, x1, y1]})
            n_saved += 1

        elapsed = time.time() - t0
        print(f"  [{fi}/{len(frame_paths)}] {fp.name}: {n_saved} candidates ({elapsed:.0f}s elapsed)")

    (OUT_DIR / "candidates.json").write_text(json.dumps(metadata, indent=2))
    print(f"\nTotal candidates saved: {len(metadata)}")
    print(f"Saved to {OUT_DIR}")


if __name__ == "__main__":
    main()
