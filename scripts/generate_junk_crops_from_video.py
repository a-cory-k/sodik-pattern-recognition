"""Generate junk-crop candidates for the reject filter from an annotated video.

Runs the real polygon detector (`processing.process_image_debug`) across
frames of a mounted video sequence and crops every detection whose best IoU
against that frame's OWN ground-truth annotations falls below
`--iou-threshold`. Because the source sequence already has annotations, a
detection can be told apart from a real, labeled sign instead of blindly
harvesting crops from unlabeled footage and risking a real sign ending up in
the junk pile -- a frame with zero annotations contributes every detection
(nothing to match against); a frame with annotations only contributes
detections that don't overlap any of them.

Output goes to a fresh review folder on Desktop, not into viewer_polygons/
junk_crops_diverse directly -- these are unreviewed candidates, meant to be
eyeballed before ever feeding a training run.

Usage:
    uv run python scripts/generate_junk_crops_from_video.py --max-frames 20   # smoke test
    uv run python scripts/generate_junk_crops_from_video.py                  # full run, default sequence
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
for p in (REPO_ROOT, SRC_ROOT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from dataset import SequenceDataset  # noqa: E402
from evaluation import _annotation_polygon, _quad_iou  # noqa: E402
from processing import process_image_debug  # noqa: E402

DEFAULT_SEQUENCE = Path.home() / "mnt" / "sodik" / "Data" / "FoxCom" / "merici_jizda_1_1000"
DEFAULT_OUTPUT = Path.home() / "Desktop" / "candidate_junk_review"


def _crop_polygon(image: np.ndarray, polygon: list[list[float]]) -> np.ndarray | None:
    pts = np.asarray(polygon, dtype=np.float64)
    x1, y1 = pts[:, 0].min(), pts[:, 1].min()
    x2, y2 = pts[:, 0].max(), pts[:, 1].max()
    h, w = image.shape[:2]
    x1, y1 = max(0, int(round(x1))), max(0, int(round(y1)))
    x2, y2 = min(w, int(round(x2))), min(h, int(round(y2)))
    if x2 <= x1 or y2 <= y1:
        return None
    return image[y1:y2, x1:x2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sequence", default=str(DEFAULT_SEQUENCE))
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--iou-threshold", type=float, default=0.3,
                         help="detections at/above this IoU against a GT annotation are treated as real signs, not junk")
    parser.add_argument("--stride", type=int, default=30,
                         help="process every Nth frame -- consecutive video frames are near-duplicates, so this trades density for coverage/runtime")
    parser.add_argument("--max-frames", type=int, default=None, help="stop after this many processed frames (smoke testing)")
    args = parser.parse_args()

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    seq = SequenceDataset(args.sequence)
    print(f"sequence: {seq.sequence_name}  total frames: {len(seq)}  has_annotation: {seq.has_annotation}")
    if not seq.has_annotation:
        raise SystemExit("refusing to run on an unannotated sequence -- can't tell real signs from junk")

    indices = list(range(0, len(seq), args.stride))
    if args.max_frames is not None:
        indices = indices[: args.max_frames]

    saved, skipped_matched, frames_with_annotations = 0, 0, 0
    for count, i in enumerate(indices, start=1):
        sample = seq[i]
        if sample.image is None:
            continue
        if sample.annotations:
            frames_with_annotations += 1

        gt_polygons = [g for a in sample.annotations if (g := _annotation_polygon(a)) is not None]

        detections, _, _ = process_image_debug(sample, run_polygon_detection=True)
        for det in detections:
            if det.polygon is None:
                continue
            det_poly = np.asarray(det.polygon, dtype=np.float64)
            best_iou = max((_quad_iou(gt, det_poly) for gt in gt_polygons), default=0.0)
            if best_iou >= args.iou_threshold:
                skipped_matched += 1
                continue

            crop = _crop_polygon(sample.image, det.polygon)
            if crop is None:
                continue
            category = det.category_name or "unrecognized"
            out_path = output_dir / f"{seq.sequence_name}_frame_{i:06d}_{category}.png"
            n = 1
            while out_path.exists():
                out_path = output_dir / f"{seq.sequence_name}_frame_{i:06d}_{category}_{n}.png"
                n += 1
            cv2.imwrite(str(out_path), crop)
            saved += 1

        if count % 50 == 0 or count == len(indices):
            print(f"  frame {count}/{len(indices)} (video index {i})  saved={saved}  skipped(matched GT)={skipped_matched}")

    print(f"done. frames processed: {len(indices)}  frames with GT annotations: {frames_with_annotations}")
    print(f"saved candidate junk crops: {saved}  (excluded as real-sign matches: {skipped_matched})")
    print(f"review before using for training: {output_dir}")


if __name__ == "__main__":
    main()
