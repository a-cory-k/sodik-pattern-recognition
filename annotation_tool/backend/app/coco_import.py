"""Import a pre-existing COCO-format annotations file (e.g. ground truth
manually annotated in CVAT for a specific video) into the tool's own
database, matching by image filename instead of re-annotating from scratch.
"""

import json
from pathlib import Path
from typing import Any

CLASS_NAME_ALIASES = {
    "prepare_semaphore": "prepare_for_semaphore",
    "lift_pantograph": "lift_pantograf",
    "lower_pantograph": "put_down_pantograf",
    "put_down_pantograph": "put_down_pantograf",
}


def _normalize_category_name(raw_name: str, known_classes: set[str]) -> str:
    cleaned = raw_name.strip().lower().replace(" ", "_").replace("-", "_")
    cleaned = CLASS_NAME_ALIASES.get(cleaned, cleaned)
    if cleaned in known_classes:
        return cleaned
    return cleaned  # keep as-is even if unknown, so nothing is silently dropped


def _segmentation_to_polygon(segmentation: Any, bbox: list[float] | None) -> list[list[float]] | None:
    """COCO segmentation is normally [[x1,y1,x2,y2,...]] (one flat list per
    polygon part). Falls back to the bbox as a rectangle if segmentation is
    missing, empty, or an RLE mask dict we don't decode here.
    """
    if isinstance(segmentation, list) and len(segmentation) > 0 and isinstance(segmentation[0], list):
        flat = segmentation[0]
        if len(flat) >= 6:  # at least 3 points
            return [[flat[i], flat[i + 1]] for i in range(0, len(flat) - 1, 2)]

    if bbox and len(bbox) == 4:
        x, y, w, h = bbox
        if w > 0 and h > 0:
            return [[x, y], [x + w, y], [x + w, y + h], [x, y + h]]

    return None


def parse_coco_file(json_path: Path, known_classes: set[str]) -> dict:
    """Returns a normalized structure ready to be matched against the db:
        {
            "images": {coco_image_id: file_basename},
            "annotations_by_image": {coco_image_id: [{"polygon", "category_name", "track_id"}, ...]},
            "raw_category_names": set of every raw category name seen,
        }
    """
    with open(json_path) as f:
        data = json.load(f)

    categories = {c["id"]: c["name"] for c in data.get("categories", [])}
    images = {img["id"]: Path(img["file_name"]).name for img in data.get("images", [])}

    raw_category_names: set[str] = set()
    annotations_by_image: dict[int, list[dict]] = {}
    skipped_no_polygon = 0

    for ann in data.get("annotations", []):
        raw_name = categories.get(ann["category_id"], "unknown")
        raw_category_names.add(raw_name)
        category_name = _normalize_category_name(raw_name, known_classes)

        polygon = _segmentation_to_polygon(ann.get("segmentation"), ann.get("bbox"))
        if polygon is None:
            skipped_no_polygon += 1
            continue

        track_id = ann.get("attributes", {}).get("track_id", ann.get("id"))

        annotations_by_image.setdefault(ann["image_id"], []).append({
            "polygon": polygon,
            "category_name": category_name,
            "track_id": int(track_id) if track_id is not None else ann["id"],
        })

    return {
        "images": images,
        "annotations_by_image": annotations_by_image,
        "raw_category_names": raw_category_names,
        "skipped_no_polygon": skipped_no_polygon,
    }
