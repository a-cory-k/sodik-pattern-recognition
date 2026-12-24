#!/usr/bin/env python3
import argparse
import json
from pathlib import Path
from typing import Any

import cv2


def _polygon_area(points: list[tuple[float, float]]) -> float:
    area = 0.0
    n = len(points)
    for i in range(n):
        x1, y1 = points[i]
        x2, y2 = points[(i + 1) % n]
        area += x1 * y2 - x2 * y1
    return abs(area) * 0.5


def _bbox_from_points(points: list[tuple[float, float]]) -> list[float]:
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    min_x = min(xs)
    min_y = min(ys)
    max_x = max(xs)
    max_y = max(ys)
    return [min_x, min_y, max_x - min_x, max_y - min_y]


def convert_aruco_to_coco(
    annotations_dir: Path,
    images_dir: Path,
    output_file: Path,
) -> dict[str, Any]:
    if not annotations_dir.exists() or not annotations_dir.is_dir():
        raise FileNotFoundError(
            f"Annotations dir not found: {annotations_dir}")
    if not images_dir.exists() or not images_dir.is_dir():
        raise FileNotFoundError(f"Images dir not found: {images_dir}")

    json_files = sorted(annotations_dir.glob("*.json"))

    coco: dict[str, Any] = {
        "licenses": [{"name": "", "id": 0, "url": ""}],
        "info": {
            "contributor": "",
            "date_created": "",
            "description": "ArUco annotations converted to COCO",
            "url": "",
            "version": "1.0",
            "year": "",
        },
        "categories": [
            {"id": 1, "name": "ArUcoMarker", "supercategory": ""}
        ],
        "images": [],
        "annotations": [],
    }

    next_image_id = 1
    next_annotation_id = 1
    image_id_by_stem: dict[str, int] = {}

    skipped_missing_image = 0
    skipped_invalid_json = 0
    skipped_invalid_marker = 0

    for json_path in json_files:
        stem = json_path.stem
        image_path = images_dir / f"{stem}.png"

        if not image_path.exists():
            skipped_missing_image += 1
            continue

        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            skipped_missing_image += 1
            continue

        height, width = image.shape[:2]
        image_id = next_image_id
        next_image_id += 1
        image_id_by_stem[stem] = image_id

        coco["images"].append(
            {
                "id": image_id,
                "width": int(width),
                "height": int(height),
                "file_name": f"images/{image_path.name}",
                "license": 0,
                "flickr_url": "",
                "coco_url": "",
                "date_captured": 0,
            }
        )

        try:
            payload = json.loads(json_path.read_text())
        except json.JSONDecodeError:
            skipped_invalid_json += 1
            continue

        markers = payload.get("markers", [])
        if not isinstance(markers, list):
            skipped_invalid_json += 1
            continue

        for marker in markers:
            aruco_id = marker.get("id")
            corners = marker.get("corners")

            if not isinstance(aruco_id, int) or not isinstance(corners, list) or len(corners) < 3:
                skipped_invalid_marker += 1
                continue

            points: list[tuple[float, float]] = []
            valid = True
            for corner in corners:
                x = corner.get("x") if isinstance(corner, dict) else None
                y = corner.get("y") if isinstance(corner, dict) else None
                if not isinstance(x, (int, float)) or not isinstance(y, (int, float)):
                    valid = False
                    break
                points.append((float(x), float(y)))

            if not valid:
                skipped_invalid_marker += 1
                continue

            segmentation = [[coord for pt in points for coord in pt]]
            area = _polygon_area(points)
            bbox = _bbox_from_points(points)

            coco["annotations"].append(
                {
                    "id": next_annotation_id,
                    "image_id": image_id,
                    "category_id": 1,
                    "segmentation": segmentation,
                    "area": area,
                    "bbox": bbox,
                    "iscrowd": 0,
                    "attributes": {
                        "occluded": False,
                        "track_id": aruco_id,
                        "keyframe": True,
                        "aruco_id": aruco_id,
                    },
                }
            )
            next_annotation_id += 1

    output_file.parent.mkdir(parents=True, exist_ok=True)
    output_file.write_text(json.dumps(coco, indent=2))

    print(f"Wrote COCO annotations to: {output_file}")
    print(f"Images: {len(coco['images'])}")
    print(f"Annotations: {len(coco['annotations'])}")
    if skipped_missing_image:
        print(f"Skipped (missing/unreadable image): {skipped_missing_image}")
    if skipped_invalid_json:
        print(f"Skipped (invalid json): {skipped_invalid_json}")
    if skipped_invalid_marker:
        print(f"Skipped (invalid marker): {skipped_invalid_marker}")

    return coco


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert ArUco per-image JSON annotations to one COCO annotations.json"
    )
    parser.add_argument(
        "--annotations-dir",
        type=Path,
        default=Path("../ArUco/video_6/corrected_annotations"),
        help="Directory with ArUco JSON files",
    )
    parser.add_argument(
        "--images-dir",
        type=Path,
        default=Path("../ArUco/video_6"),
        help="Directory with PNG images matching JSON stems",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("../ArUco/video_6/annotations.json"),
        help="Output COCO annotations file path",
    )

    args = parser.parse_args()

    convert_aruco_to_coco(
        annotations_dir=args.annotations_dir.expanduser(),
        images_dir=args.images_dir.expanduser(),
        output_file=args.output.expanduser(),
    )


if __name__ == "__main__":
    main()
