import json
import os
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping

import cv2
from loguru import logger

from annotation_classes import (
    CATEGORY_ATTR_MAP,
    CATEGORY_DEFAULT_ID,
    Category,
    InstanceAnnotation,
    ImageSample,
    Track,
    resolve_category,
)

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp")
VIDEO_EXTENSIONS = (".mp4",)
ATTRIBUTE_EXPORT_NAMES = {
    "first_number": "first number",
    "second_number": "second number",
    "count_of_identifiers": "count of identifiers",
}


class Dataset:
    """
    Abstract base class for datasets.
    """

    def __len__(self) -> int:
        raise NotImplementedError

    def __getitem__(self, index: int) -> Any:
        raise NotImplementedError


class SequenceDataset(Dataset):
    def __init__(self, sequence_path: Path | str, load_annotations: bool = True):
        """
        Args:
            sequence_path: Path to the specific sequence directory.
                           Structure expected:
                           sequence_path/
                               images/
                               annotations.json
        """
        self.original_sequence_path = sequence_path
        self.sequence_path = os.path.expanduser(str(sequence_path))
        self.sequence_path = os.path.abspath(self.sequence_path)
        self.sequence_name = os.path.basename(self.sequence_path)
        self.dataset_root = os.path.dirname(self.sequence_path)

        logger.debug(
            f"Initializing SequenceDataset sequence='{self.sequence_name}' | absolute_path={self.sequence_path}"
        )

        self.tracks: dict[int, Track] = {}
        self.samples: list[ImageSample] = []
        self.categories: dict[int, str] = {}
        self.category_by_file_id: dict[int, Category] = {}
        self.file_id_by_category: dict[Category, int] = {}
        self.image_metadata_by_id: dict[int, dict[str, Any]] = {}
        self.image_metadata_by_filename: dict[str, dict[str, Any]] = {}

        self.has_annotation = False
        self.annotations_loaded = False
        self.image_count = 0
        self.formats: list[str] = []
        self.annotation_file: str | None = None
        self.video_path: str | None = None
        self.video_frame_count = 0
        self.video_frame_name_start = 1

        self._scan_filesystem(load_annotations=load_annotations)

    def _scan_filesystem(self, load_annotations: bool) -> None:
        """
        Scans the sequence directory to build an index of samples.
        """
        if not os.path.isdir(self.sequence_path):
            logger.error(f"Error: Directory {self.sequence_path} not found.")
            return

        images_dir = self._resolve_images_dir()
        video_path = None
        if images_dir is None:
            video_path = self._resolve_video_path()

        if images_dir is None and video_path is None:
            logger.warning(f"No images or MP4 video found in {self.sequence_path}")
            return

        if video_path is not None:
            self.video_path = video_path

        anno_file = os.path.join(self.sequence_path, "annotations.json")
        if not os.path.exists(anno_file):
            candidate = os.path.join(
                self.sequence_path, "instances_default.json")
            if os.path.exists(candidate):
                anno_file = candidate

        if os.path.exists(anno_file):
            self.annotation_file = anno_file
            self.has_annotation = True
            if load_annotations:
                logger.debug(f"Loading annotations from {anno_file}")
                loaded_annotations = self._load_annotations(anno_file)
                if loaded_annotations is None:
                    logger.warning(f"Failed to load annotations from {anno_file}")
                    image_ids, annotations = {}, {}
                    self.has_annotation = False
                else:
                    image_ids, annotations = loaded_annotations
                    self.annotations_loaded = True
            else:
                image_ids, annotations = {}, {}
        else:
            image_ids, annotations = {}, {}
            self.has_annotation = False

        found_formats: set[str] = set()

        if video_path is not None:
            self._scan_video(video_path, image_ids, annotations, found_formats)
            self.formats = sorted(found_formats)
            logger.debug(
                f"Sequence '{self.sequence_name}' indexing summary | annotation_exists={os.path.exists(anno_file)} | annotations_loaded={self.annotations_loaded} | samples={len(self.samples)} | formats={self.formats}"
            )
            return

        try:
            assert images_dir is not None
            files = sorted(os.listdir(images_dir))
        except OSError as exc:
            logger.warning(f"Failed to list images in {images_dir}: {exc}")
            return

        for fname in files:
            if not fname.lower().endswith(IMAGE_EXTENSIONS):
                continue

            self.image_count += 1
            full_path = os.path.join(images_dir, fname)
            found_formats.add(os.path.splitext(fname)[1].lower())

            sample = ImageSample(
                image_path=full_path,
                sequence_name=self.sequence_name,
                filename=fname,
            )

            if self.annotations_loaded:
                image_id = image_ids.get(fname)
                if image_id is None:
                    logger.warning(
                        f"Image {fname} in {self.sequence_name} is not listed in the annotation file."
                    )
                else:
                    sample.id = image_id
                    sample.annotations = annotations.get(image_id, [])

            self.samples.append(sample)

        self.formats = sorted(found_formats)
        logger.debug(
            f"Sequence '{self.sequence_name}' indexing summary | annotation_exists={os.path.exists(anno_file)} | annotations_loaded={self.annotations_loaded} | samples={len(self.samples)} | formats={self.formats}"
        )

    def _resolve_images_dir(self) -> str | None:
        images_dir = os.path.join(self.sequence_path, "images")
        if os.path.isdir(images_dir):
            return images_dir
        image_files = [
            fname for fname in os.listdir(self.sequence_path)
            if fname.lower().endswith(IMAGE_EXTENSIONS)
        ]
        if image_files:
            return self.sequence_path
        return None

    def _resolve_video_path(self) -> str | None:
        video_files = [
            fname for fname in sorted(os.listdir(self.sequence_path))
            if fname.lower().endswith(VIDEO_EXTENSIONS)
        ]
        if not video_files:
            return None
        if len(video_files) > 1:
            logger.warning(
                f"Multiple MP4 files found in {self.sequence_path}; using {video_files[0]}."
            )
        return os.path.join(self.sequence_path, video_files[0])

    def _scan_video(
        self,
        video_path: str,
        image_ids: dict[str, int],
        annotations: dict[int, list[InstanceAnnotation]],
        found_formats: set[str],
    ) -> None:
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            logger.warning(f"Failed to open video: {video_path}")
            return

        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        if frame_count <= 0:
            logger.warning(f"Video has no readable frame count: {video_path}")
            return

        self.video_frame_count = frame_count
        self.video_frame_name_start = 0 if "frame_000000.png" in image_ids else 1
        found_formats.add(".mp4")
        for frame_index in range(frame_count):
            self.image_count += 1
            filename = f"frame_{frame_index + self.video_frame_name_start:06d}.png"
            sample = ImageSample(
                image_path=f"{video_path}#{frame_index}",
                sequence_name=self.sequence_name,
                filename=filename,
            )

            if self.annotations_loaded:
                image_id = image_ids.get(filename)
                if image_id is None:
                    logger.warning(
                        f"Frame {filename} in {self.sequence_name} is not listed in the annotation file."
                    )
                else:
                    sample.id = image_id
                    sample.annotations = annotations.get(image_id, [])

            self.samples.append(sample)

    def _load_annotations(
        self, anno_file: str
    ) -> tuple[dict[str, int], dict[int, list[InstanceAnnotation]]] | None:
        with open(anno_file, "r") as f:
            data = json.load(f)

        if not data:
            logger.warning(f"Annotation file {anno_file} is empty.")
            return None

        if not isinstance(data, dict):
            logger.warning(
                f"Annotation file {anno_file} is not a JSON object and cannot be parsed as COCO."
            )
            return None

        if not all(k in data for k in ["images", "annotations", "categories"]):
            logger.warning(
                f"Annotation file {anno_file} is not in the expected COCO format."
            )
            return None

        image_ids: dict[str, int] = {}
        for img in data.get("images", []):
            img_id = img.get("id")
            file_name_path = img.get("file_name")
            if img_id is not None and file_name_path is not None:
                fname = os.path.basename(file_name_path)
                image_ids[fname] = int(img_id)
                metadata = dict(img)
                metadata["file_name"] = file_name_path
                self.image_metadata_by_id[int(img_id)] = metadata
                self.image_metadata_by_filename[fname] = metadata

        for category_record in data.get("categories", []):
            raw_category_id = category_record.get("id")
            raw_category_name = category_record.get("name")
            try:
                file_category_id = int(raw_category_id)
                category = resolve_category(raw_category_name)
            except (TypeError, ValueError) as exc:
                logger.warning(
                    f"Unknown category record {category_record!r}: {exc}. Annotations using it will be skipped."
                )
                continue
            self.categories[file_category_id] = category.value
            self.category_by_file_id[file_category_id] = category
            self.file_id_by_category.setdefault(category, file_category_id)

        logger.debug(f"Loaded categories: {self.categories}")

        annotations_data = data.get("annotations", [])

        def _normalized_attrs(raw_attrs: Any) -> dict[str, Any]:
            if isinstance(raw_attrs, dict):
                source = raw_attrs
            else:
                try:
                    source = dict(raw_attrs)
                except (TypeError, ValueError):
                    source = {}
            return {
                str(key).strip().replace(" ", "_"): value
                for key, value in source.items()
            }

        def _parse_track_id(raw_track_id: Any) -> int | None:
            if raw_track_id is None:
                return None
            if isinstance(raw_track_id, str):
                raw_track_id = raw_track_id.strip()
                if raw_track_id == "":
                    return None
            try:
                return int(raw_track_id)
            except (TypeError, ValueError):
                return None

        max_existing_track_id = -1
        for annotation in annotations_data:
            attrs = _normalized_attrs(annotation.get("attributes", {}))
            parsed_track_id = _parse_track_id(attrs.get("track_id"))
            if parsed_track_id is not None:
                max_existing_track_id = max(
                    max_existing_track_id, parsed_track_id)

        next_generated_track_id = max_existing_track_id + 1
        generated_track_ids = 0
        invalid_track_ids = 0

        annotations: dict[int, list[InstanceAnnotation]] = {}
        for annotation in annotations_data:
            ann_id = annotation.get("id")
            attrs_dict = _normalized_attrs(annotation.get("attributes", {}))
            raw_track_id = attrs_dict.get("track_id")
            track_id = _parse_track_id(raw_track_id)
            image_id = annotation.get("image_id")
            image_id = int(image_id) if image_id is not None else None
            try:
                category_id = int(annotation.get("category_id"))
            except (TypeError, ValueError):
                logger.warning(
                    f"Annotation {ann_id} has invalid category_id={annotation.get('category_id')!r}. Skipping annotation."
                )
                continue
            category = self.category_by_file_id.get(category_id)
            if category is None:
                logger.warning(
                    f"Unknown category {category_id} in annotation {ann_id}. Skipping annotation."
                )
                continue

            if track_id is None:
                if raw_track_id is not None:
                    invalid_track_ids += 1
                    logger.warning(
                        f"Annotation {ann_id} has invalid track_id={raw_track_id!r}. Assigning generated track_id={next_generated_track_id}."
                    )
                track_id = next_generated_track_id
                next_generated_track_id += 1
                generated_track_ids += 1

            attrs_dict.pop("track_id", None)
            attrs_dict.pop("keyframe", None)
            is_occluded = bool(attrs_dict.pop("occluded", False))
            display_attrs = dict(attrs_dict)

            for key, value in list(attrs_dict.items()):
                if isinstance(value, (int, float)) and value == -1:
                    attrs_dict[key] = None

            track = self.tracks.get(track_id)
            if track is None:
                cat_class = CATEGORY_ATTR_MAP[category]

                try:
                    category_attributes = cat_class(**attrs_dict)
                except TypeError as exc:
                    logger.warning(
                        f"Track {track_id} has unexpected attributes for {cat_class.__name__}: {exc}. Extras will be ignored in object."
                    )
                    valid_keys = cat_class.__annotations__.keys()
                    filtered = {
                        key: value for key, value in attrs_dict.items() if key in valid_keys
                    }
                    category_attributes = cat_class(**filtered)

                track = Track(
                    track_id=track_id,
                    category=category,
                    category_attributes=category_attributes,
                    annotations=[],
                )
                self.tracks[track_id] = track

            polygon = _annotation_polygon(annotation.get("segmentation"))
            if polygon is None:
                logger.warning(
                    f"Annotation {ann_id} has unsupported or invalid segmentation. Skipping annotation."
                )
                continue

            instance_ann = InstanceAnnotation(
                track_id=track_id,
                category=category,
                polygon=polygon,
                id=annotation.get("id"),
                image_id=image_id,
                is_occluded=is_occluded,
                attributes=track.category_attributes,
                raw_attributes=display_attrs,
            )
            instance_ann.area = annotation.get("area")
            instance_ann.bbox = annotation.get("bbox")

            track.annotations.append(instance_ann)
            annotations.setdefault(image_id, []).append(instance_ann)

        if generated_track_ids > 0:
            logger.info(
                f"Generated {generated_track_ids} new track_ids for annotations without track_id"
                + (
                    f" ({invalid_track_ids} had invalid non-empty values)."
                    if invalid_track_ids > 0
                    else "."
                )
            )

        return image_ids, annotations

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> ImageSample:
        """
        Lazy loading: Image is read from disk only when requested.
        """
        sample_info = self.samples[index]

        if self.video_path is not None:
            image = self._read_video_frame(index)
        else:
            image = cv2.imread(sample_info.image_path, cv2.IMREAD_COLOR)
        if image is None:
            logger.warning(f"Failed to read image: {sample_info.image_path}")

        return ImageSample(
            image_path=sample_info.image_path,
            sequence_name=sample_info.sequence_name,
            filename=sample_info.filename,
            id=sample_info.id,
            annotations=sample_info.annotations,
            image=image,
        )

    def _read_video_frame(self, index: int) -> Any | None:
        if self.video_path is None:
            return None
        cap = cv2.VideoCapture(self.video_path)
        if not cap.isOpened():
            logger.warning(f"Failed to open video: {self.video_path}")
            return None
        cap.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, frame = cap.read()
        cap.release()
        if not ok:
            logger.warning(
                f"Failed to read frame {index} from video: {self.video_path}")
            return None
        return frame

    def select_indices(self, filenames: Iterable[str], annotated_only: bool) -> list[int]:
        """
        Selects sample indices based on provided filenames and annotation filter.
        Args:
            filenames: List of sample filenames to include. If empty, includes all.
            annotated_only: If True, only include samples that have annotations.
        Returns:
            List of selected sample indices.
        """
        if filenames:
            index_by_filename = {
                sample.filename: idx for idx, sample in enumerate(self.samples)
            }
            indices = [
                index_by_filename[name] for name in filenames if name in index_by_filename
            ]
        else:
            indices = list(range(len(self)))

        if annotated_only:
            indices = [idx for idx in indices if self.samples[idx].annotations]
        return indices

    def to_coco_annotations(
        self,
        annotations: Iterable[InstanceAnnotation],
        *,
        description: str | None = None,
    ) -> dict[str, Any]:
        """
        Serialize annotations as the COCO dialect accepted by CVAT.

        Detector records must be InstanceAnnotation instances. Each detection
        must reference an image in this sequence by image_id or filename.
        """
        normalized_annotations = self._normalized_export_annotations(annotations)

        used_category_ids = {
            int(annotation["category_id"]) for annotation in normalized_annotations
        }
        categories = [
            {
                "id": int(category_id),
                "name": self._category_name_for_export(
                    category_id, normalized_annotations),
                "supercategory": "",
            }
            for category_id in sorted(used_category_ids)
        ]
        for annotation in normalized_annotations:
            annotation.pop("_category_name", None)

        return {
            "licenses": [{"name": "", "id": 0, "url": ""}],
            "info": {
                "contributor": "",
                "date_created": "",
                "description": description
                or f"Serialized annotations for sequence {self.sequence_name}",
                "url": "",
                "version": "1.0",
                "year": "",
            },
            "categories": categories,
            "images": self._export_images(),
            "annotations": normalized_annotations,
        }

    def save_annotations_json(
        self,
        annotations: Iterable[InstanceAnnotation],
        output_path: Path | str | None = None,
        *,
        description: str | None = None,
    ) -> Path:
        """
        Write detector annotations as annotations.json and return the written path.
        """
        target = (
            Path(output_path).expanduser()
            if output_path is not None
            else Path(self.sequence_path) / "annotations.json"
        )
        coco = self.to_coco_annotations(
            annotations=annotations,
            description=description,
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(coco, indent=2), encoding="utf-8")
        logger.info(f"Wrote annotations to {target}")
        return target

    def _normalized_export_annotations(
        self, annotations: Iterable[InstanceAnnotation]
    ) -> list[dict[str, Any]]:
        records = list(annotations)
        for record in records:
            if not isinstance(record, InstanceAnnotation):
                raise TypeError(
                    "SequenceDataset annotations export only accepts InstanceAnnotation instances."
                )

        normalized: list[dict[str, Any]] = []
        export_category_ids = self._export_category_ids_for_records(records)
        next_annotation_id = 1
        for record in records:
            annotation_id = record.id
            if annotation_id is None:
                annotation_id = next_annotation_id
            next_annotation_id = max(next_annotation_id, int(annotation_id) + 1)

            image_id = self._export_image_id(record)
            category_id = export_category_ids[record.category]

            is_mask_segmentation = record.segmentation is not None
            if record.segmentation is None:
                segmentation = self._polygon_to_coco_segmentation(record)
            else:
                segmentation = self._mask_to_coco_rle(record.segmentation)

            attrs = self._export_attributes(record)
            attrs["track_id"] = int(record.track_id)

            normalized_record: dict[str, Any] = {
                "id": int(annotation_id),
                "image_id": int(image_id),
                "category_id": int(category_id),
                "segmentation": segmentation,
                "area": float(record.area),
                "bbox": [float(value) for value in record.bbox],
                "iscrowd": 1 if is_mask_segmentation else 0,
                "attributes": attrs,
            }
            normalized_record["_category_name"] = self._category_name_for_detection(
                record)

            if record.score is not None:
                normalized_record["score"] = float(record.score)

            normalized.append(normalized_record)

        return normalized

    def _export_category_ids_for_records(
        self, records: Iterable[InstanceAnnotation]
    ) -> dict[Category, int]:
        categories = [record.category for record in records]
        export_ids: dict[Category, int] = {
            category: self.file_id_by_category[category]
            for category in categories
            if category in self.file_id_by_category
        }
        used_ids = set(self.categories)
        used_ids.update(export_ids.values())

        for category in categories:
            if category in export_ids:
                continue
            preferred_id = CATEGORY_DEFAULT_ID[category]
            if preferred_id not in used_ids:
                export_ids[category] = preferred_id
                used_ids.add(preferred_id)
                continue
            next_id = max(used_ids, default=0) + 1
            while next_id in used_ids:
                next_id += 1
            export_ids[category] = next_id
            used_ids.add(next_id)
        return export_ids

    def _export_image_id(self, record: InstanceAnnotation) -> int:
        image_id = record.image_id
        sample_from_filename = None
        if record.filename is not None:
            sample_from_filename = self._sample_by_filename(record.filename)

        if image_id is not None:
            image_id = int(image_id)
            known_image_ids = {
                int(sample.id) for sample in self.samples if sample.id is not None
            }
            if not known_image_ids and sample_from_filename is None:
                raise ValueError(
                    "InstanceAnnotation with image_id requires loaded dataset image ids or a matching filename."
                )
            if known_image_ids and image_id not in known_image_ids:
                raise ValueError(
                    f"InstanceAnnotation image_id={image_id} is not in sequence '{self.sequence_name}'."
                )
            if (
                sample_from_filename is not None
                and sample_from_filename.id is not None
                and int(sample_from_filename.id) != image_id
            ):
                raise ValueError(
                    f"InstanceAnnotation filename='{record.filename}' does not match image_id={image_id}."
                )
            return image_id

        if sample_from_filename is None:
            raise ValueError("Annotation is missing image_id or filename.")

        if sample_from_filename.id is None:
            return self._generated_image_id_for_sample(sample_from_filename)
        return int(sample_from_filename.id)

    def _export_category_id(self, record: InstanceAnnotation) -> int:
        return self._export_category_ids_for_records([record])[record.category]

    def _sample_by_filename(self, filename: str) -> ImageSample:
        for sample in self.samples:
            if sample.filename == filename:
                return sample
        raise ValueError(
            f"Annotation references unknown filename '{filename}' in sequence '{self.sequence_name}'."
        )

    def _generated_image_id_for_sample(self, sample: ImageSample) -> int:
        for index, current in enumerate(self.samples, start=1):
            if current.filename == sample.filename:
                return index
        raise ValueError(f"Sample not found: {sample.filename}")

    def _export_attributes(self, record: InstanceAnnotation) -> dict[str, Any]:
        attrs = record.export_attributes()
        attrs["occluded"] = bool(record.is_occluded)

        attrs.setdefault("keyframe", True)

        exported: dict[str, Any] = {}
        for key, value in attrs.items():
            if value is None:
                continue
            export_key = ATTRIBUTE_EXPORT_NAMES.get(str(key), str(key))
            exported[export_key] = value
        return exported

    def _polygon_to_coco_segmentation(
        self, record: InstanceAnnotation
    ) -> list[list[float]]:
        return [[coord for point in record.polygon_points for coord in point]]

    def _mask_to_coco_rle(self, mask: list[list[float]]) -> dict[str, Any]:
        height = len(mask)
        width = len(mask[0]) if height else 0
        counts: list[int] = []
        current_value = 0
        run_length = 0

        for x in range(width):
            for y in range(height):
                value = 1 if mask[y][x] else 0
                if value == current_value:
                    run_length += 1
                    continue
                counts.append(run_length)
                run_length = 1
                current_value = value
        counts.append(run_length)

        return {
            "size": [height, width],
            "counts": counts,
        }

    def _export_images(self) -> list[dict[str, Any]]:
        images: list[dict[str, Any]] = []
        for index, sample in enumerate(self.samples, start=1):
            image_id = int(sample.id) if sample.id is not None else index
            metadata = (
                self.image_metadata_by_id.get(image_id)
                or self.image_metadata_by_filename.get(sample.filename)
                or {}
            )
            image_record = {
                "id": image_id,
                "file_name": metadata.get("file_name")
                or self._export_file_name(sample.filename),
                "license": metadata.get("license", 0),
                "flickr_url": metadata.get("flickr_url", ""),
                "coco_url": metadata.get("coco_url", ""),
                "date_captured": metadata.get("date_captured", 0),
            }
            width, height = self._image_dimensions_for_export(sample, metadata)
            if width is not None and height is not None:
                image_record["width"] = int(width)
                image_record["height"] = int(height)
            images.append(image_record)
        return images

    def _export_file_name(self, filename: str) -> str:
        if self.video_path is not None:
            return filename
        images_dir = self._resolve_images_dir()
        if images_dir is not None and os.path.basename(images_dir) == "images":
            return f"images/{filename}"
        return filename

    def _image_dimensions_for_export(
        self, sample: ImageSample, metadata: Mapping[str, Any]
    ) -> tuple[int | None, int | None]:
        if metadata.get("width") is not None and metadata.get("height") is not None:
            return int(metadata["width"]), int(metadata["height"])

        if sample.image is not None:
            height, width = sample.image.shape[:2]
            return int(width), int(height)

        if self.video_path is not None:
            cap = cv2.VideoCapture(self.video_path)
            if not cap.isOpened():
                return None, None
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            cap.release()
            return width, height

        image = cv2.imread(sample.image_path, cv2.IMREAD_COLOR)
        if image is None:
            return None, None
        height, width = image.shape[:2]
        return int(width), int(height)

    def _category_name_for_export(
        self,
        category_id: int,
        annotations: list[dict[str, Any]],
    ) -> str:
        if category_id in self.categories:
            return self.categories[category_id]
        for annotation in annotations:
            if int(annotation["category_id"]) == int(category_id):
                category_name = annotation.get("_category_name")
                if category_name:
                    return str(category_name)
        logger.warning(
            f"Category {category_id} is missing a name; using category_{category_id}."
        )
        return f"category_{category_id}"

    def _category_name_for_detection(self, record: InstanceAnnotation) -> str:
        return record.category.value


def _annotation_polygon(segmentation: Any) -> list[list[float]] | None:
    if not isinstance(segmentation, list) or not segmentation:
        return None
    first_polygon = segmentation[0]
    if not isinstance(first_polygon, list) or len(first_polygon) < 6:
        return None
    if len(first_polygon) % 2 != 0:
        return None
    try:
        return [
            [float(first_polygon[idx]), float(first_polygon[idx + 1])]
            for idx in range(0, len(first_polygon), 2)
        ]
    except (TypeError, ValueError):
        return None


class DataLoader:
    def __init__(
        self,
        dataset: Dataset,
        batch_size: int = 1,
        shuffle: bool = False,
        num_workers: int = 0,
    ):
        self.dataset = dataset
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.num_workers = num_workers

    def __iter__(self) -> Iterator[list[Any]]:
        sequence_name = getattr(
            self.dataset, "sequence_name", type(self.dataset).__name__)
        logger.debug(
            f"Creating DataLoader iterator | dataset_type='{type(self.dataset).__name__}' | "
            f"sequence='{sequence_name}' | batch_size={self.batch_size} | shuffle={self.shuffle} | "
            f"num_workers={self.num_workers} | dataset_len={len(self.dataset)}"
        )

        indices = list(range(len(self.dataset)))
        if self.shuffle:
            random.shuffle(indices)

        batch_indices: list[int] = []

        executor = None
        if self.num_workers > 0:
            executor = ThreadPoolExecutor(max_workers=self.num_workers)

        for idx in indices:
            batch_indices.append(idx)

            if len(batch_indices) == self.batch_size:
                if executor:
                    yield list(executor.map(self.dataset.__getitem__, batch_indices))
                else:
                    yield [self.dataset[i] for i in batch_indices]
                batch_indices = []

        if batch_indices:
            if executor:
                yield list(executor.map(self.dataset.__getitem__, batch_indices))
            else:
                yield [self.dataset[i] for i in batch_indices]

        if executor:
            executor.shutdown()
