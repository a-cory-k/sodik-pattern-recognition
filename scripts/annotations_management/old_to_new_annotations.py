import json
import re
from pathlib import Path

OLD_ANNOTATIONS = Path(
    "./output/old_250814_094757.json")
NEW_ANNOTATIONS = Path("./output/new_250814_094757.json")

NEW_CATEGORIES = [
    {"id": 1, "name": "sklonovnik", "supercategory": ""},
    {"id": 2, "name": "prepare for semaphore", "supercategory": ""},
    {"id": 3, "name": "sign before stop", "supercategory": ""},
    {"id": 4, "name": "radiovnik", "supercategory": ""},
    {"id": 5, "name": "way prohibited", "supercategory": ""},
    {"id": 6, "name": "end of platform", "supercategory": ""},
    {"id": 7, "name": "rychlostnik", "supercategory": ""},
    {"id": 8, "name": "stanicnik", "supercategory": ""},
    {"id": 9, "name": "no electricity", "supercategory": ""},
    {"id": 10, "name": "begin elevated electricity", "supercategory": ""},
    {"id": 11, "name": "lift pantograf", "supercategory": ""},
    {"id": 12, "name": "put down pantograf", "supercategory": ""},
    {"id": 13, "name": "prepare low electricity", "supercategory": ""},
    {"id": 14, "name": "prepare turn off electricity", "supercategory": ""},
    {"id": 15, "name": "turn on electricity", "supercategory": ""},
    {"id": 16, "name": "turn off electricity", "supercategory": ""},
]

OLD_NAME_TO_NEW_NAME = {
    "sklonovnik": "sklonovnik",
    "stanicnik": "stanicnik",
    "radiovnik": "radiovnik",
    "kilometrovnik": None,
    "turn off electricity": "turn off electricity",
    "turn on electricity": "turn on electricity",
    "prepare turn off electricity": "prepare turn off electricity",
    "rychlostnik": "rychlostnik",
    "prepare_rychlostnik": None,
    "prepare_slow_rychlostnik": None,
    "no_electricity": "no electricity",
    "prepare_semaphore": "prepare for semaphore",
    "sign_before_stop": "sign before stop",
    "end_of_platform": "end of platform",
    "end_elevated_electricity": "no electricity",
    "begin_elevated_electricity": "begin elevated electricity",
    "way_prohibited": "way prohibited",
    "lift_pantograph": "lift pantograf",
    "lower_pantograph": "put down pantograf",
    "prepare_lower_pantograph": "prepare low electricity",
    "slow_rychlostnik": None,
    "end_slow_rychlostnik": None,
    "end_expiration_rychlostnik": None,
    "stahnete_sberac": "put down pantograf",
}

NEW_CATEGORY_ATTRIBUTE_SCHEMA = {
    "sklonovnik": {
        "increasing": False,
        "first number": -1,
        "second number": -1,
    },
    "prepare for semaphore": {
        "type": "triangle",
        "count of identifiers": -1,
    },
    "sign before stop": {},
    "radiovnik": {
        "number": -1,
        "X": False,
        "vertical": False,
    },
    "way prohibited": {},
    "end of platform": {},
    "rychlostnik": {
        "first number": -1,
        "second number": -1,
    },
    "stanicnik": {
        "first number": -1,
        "second number": -1,
        "is_yellow": False,
        "horizontal": False,
    },
    "no electricity": {
        "direction": "none",
    },
    "begin elevated electricity": {},
    "lift pantograf": {},
    "put down pantograf": {},
    "prepare low electricity": {},
    "prepare turn off electricity": {},
    "turn on electricity": {},
    "turn off electricity": {},
}

ATTRIBUTE_ALIASES = {
    "sklonovnik": {
        "increasing": ["increasing", "increase"],
        "first number": ["first number", "first_number"],
        "second number": ["second number", "second_number"],
    },
    "prepare for semaphore": {
        "type": ["type"],
        "count of identifiers": ["count of identifiers", "count_of_identifiers", "count"],
    },
    "radiovnik": {
        "number": ["number"],
        "X": ["X", "x"],
        "vertical": ["vertical"],
    },
    "rychlostnik": {
        "first number": ["first number", "first_number"],
        "second number": ["second number", "second_number"],
    },
    "stanicnik": {
        "first number": ["first number", "first_number"],
        "second number": ["second number", "second_number"],
        "is_yellow": ["is_yellow", "is yellow", "yellow"],
        "horizontal": ["horizontal"],
    },
    "no electricity": {
        "direction": ["direction"],
    },
}


def normalize_annotation_attributes(
    category_name: str,
    old_attributes: dict,
) -> dict:
    schema = NEW_CATEGORY_ATTRIBUTE_SCHEMA.get(category_name, {})
    aliases_for_category = ATTRIBUTE_ALIASES.get(category_name, {})

    normalized = {}
    for target_key, default_value in schema.items():
        candidates = aliases_for_category.get(target_key, [target_key])
        candidates_with_variants = []
        for candidate in candidates:
            candidates_with_variants.extend(
                [
                    candidate,
                    candidate.replace(" ", "_"),
                    candidate.replace("_", " "),
                ]
            )

        value_found = None
        has_value = False
        for candidate in candidates_with_variants:
            if candidate in old_attributes:
                value_found = old_attributes[candidate]
                has_value = True
                break

        normalized[target_key] = value_found if has_value else default_value

    return normalized


def main() -> None:
    old_data = json.loads(OLD_ANNOTATIONS.read_text())
    categories = old_data.get("categories", [])
    images = old_data.get("images", [])
    annotations = old_data.get("annotations", [])

    old_id_to_old_name = {
        cat["id"]: cat["name"]
        for cat in categories
        if "id" in cat and "name" in cat
    }
    new_name_to_new_id = {cat["name"]: cat["id"] for cat in NEW_CATEGORIES}
    new_id_to_new_name = {cat["id"]: cat["name"] for cat in NEW_CATEGORIES}

    old_id_to_new_id = {}
    removed_class_names = set()

    for old_id, old_name in old_id_to_old_name.items():
        mapped_new_name = OLD_NAME_TO_NEW_NAME.get(old_name)

        if mapped_new_name is None:
            removed_class_names.add(old_name)
            continue

        new_id = new_name_to_new_id.get(mapped_new_name)
        if new_id is None:
            raise ValueError(
                f"Mapped new class '{mapped_new_name}' does not exist in NEW_CATEGORIES."
            )
        old_id_to_new_id[old_id] = new_id

    migrated_annotations = []
    removed_annotations = 0

    for annotation in annotations:
        old_category_id = annotation.get("category_id")
        new_category_id = old_id_to_new_id.get(old_category_id)

        if new_category_id is None:
            removed_annotations += 1
            continue

        updated_annotation = dict(annotation)
        updated_annotation["category_id"] = new_category_id

        original_attributes = annotation.get("attributes")
        if not isinstance(original_attributes, dict):
            original_attributes = {}

        new_category_name = new_id_to_new_name[new_category_id]
        updated_annotation["attributes"] = normalize_annotation_attributes(
            new_category_name,
            original_attributes,
        )

        migrated_annotations.append(updated_annotation)

    image_name_pattern = re.compile(r"^([A-Za-z])(\d+)$")
    migrated_images = []
    updated_images_count = 0
    skipped_images_count = 0

    for image in images:
        updated_image = {
            "id": image.get("id"),
            "width": image.get("width"),
            "height": image.get("height"),
            "file_name": image.get("file_name"),
            "license": image.get("license", 0),
            "flickr_url": image.get("flickr_url", ""),
            "coco_url": image.get("coco_url", ""),
            "date_captured": image.get("date_captured", 0),
        }
        old_file_name = image.get("file_name")

        if not isinstance(old_file_name, str):
            skipped_images_count += 1
            migrated_images.append(updated_image)
            continue

        old_path = Path(old_file_name)
        stem = old_path.stem
        match = image_name_pattern.match(stem)

        if match is None:
            skipped_images_count += 1
            migrated_images.append(updated_image)
            continue

        prefix_letter, number_part = match.groups()
        new_file_name = f"images/{prefix_letter}_{int(number_part):07d}.jpg"
        updated_image["file_name"] = new_file_name
        migrated_images.append(updated_image)
        updated_images_count += 1

    old_data["categories"] = NEW_CATEGORIES
    old_data["images"] = migrated_images
    old_data["annotations"] = migrated_annotations

    NEW_ANNOTATIONS.write_text(json.dumps(
        old_data, ensure_ascii=False, indent=2))

    print(f"Input annotations: {len(annotations)}")
    print(f"Output annotations: {len(migrated_annotations)}")
    print(f"Removed annotations: {removed_annotations}")
    print(f"Removed classes: {sorted(removed_class_names)}")
    print(f"Updated image file names: {updated_images_count}")
    print(f"Skipped image file names: {skipped_images_count}")
    print(f"Saved migrated annotations to: {NEW_ANNOTATIONS}")


if __name__ == "__main__":
    main()
