from __future__ import annotations

from dataclasses import asdict, dataclass, field, is_dataclass
from enum import StrEnum
from typing import Any, Mapping, Union


class Category(StrEnum):
    ARUCO_MARKER = "ArUcoMarker"
    SKLONOVNIK = "sklonovnik"
    PREPARE_FOR_SEMAPHORE = "prepare for semaphore"
    RADIOVNIK = "radiovnik"
    RYCHLOSTNIK = "rychlostnik"
    STANICNIK = "stanicnik"
    NO_ELECTRICITY = "no electricity"
    SIGN_BEFORE_STOP = "sign before stop"
    WAY_PROHIBITED = "way prohibited"
    END_OF_PLATFORM = "end of platform"
    BEGIN_ELEVATED_ELECTRICITY = "begin elevated electricity"
    LIFT_PANTOGRAF = "lift pantograf"
    PUT_DOWN_PANTOGRAF = "put down pantograf"
    PREPARE_LOW_ELECTRICITY = "prepare low electricity"
    PREPARE_TURN_OFF_ELECTRICITY = "prepare turn off electricity"
    TURN_ON_ELECTRICITY = "turn on electricity"
    TURN_OFF_ELECTRICITY = "turn off electricity"
    STATION_NAME = "station name"


@dataclass
class InstanceAnnotation:
    track_id: int
    category: Category | str | None = None

    segmentation: Any | None = None
    polygon: Any | None = None
    image_id: int | None = None
    filename: str | None = None
    id: int | None = None
    category_id: int | None = None
    category_name: str | None = None
    attributes: CategoryAttribute = None
    raw_attributes: dict[str, Any] = field(default_factory=dict)
    is_occluded: bool = False
    score: float | None = None

    _area: float | None = field(default=None, init=False, repr=False)
    _bbox: list[float] | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        self.category = resolve_category(
            self.category,
            category_id=self.category_id,
            category_name=self.category_name,
        )
        self.category_id = CATEGORY_DEFAULT_ID[self.category]
        self.category_name = self.category.value

        if self.segmentation is None and self.polygon is None:
            raise ValueError(
                "InstanceAnnotation requires polygon or segmentation.")

        if self.polygon is not None:
            self.polygon = _normalize_polygon(self.polygon)

        if self.segmentation is not None:
            self.segmentation = _normalize_segmentation(self.segmentation)

    @property
    def area(self) -> float:
        if self._area is None:
            if self.segmentation is not None:
                self._area = float(_segmentation_area(self.segmentation))
            else:
                self._area = _polygon_area(self.polygon_points)
        return self._area

    @area.setter
    def area(self, value: float | None) -> None:
        self._area = None if value is None else float(value)

    @property
    def bbox(self) -> list[float]:
        if self._bbox is None:
            if self.segmentation is not None:
                self._bbox = _segmentation_bbox(self.segmentation)
            else:
                self._bbox = _bbox_from_points(self.polygon_points)
        return self._bbox

    @bbox.setter
    def bbox(self, value: list[float] | None) -> None:
        self._bbox = None if value is None else [
            float(coord) for coord in value]

    @property
    def polygon_points(self) -> list[list[float]]:
        if self.polygon is None:
            raise ValueError("InstanceAnnotation has no polygon geometry.")
        return [[point[0], point[1]] for point in self.polygon]

    def export_attributes(self) -> dict[str, Any]:
        if self.raw_attributes:
            return dict(self.raw_attributes)
        if self.attributes is None:
            return {}
        if isinstance(self.attributes, dict):
            return dict(self.attributes)
        if is_dataclass(self.attributes):
            return asdict(self.attributes)
        return {}


@dataclass
class ImageSample:
    image_path: str
    sequence_name: str
    filename: str
    id: int | None = None
    annotations: list[InstanceAnnotation] = field(default_factory=list)
    image: Any | None = None


@dataclass
class Track:
    track_id: int
    category: Category | str

    # Attributes specific to the category
    category_attributes: CategoryAttribute
    category_id: int | None = None

    # List of annotations belonging to this track
    annotations: list[InstanceAnnotation] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.category = resolve_category(
            self.category, category_id=self.category_id)
        self.category_id = CATEGORY_DEFAULT_ID[self.category]

    def __len__(self) -> int:
        return len(self.annotations)


# --- Category Specific Attributes ---

@dataclass
class ArUcoMarkerAttributes:
    aruco_id: int


@dataclass
class SklonovnikAttributes:
    first_number: float | None = None
    second_number: float | None = None
    increasing: bool = False


@dataclass
class PrepareForSemaphoreAttributes:
    type: str | None = None
    count_of_identifiers: float | None = None


@dataclass
class RadiovnikAttributes:
    number: float | None = None
    X: bool = False
    vertical: bool = False


@dataclass
class RychlostnikAttributes:
    first_number: float | None = None
    second_number: float | None = None


@dataclass
class StanicnikAttributes:
    first_number: float | None = None
    second_number: float | None = None
    is_yellow: bool = False
    horizontal: bool = False


@dataclass
class NoElectricityAttributes:
    direction: str | None = None

# Empty Attribute Classes (Markers)


@dataclass
class SignBeforeStopAttributes:
    pass


@dataclass
class WayProhibitedAttributes:
    pass


@dataclass
class EndOfPlatformAttributes:
    pass


@dataclass
class BeginElevatedElectricityAttributes:
    pass


@dataclass
class LiftPantografAttributes:
    pass


@dataclass
class PutDownPantografAttributes:
    pass


@dataclass
class PrepareLowElectricityAttributes:
    pass


@dataclass
class PrepareTurnOffElectricityAttributes:
    pass


@dataclass
class TurnOnElectricityAttributes:
    pass


@dataclass
class TurnOffElectricityAttributes:
    pass


@dataclass
class StationNameAttributes:
    # TODO: Should be the name string
    pass


# Union of all possible attribute types
CategoryAttribute = Union[
    ArUcoMarkerAttributes,
    SklonovnikAttributes,
    PrepareForSemaphoreAttributes,
    RadiovnikAttributes,
    RychlostnikAttributes,
    StanicnikAttributes,
    NoElectricityAttributes,
    SignBeforeStopAttributes,
    WayProhibitedAttributes,
    EndOfPlatformAttributes,
    BeginElevatedElectricityAttributes,
    LiftPantografAttributes,
    PutDownPantografAttributes,
    PrepareLowElectricityAttributes,
    PrepareTurnOffElectricityAttributes,
    TurnOnElectricityAttributes,
    TurnOffElectricityAttributes,
    StationNameAttributes,
    dict[str, Any],  # Fallback
    None
]

CATEGORY_DEFAULT_ID: dict[Category, int] = {
    Category.ARUCO_MARKER: 0,
    Category.SKLONOVNIK: 1,
    Category.PREPARE_FOR_SEMAPHORE: 2,
    Category.SIGN_BEFORE_STOP: 3,
    Category.RADIOVNIK: 4,
    Category.WAY_PROHIBITED: 5,
    Category.END_OF_PLATFORM: 6,
    Category.NO_ELECTRICITY: 7,
    Category.BEGIN_ELEVATED_ELECTRICITY: 8,
    Category.LIFT_PANTOGRAF: 9,
    Category.PUT_DOWN_PANTOGRAF: 10,
    Category.PREPARE_LOW_ELECTRICITY: 11,
    Category.PREPARE_TURN_OFF_ELECTRICITY: 12,
    Category.TURN_ON_ELECTRICITY: 13,
    Category.TURN_OFF_ELECTRICITY: 14,
    Category.RYCHLOSTNIK: 15,
    Category.STANICNIK: 16,
    Category.STATION_NAME: 17,
}
CATEGORY_BY_DEFAULT_ID: dict[int, Category] = {
    category_id: category for category, category_id in CATEGORY_DEFAULT_ID.items()
}
CATEGORY_ATTR_MAP: dict[Category, type] = {
    Category.ARUCO_MARKER: ArUcoMarkerAttributes,
    Category.SKLONOVNIK: SklonovnikAttributes,
    Category.PREPARE_FOR_SEMAPHORE: PrepareForSemaphoreAttributes,
    Category.RADIOVNIK: RadiovnikAttributes,
    Category.RYCHLOSTNIK: RychlostnikAttributes,
    Category.STANICNIK: StanicnikAttributes,
    Category.NO_ELECTRICITY: NoElectricityAttributes,
    Category.SIGN_BEFORE_STOP: SignBeforeStopAttributes,
    Category.WAY_PROHIBITED: WayProhibitedAttributes,
    Category.END_OF_PLATFORM: EndOfPlatformAttributes,
    Category.BEGIN_ELEVATED_ELECTRICITY: BeginElevatedElectricityAttributes,
    Category.LIFT_PANTOGRAF: LiftPantografAttributes,
    Category.PUT_DOWN_PANTOGRAF: PutDownPantografAttributes,
    Category.PREPARE_LOW_ELECTRICITY: PrepareLowElectricityAttributes,
    Category.PREPARE_TURN_OFF_ELECTRICITY: PrepareTurnOffElectricityAttributes,
    Category.TURN_ON_ELECTRICITY: TurnOnElectricityAttributes,
    Category.TURN_OFF_ELECTRICITY: TurnOffElectricityAttributes,
    Category.STATION_NAME: StationNameAttributes,
}
CATEGORY_BY_NAME: dict[str, Category] = {
    category.value.casefold(): category for category in Category
}


def resolve_category(
    category: Category | str | None,
    *,
    category_id: int | None = None,
    category_name: str | None = None,
) -> Category:
    if isinstance(category, Category):
        return category
    if category is not None:
        try:
            return Category(str(category).strip())
        except ValueError:
            normalized = str(category).strip().casefold()
            if normalized in CATEGORY_BY_NAME:
                return CATEGORY_BY_NAME[normalized]
            raise ValueError(f"Unknown category: {category!r}") from None
    if category_name is not None:
        normalized = str(category_name).strip().casefold()
        if normalized in CATEGORY_BY_NAME:
            return CATEGORY_BY_NAME[normalized]
        raise ValueError(f"Unknown category name: {category_name!r}")
    if category_id is not None:
        try:
            return CATEGORY_BY_DEFAULT_ID[int(category_id)]
        except (KeyError, TypeError, ValueError):
            pass
    raise ValueError("Category is required.")


def _normalize_polygon(raw_polygon: Any) -> list[list[float]]:
    if hasattr(raw_polygon, "tolist"):
        raw_polygon = raw_polygon.tolist()

    if not isinstance(raw_polygon, (list, tuple)) or len(raw_polygon) < 3:
        raise ValueError(
            "InstanceAnnotation polygon must contain at least three points.")

    polygon: list[list[float]] = []
    for point in raw_polygon:
        if isinstance(point, Mapping):
            if "x" not in point or "y" not in point:
                raise ValueError(
                    "Polygon point mappings must contain x and y.")
            x = point["x"]
            y = point["y"]
        elif isinstance(point, (list, tuple)) and len(point) == 2:
            x, y = point
        else:
            raise ValueError(
                "InstanceAnnotation polygon must be shaped as [(x, y), ...]."
            )
        polygon.append([float(x), float(y)])
    return polygon


def _normalize_segmentation(raw_segmentation: Any) -> list[list[float]]:
    if hasattr(raw_segmentation, "tolist"):
        raw_segmentation = raw_segmentation.tolist()

    if not isinstance(raw_segmentation, (list, tuple)) or len(raw_segmentation) == 0:
        raise ValueError("InstanceAnnotation segmentation is empty.")

    row_lengths: set[int] = set()
    segmentation: list[list[float]] = []
    for row in raw_segmentation:
        if not isinstance(row, (list, tuple)) or len(row) == 0:
            raise ValueError(
                "InstanceAnnotation segmentation must be a non-empty 2D mask."
            )
        normalized_row = [float(value) for value in row]
        row_lengths.add(len(normalized_row))
        segmentation.append(normalized_row)

    if len(row_lengths) != 1:
        raise ValueError(
            "InstanceAnnotation segmentation rows must have equal length.")
    return segmentation


def _segmentation_area(segmentation: list[list[float]]) -> int:
    return sum(1 for row in segmentation for value in row if value)


def _segmentation_bbox(segmentation: list[list[float]]) -> list[float]:
    active_points = [
        [float(x), float(y)]
        for y, row in enumerate(segmentation)
        for x, value in enumerate(row)
        if value
    ]
    if not active_points:
        return [0.0, 0.0, 0.0, 0.0]
    xs = [point[0] for point in active_points]
    ys = [point[1] for point in active_points]
    min_x = min(xs)
    min_y = min(ys)
    max_x = max(xs)
    max_y = max(ys)
    return [min_x, min_y, max_x - min_x + 1.0, max_y - min_y + 1.0]


def _polygon_area(points: list[list[float]]) -> float:
    area = 0.0
    n = len(points)
    for idx in range(n):
        x1, y1 = points[idx]
        x2, y2 = points[(idx + 1) % n]
        area += x1 * y2 - x2 * y1
    return abs(area) * 0.5


def _bbox_from_points(points: list[list[float]]) -> list[float]:
    xs = [point[0] for point in points]
    ys = [point[1] for point in points]
    min_x = min(xs)
    min_y = min(ys)
    max_x = max(xs)
    max_y = max(ys)
    return [min_x, min_y, max_x - min_x, max_y - min_y]
