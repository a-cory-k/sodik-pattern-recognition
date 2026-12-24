import numpy as np

_CATEGORY_COLORS: list[tuple[int, int, int]] = [
    (80, 180, 255), (80, 255, 120), (255, 120, 80), (255, 220, 60),
    (200, 80, 255), (60, 220, 220), (255, 160, 60), (160, 255, 80),
]


def _category_color(category_name: str | None) -> tuple[int, int, int]:
    if not category_name:
        return (140, 140, 140)
    return _CATEGORY_COLORS[hash(category_name) % len(_CATEGORY_COLORS)]

_REFERENCE_CANVAS_WIDTH = 900


def _scale_for_width(canvas_width: int) -> float:
    return float(np.clip(canvas_width / _REFERENCE_CANVAS_WIDTH, 0.5, 2.5))
