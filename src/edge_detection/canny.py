from __future__ import annotations

import numpy as np
from numba import boolean, float32, float64, int64, njit, prange, types, uint8


def non_maximum_suppression(
    magnitude: np.ndarray,
    angle: np.ndarray,
    threshold: float = 0.0,
    expanded_nms: bool = False,
) -> np.ndarray:
    """Return local maxima along the gradient direction above ``threshold``.

    Args:
        magnitude: 2D gradient magnitude image.
        angle: 2D gradient angle image in degrees. Values may be signed or
            unsigned; they are normalized modulo 180 degrees for NMS.
        threshold: Minimum magnitude for accepted local maxima.
        expanded_nms: When true, NMS checks the primary gradient-direction
            neighbors and the neighboring axis/diagonal offsets.

    Returns:
        A uint8 edge mask with 255 for accepted local maxima and 0 elsewhere.
    """
    magnitude_arr = np.ascontiguousarray(magnitude, dtype=np.float32)
    angle_arr = np.ascontiguousarray(angle, dtype=np.float32)

    if magnitude_arr.ndim != 2:
        raise ValueError("magnitude must be a 2D array")
    if angle_arr.shape != magnitude_arr.shape:
        raise ValueError("angle must have the same shape as magnitude")
    if threshold < 0.0:
        raise ValueError("threshold must be non-negative")

    return _non_maximum_suppression(
        magnitude_arr,
        angle_arr,
        float(threshold),
        bool(expanded_nms),
    )


def canny(
    magnitude: np.ndarray,
    angle: np.ndarray,
    low_threshold: float,
    high_threshold: float,
    expanded_nms: bool = False,
) -> np.ndarray:
    """Run Canny NMS, double thresholding, and hysteresis.

    Args:
        magnitude: 2D gradient magnitude image.
        angle: 2D gradient angle image in degrees. Values may be signed or
            unsigned; they are normalized modulo 180 degrees for NMS.
        low_threshold: Minimum magnitude for weak edge candidates.
        high_threshold: Minimum magnitude for strong hysteresis seeds.
        expanded_nms: When true, NMS checks the primary gradient-direction
            neighbors and the neighboring axis/diagonal offsets.

    Returns:
        A uint8 edge mask with 255 for accepted edge pixels and 0 elsewhere.
    """
    magnitude_arr = np.ascontiguousarray(magnitude, dtype=np.float32)
    angle_arr = np.ascontiguousarray(angle, dtype=np.float32)

    if magnitude_arr.ndim != 2:
        raise ValueError("magnitude must be a 2D array")
    if angle_arr.shape != magnitude_arr.shape:
        raise ValueError("angle must have the same shape as magnitude")
    if low_threshold < 0.0 or high_threshold < 0.0:
        raise ValueError("thresholds must be non-negative")
    if low_threshold > high_threshold:
        raise ValueError("low_threshold must be <= high_threshold")

    return _canny(
        magnitude_arr,
        angle_arr,
        float(low_threshold),
        float(high_threshold),
        bool(expanded_nms),
    )


@njit(int64(float64), cache=True, fastmath=True)
def _direction_bin(angle_degrees: float) -> int:
    angle = angle_degrees % 180.0
    if angle < 22.5 or angle >= 157.5:
        return 0
    if angle < 67.5:
        return 1
    if angle < 112.5:
        return 2
    return 3


@njit(types.UniTuple(int64, 2)(int64), cache=True, fastmath=True)
def _direction_offset(direction_bin: int) -> tuple[int, int]:
    if direction_bin == 0:
        return 0, 1
    if direction_bin == 1:
        return 1, 1
    if direction_bin == 2:
        return 1, 0
    return 1, -1


@njit(
    float64(float32[:, ::1], int64, int64, int64, int64),
    cache=True,
    fastmath=True,
)
def _neighbor_value(
    magnitude: np.ndarray,
    y: int,
    x: int,
    dy: int,
    dx: int,
) -> float:
    yy = y + dy
    xx = x + dx
    h, w = magnitude.shape
    if yy < 0 or yy >= h or xx < 0 or xx >= w:
        return 0.0
    return float(magnitude[yy, xx])


@njit(
    boolean(float32[:, ::1], int64, int64, int64, boolean),
    cache=True,
    fastmath=True,
)
def _is_local_maximum(
    magnitude: np.ndarray,
    y: int,
    x: int,
    direction_bin: int,
    expanded_nms: bool,
) -> bool:
    m = float(magnitude[y, x])
    dy, dx = _direction_offset(direction_bin)
    is_primary_maximum = (
        m > _neighbor_value(magnitude, y, x, -dy, -dx)
        and m >= _neighbor_value(magnitude, y, x, dy, dx)
    )

    if not expanded_nms:
        return is_primary_maximum

    if is_primary_maximum:
        return True

    for bin_offset in (-1, 1):
        neighbor_bin = (direction_bin + bin_offset) & 3
        dy, dx = _direction_offset(neighbor_bin)
        if (
            m > _neighbor_value(magnitude, y, x, -dy, -dx)
            and m >= _neighbor_value(magnitude, y, x, dy, dx)
        ):
            return True

    return False


@njit(
    uint8[:, ::1](float32[:, ::1], float32[:, ::1], float64, boolean),
    cache=True,
    fastmath=True,
    parallel=True,
)
def _non_maximum_suppression(
    magnitude: np.ndarray,
    angle: np.ndarray,
    threshold: float,
    expanded_nms: bool,
) -> np.ndarray:
    h, w = magnitude.shape
    edges = np.zeros((h, w), dtype=np.uint8)

    for y in prange(h):
        for x in range(w):
            m = float(magnitude[y, x])
            if m <= threshold:
                continue
            direction_bin = _direction_bin(float(angle[y, x]))
            if _is_local_maximum(magnitude, y, x, direction_bin, expanded_nms):
                edges[y, x] = 255

    return edges


@njit(
    uint8[:, ::1](float32[:, ::1], float32[:, ::1], float64, float64, boolean),
    cache=True,
    fastmath=True,
)
def _canny(
    magnitude: np.ndarray,
    angle: np.ndarray,
    low_threshold: float,
    high_threshold: float,
    expanded_nms: bool,
) -> np.ndarray:
    h, w = magnitude.shape
    state = np.ones((h + 2, w + 2), dtype=np.uint8)
    stack_y = np.empty(h * w, dtype=np.int32)
    stack_x = np.empty(h * w, dtype=np.int32)
    stack_count = 0

    for y in range(h):
        map_y = y + 1
        for x in range(w):
            map_x = x + 1
            m = float(magnitude[y, x])
            if m > low_threshold:
                direction_bin = _direction_bin(float(angle[y, x]))
                if _is_local_maximum(magnitude, y, x, direction_bin, expanded_nms):
                    if m > high_threshold:
                        state[map_y, map_x] = 2
                        stack_y[stack_count] = map_y
                        stack_x[stack_count] = map_x
                        stack_count += 1
                    else:
                        state[map_y, map_x] = 0

    while stack_count > 0:
        stack_count -= 1
        y = stack_y[stack_count]
        x = stack_x[stack_count]
        for ny in range(y - 1, y + 2):
            for nx in range(x - 1, x + 2):
                if state[ny, nx] == 0:
                    state[ny, nx] = 2
                    stack_y[stack_count] = ny
                    stack_x[stack_count] = nx
                    stack_count += 1

    edges = np.zeros((h, w), dtype=np.uint8)
    for y in range(h):
        for x in range(w):
            if state[y + 1, x + 1] == 2:
                edges[y, x] = 255
    return edges
