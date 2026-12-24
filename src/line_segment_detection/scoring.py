from __future__ import annotations

import numpy as np
from numba import boolean, float64, int32, int64, njit, types

from .numba_types import F32_1D, I32_1D, I64_1D


@njit(types.Tuple((F32_1D, F32_1D, int64))(F32_1D, F32_1D, int64, int64), cache=True)
def _sorted_unique_hits(
    hit_t: np.ndarray,
    hit_weight: np.ndarray,
    start: int,
    end: int,
) -> tuple[np.ndarray, np.ndarray, int]:
    hit_count = end - start
    local_t = np.empty(hit_count, dtype=np.float32)
    local_weight = np.empty(hit_count, dtype=np.float32)

    for idx in range(hit_count):
        hit_idx = start + idx
        local_t[idx] = hit_t[hit_idx]
        local_weight[idx] = hit_weight[hit_idx]

    order = np.argsort(local_t)
    unique_t = np.empty(hit_count, dtype=np.float32)
    unique_weight = np.empty(hit_count, dtype=np.float32)

    unique_count = 0
    last_t = 0.0
    weight_sum = 0.0

    for order_idx in range(hit_count):
        sorted_idx = order[order_idx]
        t = float(local_t[sorted_idx])
        weight = float(local_weight[sorted_idx])

        if unique_count == 0:
            last_t = t
            weight_sum = weight
            unique_count = 1
        elif abs(t - last_t) <= 1e-6:
            weight_sum += weight
        else:
            unique_t[unique_count - 1] = last_t
            unique_weight[unique_count - 1] = weight_sum
            last_t = t
            weight_sum = weight
            unique_count += 1

    unique_t[unique_count - 1] = last_t
    unique_weight[unique_count - 1] = weight_sum
    return unique_t, unique_weight, unique_count


@njit(
    types.Tuple((F32_1D, F32_1D, int64))(
        I32_1D, F32_1D, int64, int64, float64, float64
    ),
    cache=True,
)
def _sorted_unique_t_bins(
    hit_t_bins: np.ndarray,
    hit_weight: np.ndarray,
    start: int,
    end: int,
    t_min: float,
    t_bin_size: float,
) -> tuple[np.ndarray, np.ndarray, int]:
    hit_count = end - start
    local_t_bins = np.empty(hit_count, dtype=np.int32)
    local_weight = np.empty(hit_count, dtype=np.float32)

    for idx in range(hit_count):
        hit_idx = start + idx
        local_t_bins[idx] = hit_t_bins[hit_idx]
        local_weight[idx] = hit_weight[hit_idx]

    order = np.argsort(local_t_bins)
    unique_t = np.empty(hit_count, dtype=np.float32)
    unique_weight = np.empty(hit_count, dtype=np.float32)

    unique_count = 0
    last_t_bin = 0
    weight_sum = 0.0

    for order_idx in range(hit_count):
        sorted_idx = order[order_idx]
        t_bin = int(local_t_bins[sorted_idx])
        weight = float(local_weight[sorted_idx])

        if unique_count == 0:
            last_t_bin = t_bin
            weight_sum = weight
            unique_count = 1
        elif t_bin == last_t_bin:
            weight_sum += weight
        else:
            unique_t[unique_count - 1] = t_min + float(last_t_bin) * t_bin_size
            unique_weight[unique_count - 1] = weight_sum
            last_t_bin = t_bin
            weight_sum = weight
            unique_count += 1

    unique_t[unique_count - 1] = t_min + float(last_t_bin) * t_bin_size
    unique_weight[unique_count - 1] = weight_sum
    return unique_t, unique_weight, unique_count


@njit(
    types.Tuple((F32_1D, F32_1D, int64))(
        I32_1D, F32_1D, int64, float64, float64
    ),
    cache=True,
)
def _sorted_touched_t_bins(
    touched_t_bins: np.ndarray,
    t_bin_weights: np.ndarray,
    touched_count: int,
    t_min: float,
    t_bin_size: float,
) -> tuple[np.ndarray, np.ndarray, int]:
    local_t_bins = np.empty(touched_count, dtype=np.int32)
    for idx in range(touched_count):
        local_t_bins[idx] = touched_t_bins[idx]

    order = np.argsort(local_t_bins)
    unique_t = np.empty(touched_count, dtype=np.float32)
    unique_weight = np.empty(touched_count, dtype=np.float32)

    for write_idx in range(touched_count):
        sorted_idx = int(order[write_idx])
        t_bin = int(local_t_bins[sorted_idx])
        unique_t[write_idx] = t_min + float(t_bin) * t_bin_size
        unique_weight[write_idx] = t_bin_weights[t_bin]

    return unique_t, unique_weight, touched_count


@njit(
    types.void(F32_1D, F32_1D, int64, float64,
               float64, float64, F32_1D, I64_1D),
    cache=True,
)
def _compute_best_window_scores_fill(
    sorted_t: np.ndarray,
    sorted_weight: np.ndarray,
    hit_count: int,
    min_window_length: float,
    max_window_length: float,
    max_hit_gap: float,
    best_scores: np.ndarray,
    best_ends: np.ndarray,
) -> None:
    prefix_weight = np.zeros(hit_count + 1, dtype=np.float32)

    for i in range(hit_count):
        prefix_weight[i + 1] = prefix_weight[i] + sorted_weight[i]

    for idx in range(hit_count):
        best_scores[idx] = -np.inf
        best_ends[idx] = -1

    run_start = 0
    while run_start < hit_count:
        run_end = run_start + 1
        while run_end < hit_count:
            gap = float(sorted_t[run_end]) - float(sorted_t[run_end - 1])
            if gap > max_hit_gap:
                break
            run_end += 1

        right_idx = run_start
        for left_idx in range(run_start, run_end):
            if right_idx <= left_idx:
                right_idx = left_idx + 1
            if right_idx >= run_end:
                continue

            left_t = float(sorted_t[left_idx])
            while right_idx + 1 < run_end:
                next_length = float(sorted_t[right_idx + 1]) - left_t
                if next_length > max_window_length:
                    break
                right_idx += 1

            length = float(sorted_t[right_idx]) - left_t
            if length < min_window_length or length > max_window_length:
                continue

            best_scores[left_idx] = (
                float(prefix_weight[right_idx + 1])
                - float(prefix_weight[left_idx])
            )
            best_ends[left_idx] = right_idx

        run_start = run_end


@njit(boolean(F32_1D, int64, int64, float64, float64), cache=True, inline="always")
def _window_passes_total_gap_ratio(
    sorted_t: np.ndarray,
    start_idx: int,
    end_idx: int,
    length: float,
    max_total_gap_ratio: float,
) -> bool:
    if max_total_gap_ratio <= 0.0:
        return True

    allowed_missing_length = max_total_gap_ratio * length
    missing_length = 0.0

    # A continuous 8-connected digital line can advance by up to sqrt(2) px
    # in t-space between neighboring pixels. Only the excess above that is a
    # real hole. This avoids rejecting clean diagonal/aliased digital lines.
    nominal_connected_step = np.sqrt(2.0)

    for idx in range(start_idx + 1, end_idx + 1):
        gap = float(sorted_t[idx]) - float(sorted_t[idx - 1])
        if gap > nominal_connected_step:
            missing_length += gap - nominal_connected_step
            if missing_length > allowed_missing_length:
                return False

    return True


@njit(boolean(F32_1D, int64, int64), cache=True, inline="always")
def _is_local_maximum(scores: np.ndarray, count: int, idx: int) -> bool:
    score = float(scores[idx])
    if not np.isfinite(score) or score <= 0.0:
        return False
    if count == 1:
        return True
    if idx == 0:
        return score > float(scores[idx + 1])
    if idx == count - 1:
        return score >= float(scores[idx - 1])
    return score >= float(scores[idx - 1]) and score > float(scores[idx + 1])
