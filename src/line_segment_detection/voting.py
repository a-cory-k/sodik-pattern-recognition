from __future__ import annotations

import numpy as np
from numba import float32, float64, int64, njit, prange, types
from numba import get_num_threads, get_thread_id

from .numba_types import F32_1D, F32_2D, F64_1D, I32_1D, I32_2D, I64_1D, I64_2D, U8_2D
from .rho_nms import _is_suppressed_by_rho_neighbor
from .scoring import (
    _compute_best_window_scores_fill,
    _is_local_maximum,
    _sorted_touched_t_bins,
    _window_passes_total_gap_ratio,
)

_CONTRAST_BACKGROUND_EPS = 1.0


@njit(float64(float64, float64), cache=True, inline="always")
def _wrap_angle_period(angle: float, period: float) -> float:
    if angle >= period:
        angle = angle - period * np.floor(angle / period)
    return angle


@njit(
    types.Tuple((I64_1D, I64_1D))(U8_2D, F32_2D,
                                  F32_2D, float64, int64, float64),
    cache=True,
)
def _bucket_edge_pixels_by_theta(
    edge_mask: np.ndarray,
    magnitude: np.ndarray,
    angles: np.ndarray,
    theta_bin_size: float,
    theta_count: int,
    theta_period: float,
) -> tuple[np.ndarray, np.ndarray]:
    h, w = edge_mask.shape
    theta_counts = np.zeros(theta_count, dtype=np.int64)

    for pixel_idx in range(h * w):
        y = pixel_idx // w
        x = pixel_idx - y * w
        if edge_mask[y, x] == 0:
            continue
        weight = float(magnitude[y, x])
        if weight <= 0.0 or not np.isfinite(weight):
            continue
        theta = float(angles[y, x])
        if theta < 0.0 or not np.isfinite(theta):
            continue

        theta = _wrap_angle_period(theta, theta_period)
        theta_idx = int(np.floor(theta / theta_bin_size + 0.5))

        if theta_idx >= theta_count:
            theta_idx -= theta_count

        theta_counts[theta_idx] += 1

    theta_offsets = np.empty(theta_count + 1, dtype=np.int64)
    theta_offsets[0] = 0
    for theta_idx in range(theta_count):
        theta_offsets[theta_idx + 1] = (
            theta_offsets[theta_idx] + theta_counts[theta_idx]
        )

    theta_writes = theta_offsets[:-1].copy()
    theta_pixel_indices = np.empty(theta_offsets[theta_count], dtype=np.int64)

    for pixel_idx in range(h * w):
        y = pixel_idx // w
        x = pixel_idx - y * w
        if edge_mask[y, x] == 0:
            continue
        weight = float(magnitude[y, x])
        if weight <= 0.0 or not np.isfinite(weight):
            continue
        theta = float(angles[y, x])
        if theta < 0.0 or not np.isfinite(theta):
            continue

        theta = _wrap_angle_period(theta, theta_period)
        theta_idx = int(np.floor(theta / theta_bin_size + 0.5))

        if theta_idx >= theta_count:
            theta_idx -= theta_count

        write_idx = theta_writes[theta_idx]
        theta_pixel_indices[write_idx] = pixel_idx
        theta_writes[theta_idx] = write_idx + 1

    return theta_offsets, theta_pixel_indices


@njit(I64_1D(I64_1D, float64, float64, float64, float64), cache=True, parallel=True)
def _estimate_theta_weighted_hit_capacity(
    theta_pixel_offsets: np.ndarray,
    rho_bin_size: float,
    theta_bin_size: float,
    delta_theta: float,
    rho_epsilon: float,
) -> np.ndarray:
    theta_count = theta_pixel_offsets.shape[0] - 1
    theta_radius_bins = int(np.ceil(delta_theta / theta_bin_size)) + 1
    rho_radius_bins = int(np.ceil(rho_epsilon / rho_bin_size)) + 1
    max_rho_votes_per_pixel = 2 * rho_radius_bins + 1
    theta_hit_capacity = np.zeros(theta_count, dtype=np.int64)

    for target_theta_idx in prange(theta_count):
        pixel_count = 0

        for theta_offset in range(-theta_radius_bins, theta_radius_bins + 1):
            source_theta_idx = target_theta_idx + theta_offset
            if source_theta_idx < 0:
                source_theta_idx += theta_count
            elif source_theta_idx >= theta_count:
                source_theta_idx -= theta_count

            pixel_count += int(
                theta_pixel_offsets[source_theta_idx + 1]
                - theta_pixel_offsets[source_theta_idx]
            )

        theta_hit_capacity[target_theta_idx] = (
            pixel_count * max_rho_votes_per_pixel
        )

    return theta_hit_capacity


@njit(cache=True, parallel=True)
def _count_theta_rho_weighted_hits(
    theta_pixel_offsets: np.ndarray,
    theta_pixel_indices: np.ndarray,
    magnitude: np.ndarray,
    angles: np.ndarray,
    cos_theta: np.ndarray,
    sin_theta: np.ndarray,
    theta_values: np.ndarray,
    theta_period: float,
    rho_min: float,
    rho_bin_size: float,
    rho_bin_count: int,
    theta_bin_size: float,
    delta_theta: float,
    rho_epsilon: float,
    theta_lut_step: float,
    rho_lut_step: float,
    theta_rho_weight_lut: np.ndarray,
) -> np.ndarray:
    theta_count = theta_values.shape[0]
    theta_radius_bins = int(np.ceil(delta_theta / theta_bin_size)) + 1
    rho_radius_bins = int(np.ceil(rho_epsilon / rho_bin_size)) + 1
    theta_rho_counts = np.zeros((theta_count, rho_bin_count), dtype=np.int64)
    h, w = magnitude.shape

    for target_theta_idx in prange(theta_count):
        target_theta = float(theta_values[target_theta_idx])
        cos_value = float(cos_theta[target_theta_idx])
        sin_value = float(sin_theta[target_theta_idx])

        for theta_offset in range(-theta_radius_bins, theta_radius_bins + 1):
            source_theta_idx = target_theta_idx + theta_offset
            if source_theta_idx < 0:
                source_theta_idx += theta_count
            elif source_theta_idx >= theta_count:
                source_theta_idx -= theta_count

            start = int(theta_pixel_offsets[source_theta_idx])
            end = int(theta_pixel_offsets[source_theta_idx + 1])
            for source_pos in range(start, end):
                pixel_idx = int(theta_pixel_indices[source_pos])
                y = pixel_idx // w
                x = pixel_idx - y * w
                pixel_theta = float(angles[y, x])
                pixel_theta = _wrap_angle_period(pixel_theta, theta_period)
                angle_dist = _angle_distance_period(
                    pixel_theta, target_theta, theta_period)
                theta_lut_idx = int(angle_dist / theta_lut_step)
                if theta_lut_idx < 0 or theta_lut_idx >= theta_rho_weight_lut.shape[0]:
                    continue

                xf = float(x)
                yf = float(y)
                rho = xf * cos_value + yf * sin_value
                center_rho_idx = int(
                    np.floor((rho - rho_min) / rho_bin_size + 0.5))

                for rho_offset in range(-rho_radius_bins, rho_radius_bins + 1):
                    rho_idx = center_rho_idx + rho_offset
                    if rho_idx < 0 or rho_idx >= rho_bin_count:
                        continue
                    rho_center = rho_min + float(rho_idx) * rho_bin_size
                    rho_dist = abs(rho - rho_center)
                    rho_lut_idx = int(rho_dist / rho_lut_step)
                    if rho_lut_idx < 0 or rho_lut_idx >= theta_rho_weight_lut.shape[1]:
                        continue
                    if float(theta_rho_weight_lut[theta_lut_idx, rho_lut_idx]) <= 0.0:
                        continue

                    theta_rho_counts[target_theta_idx, rho_idx] += 1

    return theta_rho_counts


@njit(float64(float64, float64, float64), cache=True, inline="always")
def _angle_distance_period(a: float, b: float, period: float) -> float:
    diff = abs(a - b)
    if diff > period:
        diff = diff - period * np.floor(diff / period)

    half_period = 0.5 * period
    if diff > half_period:
        diff = period - diff

    return diff


@njit(cache=True, parallel=True)
def _fill_theta_weighted_scratch(
    theta_pixel_offsets: np.ndarray,
    theta_pixel_indices: np.ndarray,
    magnitude: np.ndarray,
    angles: np.ndarray,
    cos_theta: np.ndarray,
    sin_theta: np.ndarray,
    theta_values: np.ndarray,
    rho_min: float,
    rho_bin_size: float,
    rho_bin_count: int,
    theta_rho_offsets: np.ndarray,
    t_min: float,
    t_bin_size: float,
    t_bin_count: int,
    theta_bin_size: float,
    theta_period: float,
    delta_theta: float,
    rho_epsilon: float,
    theta_lut_step: float,
    rho_lut_step: float,
    theta_rho_weight_lut: np.ndarray,
    scratch_t_bins: np.ndarray,
    scratch_weight: np.ndarray,
    scratch_rho_counts: np.ndarray,
    scratch_counts_by_theta: np.ndarray,
) -> None:
    theta_count = theta_values.shape[0]
    theta_radius_bins = int(np.ceil(delta_theta / theta_bin_size)) + 1
    rho_radius_bins = int(np.ceil(rho_epsilon / rho_bin_size)) + 1
    h, w = magnitude.shape

    for target_theta_idx in prange(theta_count):
        thread_id = get_thread_id()
        target_theta = float(theta_values[target_theta_idx])
        cos_value = float(cos_theta[target_theta_idx])
        sin_value = float(sin_theta[target_theta_idx])
        for rho_idx in range(rho_bin_count):
            scratch_rho_counts[thread_id, rho_idx] = 0

        for theta_offset in range(-theta_radius_bins, theta_radius_bins + 1):
            source_theta_idx = target_theta_idx + theta_offset
            if source_theta_idx < 0:
                source_theta_idx += theta_count
            elif source_theta_idx >= theta_count:
                source_theta_idx -= theta_count

            start = int(theta_pixel_offsets[source_theta_idx])
            end = int(theta_pixel_offsets[source_theta_idx + 1])
            for source_pos in range(start, end):
                pixel_idx = int(theta_pixel_indices[source_pos])
                y = pixel_idx // w
                x = pixel_idx - y * w
                pixel_theta = float(angles[y, x])
                pixel_theta = _wrap_angle_period(pixel_theta, theta_period)
                angle_dist = _angle_distance_period(
                    pixel_theta, target_theta, theta_period)
                theta_lut_idx = int(angle_dist / theta_lut_step)
                if theta_lut_idx < 0 or theta_lut_idx >= theta_rho_weight_lut.shape[0]:
                    continue

                xf = float(x)
                yf = float(y)
                rho = xf * cos_value + yf * sin_value
                t = -xf * sin_value + yf * cos_value
                center_rho_idx = int(
                    np.floor((rho - rho_min) / rho_bin_size + 0.5))
                t_bin = int(np.floor((t - t_min) / t_bin_size + 0.5))
                if t_bin < 0 or t_bin >= t_bin_count:
                    continue

                for rho_offset in range(-rho_radius_bins, rho_radius_bins + 1):
                    rho_idx = center_rho_idx + rho_offset
                    if rho_idx < 0 or rho_idx >= rho_bin_count:
                        continue
                    rho_center = rho_min + float(rho_idx) * rho_bin_size
                    rho_dist = abs(rho - rho_center)
                    rho_lut_idx = int(rho_dist / rho_lut_step)
                    if rho_lut_idx < 0 or rho_lut_idx >= theta_rho_weight_lut.shape[1]:
                        continue
                    weight = float(
                        theta_rho_weight_lut[theta_lut_idx, rho_lut_idx])
                    if weight <= 0.0:
                        continue

                    write_idx = (
                        int(theta_rho_offsets[target_theta_idx, rho_idx])
                        + int(scratch_rho_counts[thread_id, rho_idx])
                    )
                    scratch_t_bins[target_theta_idx, write_idx] = t_bin
                    scratch_weight[target_theta_idx, write_idx] = float(
                        magnitude[y, x]) * weight
                    scratch_rho_counts[thread_id, rho_idx] += 1

        scratch_counts_by_theta[target_theta_idx] = int(
            theta_rho_offsets[target_theta_idx, rho_bin_count]
        )


@njit(float32(I64_2D, I32_2D, F32_2D, int64, int64, int64, int64, int64), cache=True, inline="always")
def _neighbor_band_weight_sum(
    theta_rho_offsets: np.ndarray,
    scratch_t_bins: np.ndarray,
    scratch_weight: np.ndarray,
    target_theta_idx: int,
    rho_idx: int,
    rho_bin_count: int,
    t_bin_start: int,
    t_bin_end: int,
) -> float:
    """Sum weighted hit magnitude in one rho bin, restricted to a t-bin range.

    Used to estimate a local "background" level just off a candidate segment
    (a neighboring rho bin, same theta, same t-range) for score_mode=
    "contrast"/"combined" in _find_t_local_maxima_candidates.
    """
    if rho_idx < 0 or rho_idx >= rho_bin_count:
        return 0.0
    start = int(theta_rho_offsets[target_theta_idx, rho_idx])
    end = int(theta_rho_offsets[target_theta_idx, rho_idx + 1])
    total = 0.0
    for hit_idx in range(start, end):
        t_bin = int(scratch_t_bins[target_theta_idx, hit_idx])
        if t_bin_start <= t_bin <= t_bin_end:
            total += float(scratch_weight[target_theta_idx, hit_idx])
    return total


@njit(cache=True, parallel=True)
def _find_t_local_maxima_candidates(
    theta_rho_offsets: np.ndarray,
    rho_bin_count: int,
    t_min: float,
    t_bin_size: float,
    scratch_t_bins: np.ndarray,
    scratch_weight: np.ndarray,
    scratch_t_bin_weights: np.ndarray,
    scratch_touched_t_bins: np.ndarray,
    candidate_t_start: np.ndarray,
    candidate_t_end: np.ndarray,
    candidate_score: np.ndarray,
    candidate_quality: np.ndarray,
    candidate_rho_indices: np.ndarray,
    candidate_counts_by_theta: np.ndarray,
    min_segment_length: float,
    max_segment_length: float,
    max_hit_gap: float,
    max_hit_gap_ratio: float,
    score_threshold: float,
    score_mode: int,
    contrast_rho_offset_bins: int,
) -> None:
    theta_count = theta_rho_offsets.shape[0]

    for target_theta_idx in prange(theta_count):
        thread_id = get_thread_id()
        hit_count = int(theta_rho_offsets[target_theta_idx, rho_bin_count])
        if hit_count <= 0:
            candidate_counts_by_theta[target_theta_idx] = 0
            continue

        candidate_count = 0
        for rho_idx in range(rho_bin_count):
            rho_start = int(theta_rho_offsets[target_theta_idx, rho_idx])
            rho_end = int(theta_rho_offsets[target_theta_idx, rho_idx + 1])
            if rho_end <= rho_start:
                continue

            touched_count = 0
            t_bin_weights = scratch_t_bin_weights[thread_id]
            touched_t_bins = scratch_touched_t_bins[thread_id]
            for hit_idx in range(rho_start, rho_end):
                t_bin = int(scratch_t_bins[target_theta_idx, hit_idx])
                if float(t_bin_weights[t_bin]) <= 0.0:
                    touched_t_bins[touched_count] = t_bin
                    touched_count += 1
                t_bin_weights[t_bin] += scratch_weight[target_theta_idx, hit_idx]

            unique_t, unique_weight, unique_count = _sorted_touched_t_bins(
                touched_t_bins,
                t_bin_weights,
                touched_count,
                t_min,
                t_bin_size,
            )
            if unique_count > 0:
                best_scores = np.empty(unique_count, dtype=np.float32)
                best_end_indices = np.empty(unique_count, dtype=np.int64)
                _compute_best_window_scores_fill(
                    unique_t,
                    unique_weight,
                    unique_count,
                    min_segment_length,
                    max_segment_length,
                    max_hit_gap,
                    best_scores,
                    best_end_indices,
                )

                for idx in range(unique_count):
                    if not _is_local_maximum(best_scores, unique_count, idx):
                        continue
                    end_idx = best_end_indices[idx]
                    if end_idx < 0:
                        continue
                    length = abs(
                        float(unique_t[end_idx]) - float(unique_t[idx]))
                    if length <= 1e-12:
                        continue
                    if not _window_passes_total_gap_ratio(
                        unique_t,
                        idx,
                        end_idx,
                        length,
                        max_hit_gap_ratio,
                    ):
                        continue
                    fill_sum = float(best_scores[idx])
                    quality = fill_sum / length
                    density_score = fill_sum / (length ** 0.5)

                    if score_mode == 0:
                        score = density_score
                    else:
                        # Contrast: compare fill_sum to a "background" level
                        # sampled contrast_rho_offset_bins off the candidate's
                        # own line (same theta, same t-range) — see
                        # _neighbor_band_weight_sum. The offset is computed by
                        # the caller from rho_epsilon/rho_bin_size, so it
                        # always lands outside the candidate's own
                        # vote-spreading radius regardless of those settings.
                        t_bin_lo = int(round((min(float(unique_t[idx]), float(unique_t[end_idx])) - t_min) / t_bin_size))
                        t_bin_hi = int(round((max(float(unique_t[idx]), float(unique_t[end_idx])) - t_min) / t_bin_size))
                        background_sum = 0.0
                        background_samples = 0
                        for rho_offset_sign in (-1, 1):
                            neighbor_rho_idx = rho_idx + rho_offset_sign * contrast_rho_offset_bins
                            if neighbor_rho_idx < 0 or neighbor_rho_idx >= rho_bin_count:
                                continue
                            background_sum += _neighbor_band_weight_sum(
                                theta_rho_offsets, scratch_t_bins, scratch_weight,
                                target_theta_idx, neighbor_rho_idx, rho_bin_count,
                                t_bin_lo, t_bin_hi,
                            )
                            background_samples += 1
                        background = (
                            background_sum / float(background_samples)
                            if background_samples > 0 else 0.0
                        )
                        contrast_ratio = fill_sum / (background + _CONTRAST_BACKGROUND_EPS)

                        if score_mode == 1:
                            score = contrast_ratio
                        else:
                            # Keep if EITHER signal individually clears
                            # score_threshold — reject only if BOTH are weak.
                            # (The naive product density_score*contrast_ratio
                            # could exceed the threshold even when neither
                            # factor alone would pass in "density" or
                            # "contrast" mode; this OR-gate is what actually
                            # matches "good in at least one of the two".)
                            if density_score < score_threshold and contrast_ratio < score_threshold:
                                continue
                            score = max(density_score, contrast_ratio)

                    if score < score_threshold:
                        continue

                    candidate_t_start[target_theta_idx,
                                      candidate_count] = unique_t[idx]
                    candidate_t_end[target_theta_idx,
                                    candidate_count] = unique_t[end_idx]
                    candidate_score[target_theta_idx, candidate_count] = score
                    candidate_quality[target_theta_idx,
                                      candidate_count] = quality
                    candidate_rho_indices[target_theta_idx,
                                          candidate_count] = rho_idx
                    candidate_count += 1

            for touched_idx in range(touched_count):
                t_bin_weights[int(touched_t_bins[touched_idx])] = 0.0

        candidate_counts_by_theta[target_theta_idx] = candidate_count


@njit(float32(float32), cache=True, fastmath=True)
def sigmoid_f32(x):
    # Numerically stable sigmoid
    if x >= 0.0:
        e = np.exp(-x)
        return 1.0 / (1.0 + e)
    else:
        e = np.exp(x)
        return e / (1.0 + e)


@njit(
    float32(
        float32,  # score_sum S
        float32,  # length L
        float32,  # p0
        float32,  # z_good
        float32,  # tau_z
    ),
    cache=True,
    fastmath=True,
)
def segment_score_quality_confidence_f32(
    score_sum,
    length,
    p0,
    z_good,
    tau_z,
):
    if length <= 0.0:
        return 0.0

    q = score_sum / length

    mu0 = p0 * length
    var0 = p0 * (1.0 - p0) * length

    z = (score_sum - mu0) / np.sqrt(var0 + 1e-6)

    confidence = sigmoid_f32((z - z_good) / tau_z)

    return q * confidence


@njit(cache=True, parallel=True)
def _apply_rho_nms_output_candidates(
    candidate_t_start: np.ndarray,
    candidate_t_end: np.ndarray,
    candidate_score: np.ndarray,
    candidate_quality: np.ndarray,
    candidate_rho_indices: np.ndarray,
    candidate_counts_by_theta: np.ndarray,
    output_t_start: np.ndarray,
    output_t_end: np.ndarray,
    output_score: np.ndarray,
    output_quality: np.ndarray,
    output_theta_indices: np.ndarray,
    output_rho_indices: np.ndarray,
    output_counts_by_theta: np.ndarray,
    rho_nms_radius_bins: int,
    rho_nms_overlap_ratio: float,
    max_output_candidates_per_theta: int,
) -> None:
    theta_count = candidate_counts_by_theta.shape[0]

    for target_theta_idx in prange(theta_count):
        candidate_count = int(candidate_counts_by_theta[target_theta_idx])
        output_count = 0
        output_base = target_theta_idx * max_output_candidates_per_theta
        for candidate_idx in range(candidate_count):
            if _is_suppressed_by_rho_neighbor(
                candidate_idx,
                candidate_t_start[target_theta_idx],
                candidate_t_end[target_theta_idx],
                candidate_score[target_theta_idx],
                candidate_rho_indices[target_theta_idx],
                candidate_count,
                rho_nms_radius_bins,
                rho_nms_overlap_ratio,
            ):
                continue
            if output_count >= max_output_candidates_per_theta:
                break

            output_idx = output_base + output_count
            output_t_start[output_idx] = candidate_t_start[target_theta_idx, candidate_idx]
            output_t_end[output_idx] = candidate_t_end[target_theta_idx, candidate_idx]
            output_score[output_idx] = candidate_score[target_theta_idx, candidate_idx]
            output_quality[output_idx] = candidate_quality[target_theta_idx, candidate_idx]
            output_theta_indices[output_idx] = target_theta_idx
            output_rho_indices[output_idx] = candidate_rho_indices[target_theta_idx, candidate_idx]
            output_count += 1

        output_counts_by_theta[target_theta_idx] = output_count


_count_theta_rho_weighted_hits.compile(
    (
        I64_1D,
        I64_1D,
        F32_2D,
        F32_2D,
        F64_1D,
        F64_1D,
        F64_1D,
        float64,
        float64,
        float64,
        int64,
        float64,
        float64,
        float64,
        float64,
        float64,
        F32_2D,
    )
)

_fill_theta_weighted_scratch.compile(
    (
        I64_1D,
        I64_1D,
        F32_2D,
        F32_2D,
        F64_1D,
        F64_1D,
        F64_1D,
        float64,
        float64,
        int64,
        I64_2D,
        float64,
        float64,
        int64,
        float64,
        float64,
        float64,
        float64,
        float64,
        float64,
        F32_2D,
        I32_2D,
        F32_2D,
        I64_2D,
        I64_1D,
    )
)

_find_t_local_maxima_candidates.compile(
    (
        I64_2D,
        int64,
        float64,
        float64,
        I32_2D,
        F32_2D,
        F32_2D,
        I32_2D,
        F32_2D,
        F32_2D,
        F32_2D,
        F32_2D,
        I32_2D,
        I64_1D,
        float64,
        float64,
        float64,
        float64,
        float64,
        int64,
        int64,
    )
)

_apply_rho_nms_output_candidates.compile(
    (
        F32_2D,
        F32_2D,
        F32_2D,
        F32_2D,
        I32_2D,
        I64_1D,
        F32_1D,
        F32_1D,
        F32_1D,
        F32_1D,
        I32_1D,
        I32_1D,
        I64_1D,
        int64,
        float64,
        int64,
    )
)
