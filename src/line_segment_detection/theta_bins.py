from __future__ import annotations

import numpy as np
from numba import float64, int64, njit, types

from .numba_types import BOOL_1D, F32_1D, F32_2D, F64_1D, F64_2D, F64_3D, I32_1D, I64_1D


@njit(
    types.Tuple((I64_1D, I32_1D, F32_1D, F32_1D, F32_1D))(
        F32_1D,
        F32_1D,
        F32_1D,
        I32_1D,
        I64_1D,
        BOOL_1D,
        int64,
        int64,
    ),
    cache=True,
)
def _accepted_output_candidates_to_theta_record_arrays(
    output_t_start: np.ndarray,
    output_t_end: np.ndarray,
    output_quality: np.ndarray,
    output_rho_indices: np.ndarray,
    output_counts_by_theta: np.ndarray,
    accepted_mask: np.ndarray,
    rho_min_bin: int,
    max_output_candidates_per_theta: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    theta_count = output_counts_by_theta.shape[0]
    theta_offsets = np.empty((theta_count + 1,), dtype=np.int64)
    theta_offsets[0] = 0
    accepted_count = 0
    for theta_idx in range(theta_count):
        start = theta_idx * max_output_candidates_per_theta
        end = start + int(output_counts_by_theta[theta_idx])
        for output_idx in range(start, end):
            if not bool(accepted_mask[output_idx]):
                continue
            t0 = float(output_t_start[output_idx])
            t1 = float(output_t_end[output_idx])
            quality = float(output_quality[output_idx])
            if t1 < t0:
                tmp = t0
                t0 = t1
                t1 = tmp
            length = t1 - t0
            if (
                np.isfinite(t0)
                and np.isfinite(t1)
                and np.isfinite(quality)
                and length > 1e-12
            ):
                accepted_count += 1
        theta_offsets[theta_idx + 1] = accepted_count

    rho_bins = np.empty((accepted_count,), dtype=np.int32)
    t0_values = np.empty((accepted_count,), dtype=np.float32)
    t1_values = np.empty((accepted_count,), dtype=np.float32)
    quality_values = np.empty((accepted_count,), dtype=np.float32)
    for theta_idx in range(theta_count):
        write_idx = theta_offsets[theta_idx]
        start = theta_idx * max_output_candidates_per_theta
        end = start + int(output_counts_by_theta[theta_idx])
        for output_idx in range(start, end):
            if not bool(accepted_mask[output_idx]):
                continue

            t0 = float(output_t_start[output_idx])
            t1 = float(output_t_end[output_idx])
            quality = float(output_quality[output_idx])
            if t1 < t0:
                tmp = t0
                t0 = t1
                t1 = tmp
            length = t1 - t0
            if (
                not np.isfinite(t0)
                or not np.isfinite(t1)
                or not np.isfinite(quality)
                or length <= 1e-12
            ):
                continue

            rho_bins[write_idx] = rho_min_bin + int(output_rho_indices[output_idx])
            t0_values[write_idx] = t0
            t1_values[write_idx] = t1
            quality_values[write_idx] = quality
            write_idx += 1

    return theta_offsets, rho_bins, t0_values, t1_values, quality_values


@njit(
    types.Tuple((F64_3D, I64_1D))(
        F32_1D,
        F32_1D,
        F32_1D,
        I32_1D,
        I64_1D,
        BOOL_1D,
        float64,
        float64,
        int64,
    ),
    cache=True,
)
def _accepted_output_candidates_to_theta_bins(
    output_t_start: np.ndarray,
    output_t_end: np.ndarray,
    output_score: np.ndarray,
    output_rho_indices: np.ndarray,
    output_counts_by_theta: np.ndarray,
    accepted_mask: np.ndarray,
    rho_min: float,
    rho_bin_size: float,
    max_output_candidates_per_theta: int,
) -> tuple[np.ndarray, np.ndarray]:
    theta_count = output_counts_by_theta.shape[0]
    theta_bins = np.empty(
        (theta_count, max_output_candidates_per_theta, 4), dtype=np.float64)
    theta_bin_counts = np.zeros((theta_count,), dtype=np.int64)

    for theta_idx in range(theta_count):
        start = theta_idx * max_output_candidates_per_theta
        end = start + int(output_counts_by_theta[theta_idx])
        for output_idx in range(start, end):
            if not bool(accepted_mask[output_idx]):
                continue
            rho_idx = int(output_rho_indices[output_idx])
            rho = rho_min + float(rho_idx) * rho_bin_size
            t0 = float(output_t_start[output_idx])
            t1 = float(output_t_end[output_idx])
            score = float(output_score[output_idx])
            length = abs(t1 - t0)
            if (
                not np.isfinite(rho)
                or not np.isfinite(t0)
                or not np.isfinite(t1)
                or not np.isfinite(score)
                or length <= 1e-12
            ):
                continue
            if t1 < t0:
                tmp = t0
                t0 = t1
                t1 = tmp

            write_idx = theta_bin_counts[theta_idx]
            theta_bins[theta_idx, write_idx, 0] = rho
            theta_bins[theta_idx, write_idx, 1] = t0
            theta_bins[theta_idx, write_idx, 2] = t1
            theta_bins[theta_idx, write_idx, 3] = score
            theta_bin_counts[theta_idx] += 1

    return theta_bins, theta_bin_counts


@njit(
    types.Tuple((F64_3D, I64_1D))(F64_3D, I64_1D, F64_1D, float64),
    cache=True,
)
def _fold_polarity_aware_theta_bins(
    theta_bins: np.ndarray,
    theta_bin_counts: np.ndarray,
    theta_values: np.ndarray,
    theta_bin_size: float,
) -> tuple[np.ndarray, np.ndarray]:
    folded_theta_count = int(np.ceil(np.pi / theta_bin_size))
    folded_counts = np.zeros((folded_theta_count,), dtype=np.int64)

    for theta_idx in range(theta_bin_counts.shape[0]):
        theta = float(theta_values[theta_idx])
        folded_theta = theta % np.pi
        folded_idx = int(np.floor(folded_theta / theta_bin_size + 0.5))
        if folded_idx >= folded_theta_count:
            folded_idx -= folded_theta_count
        folded_counts[folded_idx] += int(theta_bin_counts[theta_idx])

    max_folded_count = 0
    for theta_idx in range(folded_theta_count):
        if folded_counts[theta_idx] > max_folded_count:
            max_folded_count = int(folded_counts[theta_idx])

    value_count = theta_bins.shape[2]
    folded_bins = np.empty(
        (folded_theta_count, max_folded_count, value_count), dtype=np.float64)
    folded_writes = np.zeros((folded_theta_count,), dtype=np.int64)

    for theta_idx in range(theta_bin_counts.shape[0]):
        theta = float(theta_values[theta_idx])
        folded_theta = theta % np.pi
        folded_idx = int(np.floor(folded_theta / theta_bin_size + 0.5))
        if folded_idx >= folded_theta_count:
            folded_idx -= folded_theta_count

        opposite_polarity = theta >= np.pi
        for segment_idx in range(int(theta_bin_counts[theta_idx])):
            rho = float(theta_bins[theta_idx, segment_idx, 0])
            t0 = float(theta_bins[theta_idx, segment_idx, 1])
            t1 = float(theta_bins[theta_idx, segment_idx, 2])
            score = 0.0
            if value_count > 3:
                score = float(theta_bins[theta_idx, segment_idx, 3])
            if opposite_polarity:
                rho = -rho
                new_t0 = -t1
                new_t1 = -t0
                t0 = new_t0
                t1 = new_t1

            write_idx = folded_writes[folded_idx]
            folded_bins[folded_idx, write_idx, 0] = rho
            folded_bins[folded_idx, write_idx, 1] = t0
            folded_bins[folded_idx, write_idx, 2] = t1
            if value_count > 3:
                folded_bins[folded_idx, write_idx, 3] = score
            folded_writes[folded_idx] += 1

    return folded_bins, folded_counts


@njit(F32_2D(F64_3D, I64_1D, F64_1D), cache=True)
def _theta_bins_to_xyxy_segments(
    theta_bins: np.ndarray,
    theta_bin_counts: np.ndarray,
    theta_values: np.ndarray,
) -> np.ndarray:
    segment_count = 0
    for theta_idx in range(theta_bin_counts.shape[0]):
        segment_count += int(theta_bin_counts[theta_idx])

    segments = np.empty((segment_count, 4), dtype=np.float32)
    write_idx = 0
    for theta_idx in range(theta_bin_counts.shape[0]):
        theta = float(theta_values[theta_idx])
        theta_cos = np.cos(theta)
        theta_sin = np.sin(theta)
        for segment_idx in range(int(theta_bin_counts[theta_idx])):
            rho = float(theta_bins[theta_idx, segment_idx, 0])
            t0 = float(theta_bins[theta_idx, segment_idx, 1])
            t1 = float(theta_bins[theta_idx, segment_idx, 2])
            segments[write_idx, 0] = rho * theta_cos - t0 * theta_sin
            segments[write_idx, 1] = rho * theta_sin + t0 * theta_cos
            segments[write_idx, 2] = rho * theta_cos - t1 * theta_sin
            segments[write_idx, 3] = rho * theta_sin + t1 * theta_cos
            write_idx += 1

    return segments


@njit(F32_2D(I64_1D, I32_1D, F32_1D, F32_1D, F32_1D, float64, float64), cache=True)
def _theta_record_arrays_to_xyxy_segments(
    theta_offsets: np.ndarray,
    rho_bins: np.ndarray,
    t0_values: np.ndarray,
    t1_values: np.ndarray,
    quality_values: np.ndarray,
    theta_bin_size: float,
    rho_bin_size: float,
) -> np.ndarray:
    segments = np.empty((rho_bins.shape[0], 5), dtype=np.float32)
    write_idx = 0
    for theta_idx in range(theta_offsets.shape[0] - 1):
        theta = float(theta_idx) * theta_bin_size
        theta_cos = np.cos(theta)
        theta_sin = np.sin(theta)
        for record_idx in range(int(theta_offsets[theta_idx]), int(theta_offsets[theta_idx + 1])):
            rho = float(rho_bins[record_idx]) * rho_bin_size
            t0 = float(t0_values[record_idx])
            t1 = float(t1_values[record_idx])
            quality = float(quality_values[record_idx])
            segments[write_idx, 0] = rho * theta_cos - t0 * theta_sin
            segments[write_idx, 1] = rho * theta_sin + t0 * theta_cos
            segments[write_idx, 2] = rho * theta_cos - t1 * theta_sin
            segments[write_idx, 3] = rho * theta_sin + t1 * theta_cos
            segments[write_idx, 4] = quality
            write_idx += 1

    return segments
