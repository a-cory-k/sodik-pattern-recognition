from __future__ import annotations

import numpy as np
from numba import float32, int32, int64, njit

F32_1D = float32[::1]
I32_1D = int32[::1]
I64_1D = int64[::1]


def fold_theta_records_to_pi(
    theta_offsets: np.ndarray,
    rho_bins: np.ndarray,
    t0_values: np.ndarray,
    t1_values: np.ndarray,
    quality_values: np.ndarray,
    pi_theta_count: int,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    int,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Return pi-period theta records and dense theta/rho lookup metadata.

    The detector emits signed-gradient records on a 2*pi theta period. For
    geometry that is insensitive to gradient polarity, the second half can be
    folded onto the first half by transforming `(theta, rho, t)` to
    `(theta - pi, -rho, -t)`.

    The record payload stays in compact sparse arrays.  The dense lookup maps
    `(theta, rho_bin - rho_min_bin)` to a non-empty rho-group id, or -1 when
    there are no records in that bin.  `group_offsets[group]:group_offsets[group
    + 1]` slices the folded record arrays for that dense lookup hit, and
    `theta_group_offsets`/`group_rho_bins` provide compact iteration over only
    non-empty rho bins.
    """
    offsets = np.ascontiguousarray(theta_offsets, dtype=np.int64)
    rho = np.ascontiguousarray(rho_bins, dtype=np.int32)
    t0 = np.ascontiguousarray(t0_values, dtype=np.float32)
    t1 = np.ascontiguousarray(t1_values, dtype=np.float32)
    quality = np.ascontiguousarray(quality_values, dtype=np.float32)

    if offsets.ndim != 1 or offsets.shape[0] < 1:
        raise ValueError("theta_offsets must be a 1D offset array")
    if (
        rho.ndim != 1
        or t0.ndim != 1
        or t1.ndim != 1
        or quality.ndim != 1
        or rho.shape[0] != t0.shape[0]
        or rho.shape[0] != t1.shape[0]
        or rho.shape[0] != quality.shape[0]
    ):
        raise ValueError("rho_bins, t0, t1, quality must be 1D arrays with equal length")
    if offsets[0] != 0 or offsets[-1] > rho.shape[0]:
        raise ValueError("theta_offsets has invalid bounds")
    if pi_theta_count <= 0:
        raise ValueError("pi_theta_count must be positive")

    source_theta_count = offsets.shape[0] - 1
    if source_theta_count == pi_theta_count:
        source_periods = 1
    elif source_theta_count == 2 * pi_theta_count:
        source_periods = 2
    else:
        raise ValueError(
            "theta_offsets length does not match either pi or 2*pi period for pi_theta_count"
        )

    (
        folded_offsets,
        folded_rho,
        folded_t0,
        folded_t1,
        folded_quality,
    ) = _fold_theta_records_to_pi_numba(
        offsets,
        rho,
        t0,
        t1,
        quality,
        int(pi_theta_count),
        int(source_periods),
    )
    (
        rho_min_bin,
        theta_rho_group_lookup,
        theta_group_offsets,
        group_rho_bins,
        group_record_offsets,
    ) = build_theta_rho_dense_lookup(folded_offsets, folded_rho)
    return (
        folded_offsets,
        folded_rho,
        folded_t0,
        folded_t1,
        folded_quality,
        rho_min_bin,
        theta_rho_group_lookup,
        theta_group_offsets,
        group_rho_bins,
        group_record_offsets,
    )


def build_theta_rho_dense_lookup(
    theta_offsets: np.ndarray,
    rho_bins: np.ndarray,
) -> tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build dense rho-bin lookup metadata over sorted theta slices."""
    offsets = np.ascontiguousarray(theta_offsets, dtype=np.int64)
    rho = np.ascontiguousarray(rho_bins, dtype=np.int32)
    if offsets.ndim != 1 or offsets.shape[0] < 1:
        raise ValueError("theta_offsets must be a 1D offset array")
    if rho.ndim != 1:
        raise ValueError("rho_bins must be a 1D array")
    if offsets[0] != 0 or offsets[-1] > rho.shape[0]:
        raise ValueError("theta_offsets has invalid bounds")
    return _build_theta_rho_dense_lookup_numba(offsets, rho)


@njit(cache=True)
def _build_theta_rho_dense_lookup_numba(
    theta_offsets: np.ndarray,
    rho_bins: np.ndarray,
) -> tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    theta_count = theta_offsets.shape[0] - 1
    if rho_bins.shape[0] == 0:
        return (
            0,
            np.empty((theta_count, 0), dtype=np.int64),
            np.zeros(theta_count + 1, dtype=np.int64),
            np.empty(0, dtype=np.int32),
            np.zeros(1, dtype=np.int64),
        )

    rho_min_bin = int(rho_bins[0])
    rho_max_bin = int(rho_bins[0])
    group_count = 0

    for theta_idx in range(theta_count):
        start = int(theta_offsets[theta_idx])
        end = int(theta_offsets[theta_idx + 1])
        prev_rho = 0
        have_prev = False
        for record_idx in range(start, end):
            rho = int(rho_bins[record_idx])
            if rho < rho_min_bin:
                rho_min_bin = rho
            if rho > rho_max_bin:
                rho_max_bin = rho
            if not have_prev or rho != prev_rho:
                group_count += 1
                prev_rho = rho
                have_prev = True

    rho_span = rho_max_bin - rho_min_bin + 1
    theta_rho_group_lookup = np.empty((theta_count, rho_span), dtype=np.int64)
    for theta_idx in range(theta_count):
        for local_rho in range(rho_span):
            theta_rho_group_lookup[theta_idx, local_rho] = -1

    theta_group_offsets = np.empty(theta_count + 1, dtype=np.int64)
    group_rho_bins = np.empty(group_count, dtype=np.int32)
    group_record_offsets = np.empty(group_count + 1, dtype=np.int64)

    group_idx = 0
    theta_group_offsets[0] = 0
    for theta_idx in range(theta_count):
        start = int(theta_offsets[theta_idx])
        end = int(theta_offsets[theta_idx + 1])
        record_idx = start
        while record_idx < end:
            rho = int(rho_bins[record_idx])
            group_start = record_idx
            record_idx += 1
            while record_idx < end and int(rho_bins[record_idx]) == rho:
                record_idx += 1

            theta_rho_group_lookup[theta_idx, rho - rho_min_bin] = group_idx
            group_rho_bins[group_idx] = rho
            group_record_offsets[group_idx] = group_start
            group_idx += 1

        theta_group_offsets[theta_idx + 1] = group_idx

    group_record_offsets[group_count] = int(theta_offsets[theta_count])
    return (
        rho_min_bin,
        theta_rho_group_lookup,
        theta_group_offsets,
        group_rho_bins,
        group_record_offsets,
    )


@njit(cache=True)
def _fold_theta_records_to_pi_numba(
    theta_offsets: np.ndarray,
    rho_bins: np.ndarray,
    t0_values: np.ndarray,
    t1_values: np.ndarray,
    quality_values: np.ndarray,
    pi_theta_count: int,
    source_periods: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    folded_offsets = np.empty(pi_theta_count + 1, dtype=np.int64)
    folded_counts = np.zeros(pi_theta_count, dtype=np.int64)

    for source_theta in range(pi_theta_count * source_periods):
        folded_theta = source_theta
        if folded_theta >= pi_theta_count:
            folded_theta -= pi_theta_count
        folded_counts[folded_theta] += (
            theta_offsets[source_theta + 1] - theta_offsets[source_theta]
        )

    folded_offsets[0] = 0
    for theta_idx in range(pi_theta_count):
        folded_offsets[theta_idx + 1] = (
            folded_offsets[theta_idx] + folded_counts[theta_idx]
        )

    total = folded_offsets[pi_theta_count]
    folded_rho = np.empty(total, dtype=np.int32)
    folded_t0 = np.empty(total, dtype=np.float32)
    folded_t1 = np.empty(total, dtype=np.float32)
    folded_quality = np.empty(total, dtype=np.float32)
    write_offsets = folded_offsets[:-1].copy()

    for source_theta in range(pi_theta_count * source_periods):
        folded_theta = source_theta
        flip = False
        if folded_theta >= pi_theta_count:
            folded_theta -= pi_theta_count
            flip = True

        source_start = theta_offsets[source_theta]
        source_end = theta_offsets[source_theta + 1]
        for source_idx in range(source_start, source_end):
            write_idx = write_offsets[folded_theta]
            write_offsets[folded_theta] = write_idx + 1

            if flip:
                folded_rho[write_idx] = -rho_bins[source_idx]
                folded_t0[write_idx] = -t1_values[source_idx]
                folded_t1[write_idx] = -t0_values[source_idx]
            else:
                folded_rho[write_idx] = rho_bins[source_idx]
                folded_t0[write_idx] = t0_values[source_idx]
                folded_t1[write_idx] = t1_values[source_idx]
            folded_quality[write_idx] = quality_values[source_idx]

    _sort_theta_record_slices_by_rho_t0(
        folded_offsets,
        folded_rho,
        folded_t0,
        folded_t1,
        folded_quality,
    )
    return folded_offsets, folded_rho, folded_t0, folded_t1, folded_quality


@njit(cache=True)
def _sort_theta_record_slices_by_rho_t0(
    theta_offsets: np.ndarray,
    rho_bins: np.ndarray,
    t0_values: np.ndarray,
    t1_values: np.ndarray,
    quality_values: np.ndarray,
) -> None:
    for theta_idx in range(theta_offsets.shape[0] - 1):
        start = theta_offsets[theta_idx]
        end = theta_offsets[theta_idx + 1]
        gap = (end - start) // 2
        while gap > 0:
            for idx in range(start + gap, end):
                key_rho = rho_bins[idx]
                key_t0 = t0_values[idx]
                key_t1 = t1_values[idx]
                key_quality = quality_values[idx]

                j = idx
                while j >= start + gap:
                    prev = j - gap
                    if (
                        rho_bins[prev] < key_rho
                        or (rho_bins[prev] == key_rho and t0_values[prev] <= key_t0)
                    ):
                        break
                    rho_bins[j] = rho_bins[prev]
                    t0_values[j] = t0_values[prev]
                    t1_values[j] = t1_values[prev]
                    quality_values[j] = quality_values[prev]
                    j = prev

                rho_bins[j] = key_rho
                t0_values[j] = key_t0
                t1_values[j] = key_t1
                quality_values[j] = key_quality
            gap //= 2


_fold_theta_records_to_pi_numba.compile(
    (I64_1D, I32_1D, F32_1D, F32_1D, F32_1D, int64, int64)
)

_build_theta_rho_dense_lookup_numba.compile((I64_1D, I32_1D))

_sort_theta_record_slices_by_rho_t0.compile(
    (I64_1D, I32_1D, F32_1D, F32_1D, F32_1D)
)
