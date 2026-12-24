"""Theta/rho/t aggregate score index.

This module is a proposed replacement layout for the current
``compute_theta_bin_area_score_data`` pipeline.

Assumptions
-----------
Input segments are in SoA binned polar-line coordinates:

    theta_offsets[int64], rho_bins[int32], t0[float32], t1[float32], quality[float32]

For theta bin ``i``, the segment slice is
``theta_offsets[i]:theta_offsets[i + 1]`` and is sorted by ``rho_bins, t0``.
Theta is on a 2*pi period. The module first folds it to a pi-period line
representation. For bins in the second half, the equivalent line is:

    (theta - pi, -rho, -t)

so the folded segment becomes:

    theta_bin := theta_bin - pi_theta_count
    rho_bin   := -rho_bin
    t0, t1    := -t1, -t0

Rho convention
--------------
This file uses signed rho-bin ids whose physical bin center is:

    rho = rho_bin * rho_bin_size

If your current representation uses non-negative array indices with a rho
origin, convert to signed rho-bin ids before calling this module, or adapt
``_rho_bin_center`` / ``_rho_to_bin``.

Output structure
----------------
The hot output is anonymous aggregate support, not source-segment ancestry.
For every non-empty (theta_bin, rho_bin) group we store:

    group -> combined intervals
    combined interval -> minus quadratic pieces
    combined interval -> plus quadratic pieces

The exact corner stage can therefore do:

    group id lookup
    combined interval lookup
    direct combined -> minus/plus piece slice
    local piece scan/evaluation at exact t

No source segment ids are stored in the persistent output.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Optional, Tuple

import numpy as np
from loguru import logger
from numba import njit, prange

from .interval_area_quadratics import _compute_interval_area_quadratic_pieces_numba


SEG_THETA = 0
SEG_RHO = 1
SEG_T0 = 2
SEG_T1 = 3
SEG_QUALITY = 4
SEG_COLS = 5

POST_THETA = 0
POST_RHO = 1
POST_T0 = 2
POST_T1 = 3
POST_QUALITY = 4
POST_COLS = 5


@dataclass(slots=True)
class ThetaRhoScoreIndex:
    """Aggregate score index consumed by the corner-intersection stage."""

    theta_count: int
    rho_bin_size: float
    rho_min_bin: int
    rho_span: int

    # Dense lookup. Shape: (theta_count, rho_span). Value -1 means empty.
    # rho index is addressed as rho_bin - rho_min_bin.
    group_id_by_theta_rho: Optional[np.ndarray]

    # Sparse rho runs per theta. Each run contains consecutive non-empty rho bins.
    theta_run_offsets: np.ndarray          # int32[theta_count + 1]
    run_rho_start: np.ndarray              # int32[run_count], inclusive
    run_rho_end: np.ndarray                # int32[run_count], exclusive
    run_group_start: np.ndarray            # int32[run_count]

    # Group identity. Groups are sorted by (theta_bin, rho_bin).
    group_theta_bin: np.ndarray            # int16/group int32-compatible
    group_rho_bin: np.ndarray              # int32[group_count]

    # group -> combined interval slice.
    group_combined_start: np.ndarray       # int32[group_count]
    group_combined_count: np.ndarray       # int32[group_count]

    # combined interval geometry.
    combined_t0: np.ndarray                # float32[combined_count]
    combined_t1: np.ndarray                # float32[combined_count]

    # combined interval -> side piece slices.
    combined_minus_piece_start: np.ndarray # int32[combined_count]
    combined_minus_piece_count: np.ndarray # int32[combined_count]
    combined_plus_piece_start: np.ndarray  # int32[combined_count]
    combined_plus_piece_count: np.ndarray  # int32[combined_count]

    # Side quadratic pieces. Score is a*t^2 + b*t + c on [t0, t1].
    minus_piece_t0: np.ndarray             # float32[minus_piece_count]
    minus_piece_t1: np.ndarray
    minus_piece_a: np.ndarray
    minus_piece_b: np.ndarray
    minus_piece_c: np.ndarray

    plus_piece_t0: np.ndarray              # float32[plus_piece_count]
    plus_piece_t1: np.ndarray
    plus_piece_a: np.ndarray
    plus_piece_b: np.ndarray
    plus_piece_c: np.ndarray

    # Debug/profiling counters.
    folded_segment_count: int
    posting_count: int
    group_count: int


@dataclass(slots=True)
class ScoreWorkspace:
    """Optional reusable allocation workspace.

    The wrapper can reuse this across frames/images. Capacities are only hints;
    when they are too small, the wrapper grows and reruns only the affected
    stage.
    """

    posting_capacity: int = 0
    combined_capacity: int = 0
    minus_piece_capacity: int = 0
    plus_piece_capacity: int = 0


def fold_2pi_theta_records_to_pi(
    theta_offsets_2pi: np.ndarray,
    rho_bins_2pi: np.ndarray,
    t0_2pi: np.ndarray,
    t1_2pi: np.ndarray,
    quality_2pi: np.ndarray,
    pi_theta_count: int,
) -> np.ndarray:
    """Fold theta-sliced 2*pi records into sorted pi-period records."""
    offsets = np.asarray(theta_offsets_2pi, dtype=np.int64)
    rho_bins = np.asarray(rho_bins_2pi, dtype=np.int32)
    t0 = np.asarray(t0_2pi, dtype=np.float32)
    t1 = np.asarray(t1_2pi, dtype=np.float32)
    quality = np.asarray(quality_2pi, dtype=np.float32)
    if offsets.ndim != 1 or offsets.shape[0] < 1:
        raise ValueError("theta_offsets_2pi must be a 1D offset array")
    if (
        rho_bins.ndim != 1
        or t0.ndim != 1
        or t1.ndim != 1
        or quality.ndim != 1
        or rho_bins.shape[0] != t0.shape[0]
        or rho_bins.shape[0] != t1.shape[0]
        or rho_bins.shape[0] != quality.shape[0]
    ):
        raise ValueError("rho_bins, t0, t1, quality must be 1D arrays with equal length")
    if offsets[0] != 0 or offsets[-1] > rho_bins.shape[0]:
        raise ValueError("theta_offsets_2pi has invalid bounds")

    folded = _fold_2pi_theta_records_to_pi_numba(
        offsets,
        rho_bins,
        t0,
        t1,
        quality,
        int(pi_theta_count),
    )
    if folded.shape[0] == 0:
        return folded

    # Folding can move rows across theta/rho, so restore the required ordering.
    order = np.lexsort((folded[:, SEG_T0], folded[:, SEG_RHO], folded[:, SEG_THETA]))
    return np.ascontiguousarray(folded[order])


def compute_theta_rho_score_index(
    theta_offsets_2pi: np.ndarray,
    rho_bins_2pi: np.ndarray,
    t0_2pi: np.ndarray,
    t1_2pi: np.ndarray,
    quality_2pi: np.ndarray,
    *,
    theta_bin_size: float,
    rho_bin_size: float,
    support_angle_tol: float,
    band_half_width: float,
    min_length: float,
    max_length: float,
    alpha: float,
    zero_eps: float,
    pi_theta_count: Optional[int] = None,
    build_dense_lookup: bool = True,
    workspace: Optional[ScoreWorkspace] = None,
) -> ThetaRhoScoreIndex:
    """Compute aggregate score index from theta-sliced SoA Hough segments.

    Segment arrays are grouped by ``theta_offsets_2pi``. Slices are expected
    sorted by rho and t0. Folding from the detector's 2*pi theta period to
    pi-period line coordinates happens here. Quality is interpreted as the
    interval height/weight used by the area score.
    """
    if pi_theta_count is None:
        theta_count = int(np.asarray(theta_offsets_2pi).shape[0] - 1)
        if theta_count >= 2:
            pi_theta_count = theta_count // 2
        else:
            pi_theta_count = int(round(math.pi / theta_bin_size))

    if workspace is None:
        workspace = ScoreWorkspace()

    total_start = time.perf_counter()
    stage_start = total_start
    folded = fold_2pi_theta_records_to_pi(
        theta_offsets_2pi,
        rho_bins_2pi,
        t0_2pi,
        t1_2pi,
        quality_2pi,
        pi_theta_count,
    )
    fold_ms = (time.perf_counter() - stage_start) * 1000.0
    if folded.shape[0] == 0:
        logger.debug(
            "theta-rho index timings: fold_sort={:.2f} ms; total={:.2f} ms; folded_segments=0",
            fold_ms,
            (time.perf_counter() - total_start) * 1000.0,
        )
        return _empty_index(pi_theta_count, rho_bin_size, build_dense_lookup)

    stage_start = time.perf_counter()
    posting_capacity_counts = _posting_capacity_counts_numba(
        folded,
        pi_theta_count,
        float(theta_bin_size),
        float(rho_bin_size),
        float(support_angle_tol),
        float(band_half_width),
    )
    posting_capacity_offsets = _prefix_sum_i32(posting_capacity_counts)
    estimated_posting_capacity = int(posting_capacity_offsets[-1])
    posting_count_ms = (time.perf_counter() - stage_start) * 1000.0
    if estimated_posting_capacity <= 0:
        logger.debug(
            "theta-rho index timings: fold_sort={:.2f} ms; posting_capacity={:.2f} ms; total={:.2f} ms; estimated_postings=0",
            fold_ms,
            posting_count_ms,
            (time.perf_counter() - total_start) * 1000.0,
        )
        return _empty_index(pi_theta_count, rho_bin_size, build_dense_lookup)

    stage_start = time.perf_counter()
    workspace.posting_capacity = max(workspace.posting_capacity, estimated_posting_capacity)

    raw_postings = np.empty((workspace.posting_capacity, POST_COLS), dtype=np.float64)
    actual_counts = np.zeros((folded.shape[0],), dtype=np.int32)
    overflow = np.zeros((1,), dtype=np.int32)
    posting_alloc_ms = (time.perf_counter() - stage_start) * 1000.0

    stage_start = time.perf_counter()
    _fill_postings_numba(
        folded,
        posting_capacity_offsets,
        pi_theta_count,
        float(theta_bin_size),
        float(rho_bin_size),
        float(support_angle_tol),
        float(band_half_width),
        raw_postings,
        actual_counts,
        overflow,
    )
    posting_fill_retries = 0
    if overflow[0] != 0:
        posting_fill_retries += 1
        # Should be rare because capacities are conservative. Grow and retry once.
        workspace.posting_capacity = int(max(workspace.posting_capacity * 2, estimated_posting_capacity + 1024))
        raw_postings = np.empty((workspace.posting_capacity, POST_COLS), dtype=np.float64)
        actual_counts.fill(0)
        overflow.fill(0)
        _fill_postings_numba(
            folded,
            posting_capacity_offsets,
            pi_theta_count,
            float(theta_bin_size),
            float(rho_bin_size),
            float(support_angle_tol),
            float(band_half_width),
            raw_postings,
            actual_counts,
            overflow,
        )
        if overflow[0] != 0:
            raise RuntimeError("posting workspace overflow even after growth")
    posting_fill_ms = (time.perf_counter() - stage_start) * 1000.0

    stage_start = time.perf_counter()
    actual_offsets = _prefix_sum_i32(actual_counts)
    posting_count = int(actual_offsets[-1])
    posting_actual_count_ms = (time.perf_counter() - stage_start) * 1000.0
    if posting_count <= 0:
        logger.debug(
            "theta-rho index timings: fold_sort={:.2f} ms; posting_capacity={:.2f} ms; posting_alloc={:.2f} ms; posting_fill={:.2f} ms; actual_posting_count={:.2f} ms; total={:.2f} ms; postings=0",
            fold_ms,
            posting_count_ms,
            posting_alloc_ms,
            posting_fill_ms,
            posting_actual_count_ms,
            (time.perf_counter() - total_start) * 1000.0,
        )
        return _empty_index(pi_theta_count, rho_bin_size, build_dense_lookup)

    stage_start = time.perf_counter()
    postings = np.empty((posting_count, POST_COLS), dtype=np.float64)
    _compact_variable_slices_numba(
        raw_postings,
        posting_capacity_offsets,
        actual_offsets,
        actual_counts,
        postings,
    )
    posting_compact_ms = (time.perf_counter() - stage_start) * 1000.0

    # Sort by target theta, rho bin, t0. From this point on, all grouping is cheap.
    stage_start = time.perf_counter()
    order = np.lexsort((postings[:, POST_T0], postings[:, POST_RHO], postings[:, POST_THETA]))
    postings = np.ascontiguousarray(postings[order])
    posting_sort_ms = (time.perf_counter() - stage_start) * 1000.0

    stage_start = time.perf_counter()
    group_count = int(_count_groups_numba(postings))
    if group_count <= 0:
        logger.debug(
            "theta-rho index timings: fold_sort={:.2f} ms; posting_capacity={:.2f} ms; posting_alloc={:.2f} ms; posting_fill={:.2f} ms; posting_count={:.2f} ms; posting_compact={:.2f} ms; posting_sort={:.2f} ms; total={:.2f} ms; groups=0",
            fold_ms,
            posting_count_ms,
            posting_alloc_ms,
            posting_fill_ms,
            posting_actual_count_ms,
            posting_compact_ms,
            posting_sort_ms,
            (time.perf_counter() - total_start) * 1000.0,
        )
        return _empty_index(pi_theta_count, rho_bin_size, build_dense_lookup)

    group_theta = np.empty((group_count,), dtype=np.int32)
    group_rho = np.empty((group_count,), dtype=np.int32)
    group_posting_offsets = np.empty((group_count + 1,), dtype=np.int32)
    _build_groups_from_sorted_postings_numba(postings, group_theta, group_rho, group_posting_offsets)
    grouping_ms = (time.perf_counter() - stage_start) * 1000.0

    stage_start = time.perf_counter()
    rho_min_bin = int(group_rho.min())
    rho_max_bin = int(group_rho.max())
    rho_span = rho_max_bin - rho_min_bin + 1

    dense_lookup = None
    if build_dense_lookup:
        dense_lookup = np.full((pi_theta_count, rho_span), -1, dtype=np.int32)
        _fill_dense_group_lookup_numba(group_theta, group_rho, rho_min_bin, dense_lookup)
    dense_lookup_ms = (time.perf_counter() - stage_start) * 1000.0

    stage_start = time.perf_counter()
    (
        theta_run_offsets,
        run_rho_start,
        run_rho_end,
        run_group_start,
    ) = _build_sparse_runs(group_theta, group_rho, pi_theta_count)
    sparse_runs_ms = (time.perf_counter() - stage_start) * 1000.0

    stage_start = time.perf_counter()
    # Score stage with arena-like per-group upper bounds. Groups write into
    # disjoint slices, so no final compaction is required.
    group_posting_counts = group_posting_offsets[1:] - group_posting_offsets[:-1]
    group_posting_counts_sq = group_posting_counts * group_posting_counts
    combined_cap_per_group = np.maximum(4, 4 * group_posting_counts).astype(np.int32)
    minus_piece_cap_per_group = np.maximum(16, 6 * group_posting_counts_sq).astype(np.int32)
    plus_piece_cap_per_group = np.maximum(16, 6 * group_posting_counts_sq).astype(np.int32)
    score_capacity_ms = (time.perf_counter() - stage_start) * 1000.0

    score_fill_start = time.perf_counter()
    combined_offsets_cap = _prefix_sum_i32(combined_cap_per_group)
    minus_piece_offsets_cap = _prefix_sum_i32(minus_piece_cap_per_group)
    plus_piece_offsets_cap = _prefix_sum_i32(plus_piece_cap_per_group)

    combined_capacity = int(combined_offsets_cap[-1])
    minus_piece_capacity = int(minus_piece_offsets_cap[-1])
    plus_piece_capacity = int(plus_piece_offsets_cap[-1])
    workspace.combined_capacity = max(workspace.combined_capacity, combined_capacity)
    workspace.minus_piece_capacity = max(workspace.minus_piece_capacity, minus_piece_capacity)
    workspace.plus_piece_capacity = max(workspace.plus_piece_capacity, plus_piece_capacity)

    score_arrays = _allocate_score_arrays(
        group_count,
        combined_capacity,
        minus_piece_capacity,
        plus_piece_capacity,
    )
    overflow = np.zeros((1,), dtype=np.int32)
    needed_combined = np.zeros((group_count,), dtype=np.int32)
    needed_minus = np.zeros((group_count,), dtype=np.int32)
    needed_plus = np.zeros((group_count,), dtype=np.int32)
    max_group_posting_count = int(np.max(group_posting_counts)) if group_count > 0 else 0
    score_scratch_starts = np.empty((max_group_posting_count,), dtype=np.float64)
    score_scratch_ends = np.empty((max_group_posting_count,), dtype=np.float64)
    score_scratch_qualities = np.empty((max_group_posting_count,), dtype=np.float64)

    _fill_score_arrays_numba(
        postings,
        group_posting_offsets,
        combined_offsets_cap,
        minus_piece_offsets_cap,
        plus_piece_offsets_cap,
        float(alpha),
        float(min_length),
        float(max_length),
        float(zero_eps),
        score_scratch_starts,
        score_scratch_ends,
        score_scratch_qualities,
        score_arrays[0],   # group_combined_start
        score_arrays[1],   # group_combined_count
        score_arrays[2],   # combined_t0
        score_arrays[3],   # combined_t1
        score_arrays[4],   # combined_minus_piece_start
        score_arrays[5],   # combined_minus_piece_count
        score_arrays[6],   # combined_plus_piece_start
        score_arrays[7],   # combined_plus_piece_count
        score_arrays[8],   # minus t0
        score_arrays[9],   # minus t1
        score_arrays[10],  # minus a
        score_arrays[11],  # minus b
        score_arrays[12],  # minus c
        score_arrays[13],  # plus t0
        score_arrays[14],  # plus t1
        score_arrays[15],  # plus a
        score_arrays[16],  # plus b
        score_arrays[17],  # plus c
        overflow,
        needed_combined,
        needed_minus,
        needed_plus,
    )
    if overflow[0] != 0:
        combined_local_cap = combined_cap_per_group
        minus_local_cap = minus_piece_cap_per_group
        plus_local_cap = plus_piece_cap_per_group
        combined_excess = needed_combined - combined_local_cap
        minus_excess = needed_minus - minus_local_cap
        plus_excess = needed_plus - plus_local_cap
        worst_combined_group = int(np.argmax(combined_excess)) if group_count > 0 else -1
        worst_minus_group = int(np.argmax(minus_excess)) if group_count > 0 else -1
        worst_plus_group = int(np.argmax(plus_excess)) if group_count > 0 else -1
        raise RuntimeError(
            "score index upper-bound overflow: "
            f"combined_total_capacity={combined_capacity}, "
            f"minus_total_capacity={minus_piece_capacity}, "
            f"plus_total_capacity={plus_piece_capacity}, "
            f"worst_combined_group={worst_combined_group}, "
            f"combined_group_capacity={int(combined_local_cap[worst_combined_group]) if worst_combined_group >= 0 else 0}, "
            f"combined_group_needed={int(needed_combined[worst_combined_group]) if worst_combined_group >= 0 else 0}, "
            f"worst_minus_group={worst_minus_group}, "
            f"minus_group_capacity={int(minus_local_cap[worst_minus_group]) if worst_minus_group >= 0 else 0}, "
            f"minus_group_needed={int(needed_minus[worst_minus_group]) if worst_minus_group >= 0 else 0}, "
            f"worst_plus_group={worst_plus_group}, "
            f"plus_group_capacity={int(plus_local_cap[worst_plus_group]) if worst_plus_group >= 0 else 0}, "
            f"plus_group_needed={int(needed_plus[worst_plus_group]) if worst_plus_group >= 0 else 0}"
        )
    score_fill_retries = 0
    score_fill_ms = (time.perf_counter() - score_fill_start) * 1000.0

    stage_start = time.perf_counter()
    compacted = score_arrays
    score_compact_ms = (time.perf_counter() - stage_start) * 1000.0

    total_ms = (time.perf_counter() - total_start) * 1000.0
    logger.debug(
        "theta-rho index timings: "
        "fold_sort={:.2f} ms; "
        "posting_capacity={:.2f} ms; "
        "posting_alloc={:.2f} ms; "
        "posting_fill={:.2f} ms (retries={}); "
        "posting_count={:.2f} ms; "
        "posting_compact={:.2f} ms; "
        "posting_sort={:.2f} ms; "
        "grouping={:.2f} ms; "
        "dense_lookup={:.2f} ms; "
        "sparse_runs={:.2f} ms; "
        "score_capacity={:.2f} ms; "
        "score_fill={:.2f} ms (retries={}); "
        "score_compact={:.2f} ms; "
        "total={:.2f} ms; "
        "folded_segments={}; estimated_postings={}; postings={}; groups={}; rho_span={}",
        fold_ms,
        posting_count_ms,
        posting_alloc_ms,
        posting_fill_ms,
        posting_fill_retries,
        posting_actual_count_ms,
        posting_compact_ms,
        posting_sort_ms,
        grouping_ms,
        dense_lookup_ms,
        sparse_runs_ms,
        score_capacity_ms,
        score_fill_ms,
        score_fill_retries,
        score_compact_ms,
        total_ms,
        folded.shape[0],
        estimated_posting_capacity,
        posting_count,
        group_count,
        rho_span,
    )

    return ThetaRhoScoreIndex(
        theta_count=pi_theta_count,
        rho_bin_size=float(rho_bin_size),
        rho_min_bin=rho_min_bin,
        rho_span=rho_span,
        group_id_by_theta_rho=dense_lookup,
        theta_run_offsets=theta_run_offsets,
        run_rho_start=run_rho_start,
        run_rho_end=run_rho_end,
        run_group_start=run_group_start,
        group_theta_bin=group_theta.astype(np.int16),
        group_rho_bin=group_rho,
        group_combined_start=compacted[0],
        group_combined_count=compacted[1],
        combined_t0=compacted[2],
        combined_t1=compacted[3],
        combined_minus_piece_start=compacted[4],
        combined_minus_piece_count=compacted[5],
        combined_plus_piece_start=compacted[6],
        combined_plus_piece_count=compacted[7],
        minus_piece_t0=compacted[8],
        minus_piece_t1=compacted[9],
        minus_piece_a=compacted[10],
        minus_piece_b=compacted[11],
        minus_piece_c=compacted[12],
        plus_piece_t0=compacted[13],
        plus_piece_t1=compacted[14],
        plus_piece_a=compacted[15],
        plus_piece_b=compacted[16],
        plus_piece_c=compacted[17],
        folded_segment_count=int(folded.shape[0]),
        posting_count=posting_count,
        group_count=group_count,
    )


@njit(cache=True)
def _fold_2pi_theta_records_to_pi_numba(
    theta_offsets: np.ndarray,
    rho_bins: np.ndarray,
    t0_values: np.ndarray,
    t1_values: np.ndarray,
    quality_values: np.ndarray,
    pi_theta_count: int,
) -> np.ndarray:
    out = np.empty((rho_bins.shape[0], SEG_COLS), dtype=np.float64)
    count = 0
    theta_count = theta_offsets.shape[0] - 1
    for theta in range(theta_count):
        folded_theta = theta
        opposite_polarity = False
        if folded_theta >= pi_theta_count:
            folded_theta -= pi_theta_count
            opposite_polarity = True
        folded_theta = folded_theta % pi_theta_count

        for record_idx in range(int(theta_offsets[theta]), int(theta_offsets[theta + 1])):
            rho = int(rho_bins[record_idx])
            t0 = float(t0_values[record_idx])
            t1 = float(t1_values[record_idx])
            quality = float(quality_values[record_idx])
            if not math.isfinite(t0) or not math.isfinite(t1) or not math.isfinite(quality):
                continue
            if quality <= 0.0:
                continue
            if opposite_polarity:
                rho = -rho
                nt0 = -t1
                nt1 = -t0
                t0 = nt0
                t1 = nt1
            if t1 < t0:
                tmp = t0
                t0 = t1
                t1 = tmp
            if t1 <= t0:
                continue

            out[count, SEG_THETA] = float(folded_theta)
            out[count, SEG_RHO] = float(rho)
            out[count, SEG_T0] = t0
            out[count, SEG_T1] = t1
            out[count, SEG_QUALITY] = quality
            count += 1
    return out[:count]


@njit(cache=True)
def _fold_2pi_segments_to_pi_numba(segments: np.ndarray, pi_theta_count: int) -> np.ndarray:
    out = np.empty((segments.shape[0], SEG_COLS), dtype=np.float64)
    count = 0
    two_pi_count = 2 * pi_theta_count
    for i in range(segments.shape[0]):
        theta = int(segments[i, SEG_THETA])
        rho = int(segments[i, SEG_RHO])
        t0 = segments[i, SEG_T0]
        t1 = segments[i, SEG_T1]
        quality = segments[i, SEG_QUALITY]
        if not math.isfinite(t0) or not math.isfinite(t1) or not math.isfinite(quality):
            continue
        if quality <= 0.0:
            continue
        theta = theta % two_pi_count
        if theta >= pi_theta_count:
            theta -= pi_theta_count
            rho = -rho
            nt0 = -t1
            nt1 = -t0
            t0 = nt0
            t1 = nt1
        if t1 < t0:
            tmp = t0
            t0 = t1
            t1 = tmp
        if t1 <= t0:
            continue
        out[count, SEG_THETA] = float(theta)
        out[count, SEG_RHO] = float(rho)
        out[count, SEG_T0] = t0
        out[count, SEG_T1] = t1
        out[count, SEG_QUALITY] = quality
        count += 1
    return out[:count]


@njit(cache=True)
def _allowed_angle(support_angle_tol: float, band_half_width: float, length: float) -> float:
    if length <= 1e-12:
        return 0.0
    ratio = (2.0 * band_half_width) / length
    if ratio >= 1.0:
        return support_angle_tol
    angle = math.asin(ratio)
    if angle < support_angle_tol:
        return angle
    return support_angle_tol


@njit(cache=True)
def _allowed_bin_radius(allowed_angle: float, theta_bin_size: float, theta_count: int) -> int:
    radius = int(math.ceil(allowed_angle / theta_bin_size))
    max_unique_radius = (theta_count - 1) // 2
    if radius > max_unique_radius:
        radius = max_unique_radius
    return radius


@njit(cache=True)
def _wrapped_pi_delta(delta: float) -> float:
    return (delta + 0.5 * math.pi) % math.pi - 0.5 * math.pi


@njit(cache=True)
def _angular_weight(abs_delta: float, zero_angle: float) -> float:
    if zero_angle <= 1e-12:
        if abs_delta <= 1e-12:
            return 1.0
        return 0.0
    scaled = abs_delta / zero_angle
    value = 1.0 - scaled * scaled
    if value > 0.0:
        return value
    return 0.0


@njit(cache=True)
def _rho_weight(target_rho_bin: int, projected_center: float, allowed_half_width: float, rho_bin_size: float) -> float:
    if allowed_half_width <= 1e-12:
        return 0.0
    rho_center = float(target_rho_bin) * rho_bin_size
    dist = rho_center - projected_center
    if dist < 0.0:
        dist = -dist
    if dist >= allowed_half_width:
        return 0.0
    scaled = dist / allowed_half_width
    value = 1.0 - scaled * scaled
    if value > 0.0:
        return value
    return 0.0


@njit(cache=True)
def _ceil_div_float_to_int(x: float, step: float) -> int:
    return int(math.ceil(x / step))


@njit(cache=True)
def _floor_div_float_to_int(x: float, step: float) -> int:
    return int(math.floor(x / step))


@njit(cache=True, parallel=True)
def _posting_capacity_counts_numba(
    folded: np.ndarray,
    theta_count: int,
    theta_bin_size: float,
    rho_bin_size: float,
    support_angle_tol: float,
    band_half_width: float,
) -> np.ndarray:
    counts = np.zeros((folded.shape[0],), dtype=np.int32)
    max_rho_bins_per_projection = int(math.ceil((2.0 * band_half_width) / rho_bin_size)) + 4
    if max_rho_bins_per_projection < 1:
        max_rho_bins_per_projection = 1
    for i in prange(folded.shape[0]):
        length = folded[i, SEG_T1] - folded[i, SEG_T0]
        allowed = _allowed_angle(support_angle_tol, band_half_width, length)
        radius = _allowed_bin_radius(allowed, theta_bin_size, theta_count)
        counts[i] = (2 * radius + 1) * max_rho_bins_per_projection
    return counts


def _prefix_sum_i32(counts: np.ndarray) -> np.ndarray:
    counts_i32 = np.asarray(counts, dtype=np.int32)
    offsets = np.empty((counts_i32.shape[0] + 1,), dtype=np.int32)
    offsets[0] = 0
    np.cumsum(counts_i32, dtype=np.int64, out=offsets[1:])
    if int(offsets[-1]) < 0:
        raise OverflowError("int32 offset overflow")
    return offsets


@njit(cache=True, parallel=True)
def _fill_postings_numba(
    folded: np.ndarray,
    capacity_offsets: np.ndarray,
    theta_count: int,
    theta_bin_size: float,
    rho_bin_size: float,
    support_angle_tol: float,
    band_half_width: float,
    raw_postings: np.ndarray,
    actual_counts: np.ndarray,
    overflow: np.ndarray,
) -> None:
    for i in prange(folded.shape[0]):
        source_theta_bin = int(folded[i, SEG_THETA])
        source_rho_bin = int(folded[i, SEG_RHO])
        source_t0 = folded[i, SEG_T0]
        source_t1 = folded[i, SEG_T1]
        source_quality = folded[i, SEG_QUALITY]
        length = source_t1 - source_t0
        if length <= 1e-12 or source_quality <= 0.0:
            continue

        allowed = _allowed_angle(support_angle_tol, band_half_width, length)
        radius = _allowed_bin_radius(allowed, theta_bin_size, theta_count)
        source_theta = float(source_theta_bin) * theta_bin_size
        source_rho = float(source_rho_bin) * rho_bin_size

        write_start = int(capacity_offsets[i])
        write_limit = int(capacity_offsets[i + 1])
        write_count = 0

        for delta_bin in range(-radius, radius + 1):
            target_theta_bin = source_theta_bin + delta_bin
            while target_theta_bin < 0:
                target_theta_bin += theta_count
            while target_theta_bin >= theta_count:
                target_theta_bin -= theta_count

            target_theta = float(target_theta_bin) * theta_bin_size
            delta = _wrapped_pi_delta(target_theta - source_theta)
            abs_delta = delta
            if abs_delta < 0.0:
                abs_delta = -abs_delta
            if abs_delta > allowed + 1e-12:
                continue

            aw = _angular_weight(abs_delta, support_angle_tol)
            if aw <= 0.0:
                continue

            c = math.cos(delta)
            s = math.sin(delta)

            rho_a = source_rho * c + source_t0 * s
            rho_b = source_rho * c + source_t1 * s
            t_a = -source_rho * s + source_t0 * c
            t_b = -source_rho * s + source_t1 * c

            projected_center = 0.5 * (rho_a + rho_b)
            projected_spread = rho_b - rho_a
            if projected_spread < 0.0:
                projected_spread = -projected_spread
            allowed_half_width = band_half_width - 0.5 * projected_spread
            if allowed_half_width <= 1e-12:
                continue

            projected_t0 = t_a
            projected_t1 = t_b
            if projected_t1 < projected_t0:
                tmp = projected_t0
                projected_t0 = projected_t1
                projected_t1 = tmp
            if projected_t1 <= projected_t0:
                continue

            rho_bin_start = _ceil_div_float_to_int(projected_center - allowed_half_width, rho_bin_size)
            rho_bin_end = _floor_div_float_to_int(projected_center + allowed_half_width, rho_bin_size)

            for target_rho_bin in range(rho_bin_start, rho_bin_end + 1):
                rw = _rho_weight(target_rho_bin, projected_center, allowed_half_width, rho_bin_size)
                if rw <= 0.0:
                    continue
                q = source_quality * aw * rw
                if q <= 0.0:
                    continue
                dst = write_start + write_count
                if dst >= write_limit or dst >= raw_postings.shape[0]:
                    overflow[0] = 1
                    continue
                raw_postings[dst, POST_THETA] = float(target_theta_bin)
                raw_postings[dst, POST_RHO] = float(target_rho_bin)
                raw_postings[dst, POST_T0] = projected_t0
                raw_postings[dst, POST_T1] = projected_t1
                raw_postings[dst, POST_QUALITY] = q
                write_count += 1
        actual_counts[i] = write_count


@njit(cache=True, parallel=True)
def _compact_variable_slices_numba(
    raw: np.ndarray,
    raw_offsets: np.ndarray,
    actual_offsets: np.ndarray,
    actual_counts: np.ndarray,
    compact: np.ndarray,
) -> None:
    for i in prange(actual_counts.shape[0]):
        src = int(raw_offsets[i])
        dst = int(actual_offsets[i])
        count = int(actual_counts[i])
        for j in range(count):
            for c in range(raw.shape[1]):
                compact[dst + j, c] = raw[src + j, c]


@njit(cache=True)
def _count_groups_numba(postings: np.ndarray) -> int:
    if postings.shape[0] == 0:
        return 0
    count = 1
    prev_theta = int(postings[0, POST_THETA])
    prev_rho = int(postings[0, POST_RHO])
    for i in range(1, postings.shape[0]):
        theta = int(postings[i, POST_THETA])
        rho = int(postings[i, POST_RHO])
        if theta != prev_theta or rho != prev_rho:
            count += 1
            prev_theta = theta
            prev_rho = rho
    return count


@njit(cache=True)
def _build_groups_from_sorted_postings_numba(
    postings: np.ndarray,
    group_theta: np.ndarray,
    group_rho: np.ndarray,
    group_posting_offsets: np.ndarray,
) -> None:
    if postings.shape[0] == 0:
        group_posting_offsets[0] = 0
        return
    group = 0
    group_posting_offsets[0] = 0
    current_theta = int(postings[0, POST_THETA])
    current_rho = int(postings[0, POST_RHO])
    group_theta[0] = current_theta
    group_rho[0] = current_rho
    for i in range(1, postings.shape[0]):
        theta = int(postings[i, POST_THETA])
        rho = int(postings[i, POST_RHO])
        if theta != current_theta or rho != current_rho:
            group += 1
            group_posting_offsets[group] = i
            current_theta = theta
            current_rho = rho
            group_theta[group] = current_theta
            group_rho[group] = current_rho
    group_posting_offsets[group + 1] = postings.shape[0]


@njit(cache=True)
def _fill_dense_group_lookup_numba(
    group_theta: np.ndarray,
    group_rho: np.ndarray,
    rho_min_bin: int,
    dense: np.ndarray,
) -> None:
    for g in range(group_theta.shape[0]):
        theta = int(group_theta[g])
        rho_idx = int(group_rho[g]) - rho_min_bin
        if theta >= 0 and theta < dense.shape[0] and rho_idx >= 0 and rho_idx < dense.shape[1]:
            dense[theta, rho_idx] = g


def _build_sparse_runs(
    group_theta: np.ndarray,
    group_rho: np.ndarray,
    theta_count: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if group_theta.shape[0] == 0:
        return (
            np.zeros((theta_count + 1,), dtype=np.int32),
            np.empty((0,), dtype=np.int32),
            np.empty((0,), dtype=np.int32),
            np.empty((0,), dtype=np.int32),
        )

    starts = []
    ends = []
    group_starts = []
    run_theta = []

    g = 0
    n = group_theta.shape[0]
    while g < n:
        theta = int(group_theta[g])
        rho_start = int(group_rho[g])
        rho_prev = rho_start
        group_start = g
        g += 1
        while g < n and int(group_theta[g]) == theta and int(group_rho[g]) == rho_prev + 1:
            rho_prev = int(group_rho[g])
            g += 1
        run_theta.append(theta)
        starts.append(rho_start)
        ends.append(rho_prev + 1)
        group_starts.append(group_start)

    theta_run_offsets = np.zeros((theta_count + 1,), dtype=np.int32)
    for th in run_theta:
        theta_run_offsets[th + 1] += 1
    np.cumsum(theta_run_offsets, dtype=np.int64, out=theta_run_offsets)

    return (
        theta_run_offsets,
        np.asarray(starts, dtype=np.int32),
        np.asarray(ends, dtype=np.int32),
        np.asarray(group_starts, dtype=np.int32),
    )


def _allocate_score_arrays(
    group_count: int,
    combined_capacity: int,
    minus_piece_capacity: int,
    plus_piece_capacity: int,
):
    return (
        np.zeros((group_count,), dtype=np.int32),   # 0 group_combined_start
        np.zeros((group_count,), dtype=np.int32),   # 1 group_combined_count
        np.empty((combined_capacity,), dtype=np.float32), # 2 combined_t0
        np.empty((combined_capacity,), dtype=np.float32), # 3 combined_t1
        np.zeros((combined_capacity,), dtype=np.int32),   # 4 combined_minus_piece_start
        np.zeros((combined_capacity,), dtype=np.int32),   # 5 combined_minus_piece_count
        np.zeros((combined_capacity,), dtype=np.int32),   # 6 combined_plus_piece_start
        np.zeros((combined_capacity,), dtype=np.int32),   # 7 combined_plus_piece_count
        np.empty((minus_piece_capacity,), dtype=np.float32), # 8 minus t0
        np.empty((minus_piece_capacity,), dtype=np.float32), # 9 minus t1
        np.empty((minus_piece_capacity,), dtype=np.float32), # 10 minus a
        np.empty((minus_piece_capacity,), dtype=np.float32), # 11 minus b
        np.empty((minus_piece_capacity,), dtype=np.float32), # 12 minus c
        np.empty((plus_piece_capacity,), dtype=np.float32),  # 13 plus t0
        np.empty((plus_piece_capacity,), dtype=np.float32),  # 14 plus t1
        np.empty((plus_piece_capacity,), dtype=np.float32),  # 15 plus a
        np.empty((plus_piece_capacity,), dtype=np.float32),  # 16 plus b
        np.empty((plus_piece_capacity,), dtype=np.float32),  # 17 plus c
    )


@njit(cache=True)
def _fill_score_arrays_numba(
    postings: np.ndarray,
    group_posting_offsets: np.ndarray,
    combined_offsets_cap: np.ndarray,
    minus_piece_offsets_cap: np.ndarray,
    plus_piece_offsets_cap: np.ndarray,
    alpha: float,
    min_length: float,
    max_length: float,
    zero_eps: float,
    scratch_starts: np.ndarray,
    scratch_ends: np.ndarray,
    scratch_qualities: np.ndarray,
    group_combined_start: np.ndarray,
    group_combined_count: np.ndarray,
    combined_t0: np.ndarray,
    combined_t1: np.ndarray,
    combined_minus_piece_start: np.ndarray,
    combined_minus_piece_count: np.ndarray,
    combined_plus_piece_start: np.ndarray,
    combined_plus_piece_count: np.ndarray,
    minus_piece_t0: np.ndarray,
    minus_piece_t1: np.ndarray,
    minus_piece_a: np.ndarray,
    minus_piece_b: np.ndarray,
    minus_piece_c: np.ndarray,
    plus_piece_t0: np.ndarray,
    plus_piece_t1: np.ndarray,
    plus_piece_a: np.ndarray,
    plus_piece_b: np.ndarray,
    plus_piece_c: np.ndarray,
    overflow: np.ndarray,
    needed_combined: np.ndarray,
    needed_minus: np.ndarray,
    needed_plus: np.ndarray,
) -> None:
    group_count = group_posting_offsets.shape[0] - 1
    for g in range(group_count):
        p0 = int(group_posting_offsets[g])
        p1 = int(group_posting_offsets[g + 1])
        k = p1 - p0
        if k <= 0:
            continue

        valid = 0
        for i in range(p0, p1):
            t0 = postings[i, POST_T0]
            t1 = postings[i, POST_T1]
            q = postings[i, POST_QUALITY]
            if t1 > t0 and q > 0.0:
                scratch_starts[valid] = t0
                scratch_ends[valid] = t1
                scratch_qualities[valid] = q
                valid += 1
        if valid <= 0:
            continue

        combined, _minus_intervals, _plus_intervals, minus_pieces, plus_pieces = (
            _compute_interval_area_quadratic_pieces_numba(
                scratch_starts[:valid],
                scratch_ends[:valid],
                scratch_qualities[:valid],
                alpha,
                min_length,
                max_length,
                zero_eps,
            )
        )

        c_count = combined.shape[0]
        needed_combined[g] = c_count
        needed_minus[g] = minus_pieces.shape[0]
        needed_plus[g] = plus_pieces.shape[0]

        c_start = int(combined_offsets_cap[g])
        c_limit = int(combined_offsets_cap[g + 1])
        m_start_base = int(minus_piece_offsets_cap[g])
        m_limit = int(minus_piece_offsets_cap[g + 1])
        p_start_base = int(plus_piece_offsets_cap[g])
        p_limit = int(plus_piece_offsets_cap[g + 1])

        if c_start + c_count > c_limit:
            overflow[0] = 1
            continue

        group_combined_start[g] = c_start
        group_combined_count[g] = c_count

        minus_write = m_start_base
        plus_write = p_start_base
        minus_scan = 0
        plus_scan = 0

        for ci in range(c_count):
            global_ci = c_start + ci
            ct0 = combined[ci, 0]
            ct1 = combined[ci, 1]
            combined_t0[global_ci] = np.float32(ct0)
            combined_t1[global_ci] = np.float32(ct1)

            combined_minus_piece_start[global_ci] = minus_write
            while minus_scan < minus_pieces.shape[0] and minus_pieces[minus_scan, 1] <= ct0 + zero_eps:
                minus_scan += 1
            temp_scan = minus_scan
            while temp_scan < minus_pieces.shape[0]:
                pt0 = minus_pieces[temp_scan, 0]
                pt1 = minus_pieces[temp_scan, 1]
                if pt0 >= ct1 - zero_eps:
                    break
                if pt1 > ct0 + zero_eps and pt0 < ct1 - zero_eps:
                    if minus_write >= m_limit:
                        overflow[0] = 1
                        break
                    # Clip to combined interval. Usually already inside it.
                    if pt0 < ct0:
                        pt0 = ct0
                    if pt1 > ct1:
                        pt1 = ct1
                    minus_piece_t0[minus_write] = np.float32(pt0)
                    minus_piece_t1[minus_write] = np.float32(pt1)
                    minus_piece_a[minus_write] = np.float32(minus_pieces[temp_scan, 2])
                    minus_piece_b[minus_write] = np.float32(minus_pieces[temp_scan, 3])
                    minus_piece_c[minus_write] = np.float32(minus_pieces[temp_scan, 4])
                    minus_write += 1
                temp_scan += 1
            combined_minus_piece_count[global_ci] = minus_write - combined_minus_piece_start[global_ci]

            combined_plus_piece_start[global_ci] = plus_write
            while plus_scan < plus_pieces.shape[0] and plus_pieces[plus_scan, 1] <= ct0 + zero_eps:
                plus_scan += 1
            temp_scan = plus_scan
            while temp_scan < plus_pieces.shape[0]:
                pt0 = plus_pieces[temp_scan, 0]
                pt1 = plus_pieces[temp_scan, 1]
                if pt0 >= ct1 - zero_eps:
                    break
                if pt1 > ct0 + zero_eps and pt0 < ct1 - zero_eps:
                    if plus_write >= p_limit:
                        overflow[0] = 1
                        break
                    if pt0 < ct0:
                        pt0 = ct0
                    if pt1 > ct1:
                        pt1 = ct1
                    plus_piece_t0[plus_write] = np.float32(pt0)
                    plus_piece_t1[plus_write] = np.float32(pt1)
                    plus_piece_a[plus_write] = np.float32(plus_pieces[temp_scan, 2])
                    plus_piece_b[plus_write] = np.float32(plus_pieces[temp_scan, 3])
                    plus_piece_c[plus_write] = np.float32(plus_pieces[temp_scan, 4])
                    plus_write += 1
                temp_scan += 1
            combined_plus_piece_count[global_ci] = plus_write - combined_plus_piece_start[global_ci]

        needed_minus[g] = minus_write - m_start_base
        needed_plus[g] = plus_write - p_start_base


def _compact_score_arrays(score_arrays, group_count: int):
    (
        group_combined_start,
        group_combined_count,
        combined_t0,
        combined_t1,
        combined_minus_piece_start,
        combined_minus_piece_count,
        combined_plus_piece_start,
        combined_plus_piece_count,
        minus_piece_t0,
        minus_piece_t1,
        minus_piece_a,
        minus_piece_b,
        minus_piece_c,
        plus_piece_t0,
        plus_piece_t1,
        plus_piece_a,
        plus_piece_b,
        plus_piece_c,
    ) = score_arrays

    new_group_count = group_combined_count.copy()

    combined_total = int(group_combined_count.sum())
    new_group_start = np.empty((group_count,), dtype=np.int32)
    new_combined_t0 = np.empty((combined_total,), dtype=np.float32)
    new_combined_t1 = np.empty((combined_total,), dtype=np.float32)
    new_combined_minus_start = np.zeros((combined_total,), dtype=np.int32)
    new_combined_minus_count = np.zeros((combined_total,), dtype=np.int32)
    new_combined_plus_start = np.zeros((combined_total,), dtype=np.int32)
    new_combined_plus_count = np.zeros((combined_total,), dtype=np.int32)

    minus_total, plus_total = _compact_piece_totals_numba(
        group_combined_start,
        group_combined_count,
        combined_minus_piece_count,
        combined_plus_piece_count,
    )

    new_minus_t0 = np.empty((minus_total,), dtype=np.float32)
    new_minus_t1 = np.empty((minus_total,), dtype=np.float32)
    new_minus_a = np.empty((minus_total,), dtype=np.float32)
    new_minus_b = np.empty((minus_total,), dtype=np.float32)
    new_minus_c = np.empty((minus_total,), dtype=np.float32)

    new_plus_t0 = np.empty((plus_total,), dtype=np.float32)
    new_plus_t1 = np.empty((plus_total,), dtype=np.float32)
    new_plus_a = np.empty((plus_total,), dtype=np.float32)
    new_plus_b = np.empty((plus_total,), dtype=np.float32)
    new_plus_c = np.empty((plus_total,), dtype=np.float32)

    _compact_score_arrays_numba(
        group_combined_start,
        group_combined_count,
        combined_t0,
        combined_t1,
        combined_minus_piece_start,
        combined_minus_piece_count,
        combined_plus_piece_start,
        combined_plus_piece_count,
        minus_piece_t0,
        minus_piece_t1,
        minus_piece_a,
        minus_piece_b,
        minus_piece_c,
        plus_piece_t0,
        plus_piece_t1,
        plus_piece_a,
        plus_piece_b,
        plus_piece_c,
        new_group_start,
        new_combined_t0,
        new_combined_t1,
        new_combined_minus_start,
        new_combined_minus_count,
        new_combined_plus_start,
        new_combined_plus_count,
        new_minus_t0,
        new_minus_t1,
        new_minus_a,
        new_minus_b,
        new_minus_c,
        new_plus_t0,
        new_plus_t1,
        new_plus_a,
        new_plus_b,
        new_plus_c,
    )

    return (
        new_group_start,
        new_group_count,
        new_combined_t0,
        new_combined_t1,
        new_combined_minus_start,
        new_combined_minus_count,
        new_combined_plus_start,
        new_combined_plus_count,
        new_minus_t0,
        new_minus_t1,
        new_minus_a,
        new_minus_b,
        new_minus_c,
        new_plus_t0,
        new_plus_t1,
        new_plus_a,
        new_plus_b,
        new_plus_c,
    )


@njit(cache=True)
def _compact_piece_totals_numba(
    group_combined_start: np.ndarray,
    group_combined_count: np.ndarray,
    combined_minus_piece_count: np.ndarray,
    combined_plus_piece_count: np.ndarray,
) -> tuple[int, int]:
    minus_total = 0
    plus_total = 0
    for g in range(group_combined_count.shape[0]):
        start = int(group_combined_start[g])
        count = int(group_combined_count[g])
        for j in range(count):
            old_ci = start + j
            minus_total += int(combined_minus_piece_count[old_ci])
            plus_total += int(combined_plus_piece_count[old_ci])
    return minus_total, plus_total


@njit(cache=True)
def _compact_score_arrays_numba(
    group_combined_start: np.ndarray,
    group_combined_count: np.ndarray,
    combined_t0: np.ndarray,
    combined_t1: np.ndarray,
    combined_minus_piece_start: np.ndarray,
    combined_minus_piece_count: np.ndarray,
    combined_plus_piece_start: np.ndarray,
    combined_plus_piece_count: np.ndarray,
    minus_piece_t0: np.ndarray,
    minus_piece_t1: np.ndarray,
    minus_piece_a: np.ndarray,
    minus_piece_b: np.ndarray,
    minus_piece_c: np.ndarray,
    plus_piece_t0: np.ndarray,
    plus_piece_t1: np.ndarray,
    plus_piece_a: np.ndarray,
    plus_piece_b: np.ndarray,
    plus_piece_c: np.ndarray,
    new_group_start: np.ndarray,
    new_combined_t0: np.ndarray,
    new_combined_t1: np.ndarray,
    new_combined_minus_start: np.ndarray,
    new_combined_minus_count: np.ndarray,
    new_combined_plus_start: np.ndarray,
    new_combined_plus_count: np.ndarray,
    new_minus_t0: np.ndarray,
    new_minus_t1: np.ndarray,
    new_minus_a: np.ndarray,
    new_minus_b: np.ndarray,
    new_minus_c: np.ndarray,
    new_plus_t0: np.ndarray,
    new_plus_t1: np.ndarray,
    new_plus_a: np.ndarray,
    new_plus_b: np.ndarray,
    new_plus_c: np.ndarray,
) -> None:
    combined_write = 0
    minus_write = 0
    plus_write = 0
    for g in range(group_combined_count.shape[0]):
        old_combined_start = int(group_combined_start[g])
        combined_count = int(group_combined_count[g])
        new_group_start[g] = combined_write
        for j in range(combined_count):
            old_ci = old_combined_start + j
            new_ci = combined_write
            new_combined_t0[new_ci] = combined_t0[old_ci]
            new_combined_t1[new_ci] = combined_t1[old_ci]

            old_minus_start = int(combined_minus_piece_start[old_ci])
            minus_count = int(combined_minus_piece_count[old_ci])
            new_combined_minus_start[new_ci] = minus_write
            new_combined_minus_count[new_ci] = minus_count
            for k in range(minus_count):
                old = old_minus_start + k
                new_minus_t0[minus_write] = minus_piece_t0[old]
                new_minus_t1[minus_write] = minus_piece_t1[old]
                new_minus_a[minus_write] = minus_piece_a[old]
                new_minus_b[minus_write] = minus_piece_b[old]
                new_minus_c[minus_write] = minus_piece_c[old]
                minus_write += 1

            old_plus_start = int(combined_plus_piece_start[old_ci])
            plus_count = int(combined_plus_piece_count[old_ci])
            new_combined_plus_start[new_ci] = plus_write
            new_combined_plus_count[new_ci] = plus_count
            for k in range(plus_count):
                old = old_plus_start + k
                new_plus_t0[plus_write] = plus_piece_t0[old]
                new_plus_t1[plus_write] = plus_piece_t1[old]
                new_plus_a[plus_write] = plus_piece_a[old]
                new_plus_b[plus_write] = plus_piece_b[old]
                new_plus_c[plus_write] = plus_piece_c[old]
                plus_write += 1

            combined_write += 1


def _empty_index(theta_count: int, rho_bin_size: float, build_dense_lookup: bool) -> ThetaRhoScoreIndex:
    dense = np.full((theta_count, 0), -1, dtype=np.int32) if build_dense_lookup else None
    return ThetaRhoScoreIndex(
        theta_count=theta_count,
        rho_bin_size=float(rho_bin_size),
        rho_min_bin=0,
        rho_span=0,
        group_id_by_theta_rho=dense,
        theta_run_offsets=np.zeros((theta_count + 1,), dtype=np.int32),
        run_rho_start=np.empty((0,), dtype=np.int32),
        run_rho_end=np.empty((0,), dtype=np.int32),
        run_group_start=np.empty((0,), dtype=np.int32),
        group_theta_bin=np.empty((0,), dtype=np.int16),
        group_rho_bin=np.empty((0,), dtype=np.int32),
        group_combined_start=np.empty((0,), dtype=np.int32),
        group_combined_count=np.empty((0,), dtype=np.int32),
        combined_t0=np.empty((0,), dtype=np.float32),
        combined_t1=np.empty((0,), dtype=np.float32),
        combined_minus_piece_start=np.empty((0,), dtype=np.int32),
        combined_minus_piece_count=np.empty((0,), dtype=np.int32),
        combined_plus_piece_start=np.empty((0,), dtype=np.int32),
        combined_plus_piece_count=np.empty((0,), dtype=np.int32),
        minus_piece_t0=np.empty((0,), dtype=np.float32),
        minus_piece_t1=np.empty((0,), dtype=np.float32),
        minus_piece_a=np.empty((0,), dtype=np.float32),
        minus_piece_b=np.empty((0,), dtype=np.float32),
        minus_piece_c=np.empty((0,), dtype=np.float32),
        plus_piece_t0=np.empty((0,), dtype=np.float32),
        plus_piece_t1=np.empty((0,), dtype=np.float32),
        plus_piece_a=np.empty((0,), dtype=np.float32),
        plus_piece_b=np.empty((0,), dtype=np.float32),
        plus_piece_c=np.empty((0,), dtype=np.float32),
        folded_segment_count=0,
        posting_count=0,
        group_count=0,
    )


@njit(cache=True)
def evaluate_piece_score(t: float, a: float, b: float, c: float) -> float:
    return a * t * t + b * t + c


def dense_group_lookup(index: ThetaRhoScoreIndex, theta_bin: int, rho_bin: int) -> int:
    """Python convenience helper for the corner stage."""
    dense = index.group_id_by_theta_rho
    if dense is None:
        raise ValueError("dense lookup was not built")
    rho_idx = rho_bin - index.rho_min_bin
    if theta_bin < 0 or theta_bin >= index.theta_count:
        return -1
    if rho_idx < 0 or rho_idx >= index.rho_span:
        return -1
    return int(dense[theta_bin, rho_idx])
