from __future__ import annotations

from dataclasses import dataclass
import time

from loguru import logger
import numpy as np
from numba import get_num_threads

from .lut import _build_distance_weight_lut, _lut_step
from .theta_bins import (
    _accepted_output_candidates_to_theta_record_arrays,
    _theta_record_arrays_to_xyxy_segments,
    _theta_bins_to_xyxy_segments,
)
from .theta_nms import _theta_nms_output_candidates
from .voting import (
    _apply_rho_nms_output_candidates,
    _bucket_edge_pixels_by_theta,
    _count_theta_rho_weighted_hits,
    _fill_theta_weighted_scratch,
    _find_t_local_maxima_candidates,
)

__all__ = [
    "HoughSegmentDetector",
    "HoughSegmentDetectorConfig",
]


@dataclass(frozen=True)
class HoughSegmentDetectorConfig:
    """Parameters for the oriented weighted Hough segment detector.

    The detector expects edge pixels with an already-computed orientation angle
    in radians, in [0, pi), and a non-negative magnitude/weight image. Each edge
    pixel votes into nearby theta bins within ``delta_theta`` and nearby rho bins
    within ``rho_epsilon`` using a smooth distance-weighted LUT.

    ``theta_lut_max_error`` and ``rho_lut_max_error`` control only the
    discretization error of that weight lookup table. They are not geometric
    detection tolerances and do not change which theta/rho bins are visited
    except through the lookup sampling precision. Smaller values subdivide a
    theta or rho bin more finely before reading the LUT, so the approximate
    weight is closer to the exact distance weight. Larger values reduce LUT
    resolution and memory/cache pressure, but make weights more quantized.

    If a max-error value is ``None``, the LUT uses 8 sub-bins per detector bin.
    For example, with ``rho_bin_size=1`` and ``rho_lut_max_error=0.25``, rho
    distances are quantized to 0.25 px steps in the weight LUT. With
    ``theta_bin_count=180`` and ``theta_lut_max_error=np.deg2rad(0.25)``, theta
    distances are quantized to at most 0.25 degrees for weight lookup.

    ``HoughSegmentDetector.detect`` returns SoA segment arrays:
    ``theta_offsets, rho_bins, t0, t1, quality``. Each theta slice
    ``[theta_offsets[i]:theta_offsets[i+1]]`` is sorted by rho and t0. Theta is
    on the detector period, usually 2*pi when signed gradients are enabled. Rho
    uses signed bin ids, so ``rho = rho_bin_id * rho_bin_size``. ``quality`` is
    the average fill along the segment, normalized by ``t1 - t0``. Detector
    ``score`` is separate and used internally for thresholding and NMS.

    ``max_hit_gap`` is an absolute t-space cap used while growing a candidate
    window. After a window is selected, ``max_hit_gap_ratio`` refines it by
    requiring every internal hit gap to be at most
    ``max(min_hit_gap, max_hit_gap_ratio * segment_length)``. This keeps the
    ratio rule based on the final segment length instead of the direction from
    which the window was grown.
    """

    theta_bin_size: float = np.deg2rad(1.0)
    signed_gradients: bool = True
    delta_theta: float = np.deg2rad(30.0)
    rho_bin_size: float = 1.0
    rho_epsilon: float = 2.5
    t_bin_size: float = 1.0
    # min_segment_length: float = 3.0
    min_segment_length: float = 15.0
    max_segment_length: float = 500.0
    max_hit_gap: float = 7.0
    max_hit_gap_ratio: float = 0.3
    # Threshold for the internal detector score used by candidate selection and NMS.
    score_threshold: float = 5.0
    rho_nms_radius_bins: int = 2
    rho_nms_overlap_ratio: float = 0.5
    theta_nms_radius_bins: int = 15
    theta_nms_endpoint_distance: float = 4.0
    theta_nms_overlap_ratio: float = 0.5
    max_output_candidates_per_theta: int = 1000
    theta_lut_max_error: float | None = None
    rho_lut_max_error: float | None = 0.1
    # Which candidate-window score to use in _find_t_local_maxima_candidates:
    #   "density"  (default) - fill_sum / sqrt(length), the upstream formula.
    #   "contrast" - fill_sum / (local_background + eps); local_background is
    #                the same fill_sum sampled a few rho bins off the line
    #                (same theta, same t-range). Roughly illumination-
    #                invariant, but a single bright pixel over an empty
    #                background can score arbitrarily high.
    #   "combined" - density * contrast, requiring both absolute evidence and
    #                local standout.
    score_mode: str = "density"

    def __post_init__(self) -> None:
        if self.score_mode not in ("density", "contrast", "combined"):
            raise ValueError(
                "score_mode must be 'density', 'contrast', or 'combined'")
        if self.theta_bin_size <= 0.0:
            raise ValueError("theta_bin_size must be positive")
        if self.delta_theta <= 0.0:
            raise ValueError("delta_theta must be positive")
        if self.rho_epsilon <= 0.0:
            raise ValueError("rho_epsilon must be positive")
        if self.rho_bin_size <= 0.0:
            raise ValueError("rho_bin_size must be positive")
        if self.t_bin_size <= 0.0:
            raise ValueError("t_bin_size must be positive")
        if self.min_segment_length < 0.0:
            raise ValueError("min_segment_length must be non-negative")
        if self.max_segment_length < 0.0:
            raise ValueError("max_segment_length must be non-negative")
        if self.min_segment_length > self.max_segment_length:
            raise ValueError(
                "min_segment_length must not exceed max_segment_length")
        if self.max_hit_gap < 0.0:
            raise ValueError("max_hit_gap must be non-negative")
        if self.max_hit_gap_ratio < 0.0:
            raise ValueError("max_hit_gap_ratio must be non-negative")
        if self.score_threshold < 0.0:
            raise ValueError("score_threshold must be non-negative")
        if self.rho_nms_radius_bins < 0:
            raise ValueError("rho_nms_radius_bins must be non-negative")
        if not 0.0 <= self.rho_nms_overlap_ratio <= 1.0:
            raise ValueError("rho_nms_overlap_ratio must be in [0, 1]")
        if self.theta_nms_radius_bins < 0:
            raise ValueError("theta_nms_radius_bins must be non-negative")
        if self.theta_nms_endpoint_distance < 0.0:
            raise ValueError(
                "theta_nms_endpoint_distance must be non-negative")
        if not 0.0 <= self.theta_nms_overlap_ratio <= 1.0:
            raise ValueError("theta_nms_overlap_ratio must be in [0, 1]")
        if self.max_output_candidates_per_theta <= 0:
            raise ValueError(
                "max_output_candidates_per_theta must be positive")
        if self.theta_lut_max_error is not None and self.theta_lut_max_error <= 0.0:
            raise ValueError("theta_lut_max_error must be positive")
        if self.rho_lut_max_error is not None and self.rho_lut_max_error <= 0.0:
            raise ValueError("rho_lut_max_error must be positive")


class HoughSegmentDetector:
    """Reusable detector with precomputed theta grids and distance-weight LUTs."""

    def __init__(self, config: HoughSegmentDetectorConfig | None = None) -> None:
        self.config = config or HoughSegmentDetectorConfig()
        cfg = self.config

        self.theta_period = 2.0 * np.pi if cfg.signed_gradients else np.pi

        self.theta_bin_count = int(
            np.ceil(self.theta_period / float(cfg.theta_bin_size)))

        self.theta_values = np.linspace(
            0.0,
            self.theta_period,
            self.theta_bin_count,
            endpoint=False,
            dtype=np.float64,
        )
        self.cos_theta = np.cos(self.theta_values).astype(np.float64)
        self.sin_theta = np.sin(self.theta_values).astype(np.float64)
        self.theta_lut_step = _lut_step(
            cfg.theta_bin_size,
            cfg.theta_lut_max_error,
            default_subbins_per_bin=8,
        )
        self.rho_lut_step = _lut_step(
            cfg.rho_bin_size,
            cfg.rho_lut_max_error,
            default_subbins_per_bin=8,
        )
        self.theta_rho_weight_lut = _build_distance_weight_lut(
            float(cfg.delta_theta),
            float(cfg.rho_epsilon),
            self.theta_lut_step,
            self.rho_lut_step,
        )

    def detect(
        self,
        edge_mask: np.ndarray,
        angles: np.ndarray,
        magnitude: np.ndarray,
        *,
        polarity_aware: bool | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Detect weighted line segments.

        Args:
            edge_mask: 2D mask where non-zero pixels vote.
            angles: 2D float array of per-pixel orientations in [0, pi). Use
                -1 for invalid/unknown orientations.
            magnitude: 2D float array of per-pixel vote weights.
            polarity_aware: Deprecated. The detector now always returns records
                on its native theta period. Folding is handled by consumers such
                as the hough-based polygon detector.

        Returns:
            ``theta_offsets, rho_bins, t0, t1, quality``.
        """
        theta_offsets, rho_bins, t0_values, t1_values, quality_values = _detect_oriented_weighted_hough(
            edge_mask,
            angles,
            magnitude,
            self.config,
            self.theta_values,
            self.cos_theta,
            self.sin_theta,
            self.config.theta_bin_size,
            self.theta_period,
            self.theta_bin_count,
            self.theta_lut_step,
            self.rho_lut_step,
            self.theta_rho_weight_lut,
        )
        _sort_theta_record_slices(
            theta_offsets,
            rho_bins,
            t0_values,
            t1_values,
            quality_values,
        )
        return theta_offsets, rho_bins, t0_values, t1_values, quality_values

    def theta_records_to_xyxy_segments(
        self,
        theta_offsets: np.ndarray,
        rho_bins: np.ndarray,
        t0_values: np.ndarray,
        t1_values: np.ndarray,
        quality_values: np.ndarray,
        theta_bin_size: float | None = None,
        rho_bin_size: float | None = None,
    ) -> np.ndarray:
        """Convert theta-sliced SoA records to xyxy rows with quality."""
        offsets = np.asarray(theta_offsets, dtype=np.int64)
        rho_bins_arr = np.asarray(rho_bins, dtype=np.int32)
        t0_arr = np.asarray(t0_values, dtype=np.float32)
        t1_arr = np.asarray(t1_values, dtype=np.float32)
        quality_arr = np.asarray(quality_values, dtype=np.float32)
        if offsets.ndim != 1 or offsets.shape[0] < 1:
            raise ValueError("theta_offsets must be a 1D offset array")
        return _theta_record_arrays_to_xyxy_segments(
            offsets,
            rho_bins_arr,
            t0_arr,
            t1_arr,
            quality_arr,
            float(theta_bin_size or self.config.theta_bin_size),
            float(rho_bin_size or self.config.rho_bin_size),
        )

    def theta_bins_to_xyxy_segments(
        self,
        theta_bins: np.ndarray,
        theta_bin_counts: np.ndarray,
        theta_bin_size: float | None = None,
    ) -> np.ndarray:
        """Compact theta-binned [rho, t1, t2, ...] segments to [x1, y1, x2, y2]."""
        theta_bins_arr = np.asarray(theta_bins, dtype=np.float64)
        theta_bin_counts_arr = np.asarray(theta_bin_counts, dtype=np.int64)
        if theta_bins_arr.ndim != 3 or theta_bins_arr.shape[2] < 3:
            raise ValueError(
                f"theta_bins must have shape (B,M,>=3), got {theta_bins_arr.shape}"
            )
        if theta_bin_counts_arr.ndim != 1 or theta_bin_counts_arr.shape[0] != theta_bins_arr.shape[0]:
            raise ValueError(
                "theta_bin_counts must be a 1D array with one count per theta bin"
            )
        if np.any(theta_bin_counts_arr < 0) or np.any(theta_bin_counts_arr > theta_bins_arr.shape[1]):
            raise ValueError(
                "theta_bin_counts values must be within theta_bins capacity")

        if theta_bin_size is None:
            if theta_bins_arr.shape[0] != self.theta_values.shape[0]:
                raise ValueError(
                    "theta_bin_size is required when theta_bins were not produced by this detector"
                )
            theta_values = self.theta_values
        else:
            if theta_bin_size <= 0.0:
                raise ValueError("theta_bin_size must be positive")
            theta_values = np.arange(
                theta_bins_arr.shape[0], dtype=np.float64) * float(theta_bin_size)

        return _theta_bins_to_xyxy_segments(
            theta_bins_arr,
            theta_bin_counts_arr,
            theta_values,
        )


def _detect_oriented_weighted_hough(
    edge_mask: np.ndarray,
    angles: np.ndarray,
    magnitude: np.ndarray,
    config: HoughSegmentDetectorConfig,
    theta_values: np.ndarray,
    cos_theta: np.ndarray,
    sin_theta: np.ndarray,
    theta_bin_size: float,
    theta_period: float,
    theta_bin_count: int,
    theta_lut_step: float,
    rho_lut_step: float,
    theta_rho_weight_lut: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    edge = np.ascontiguousarray(edge_mask, dtype=np.uint8)
    angle_arr = np.ascontiguousarray(angles, dtype=np.float32)
    magnitude_arr = np.ascontiguousarray(magnitude, dtype=np.float32)

    thread_count = get_num_threads()
    logger.debug(f"Num threads: {thread_count}")

    if edge.ndim != 2:
        raise ValueError("edge_mask must be a 2D array")
    if angle_arr.shape != edge.shape or magnitude_arr.shape != edge.shape:
        raise ValueError(
            "angles and magnitude must have the same shape as edge_mask")

    setup_start = time.perf_counter()
    h, w = edge.shape
    rho_abs_max = float(
        np.hypot(max(0, w - 1), max(0, h - 1)) + config.rho_epsilon)
    rho_min = (
        np.floor(-rho_abs_max / float(config.rho_bin_size))
        * float(config.rho_bin_size)
    )
    rho_max = (
        np.ceil(rho_abs_max / float(config.rho_bin_size))
        * float(config.rho_bin_size)
    )
    rho_bin_count = int(
        np.round((rho_max - rho_min) / float(config.rho_bin_size))) + 1
    rho_bin_count = max(1, rho_bin_count)
    t_abs_max = float(
        np.hypot(max(0, w - 1), max(0, h - 1)) + config.t_bin_size)
    t_min = (
        np.floor(-t_abs_max / float(config.t_bin_size))
        * float(config.t_bin_size)
    )
    t_max = (
        np.ceil(t_abs_max / float(config.t_bin_size))
        * float(config.t_bin_size)
    )
    t_bin_count = int(
        np.round((t_max - t_min) / float(config.t_bin_size))) + 1
    t_bin_count = max(1, t_bin_count)
    logger.debug(
        f"{(time.perf_counter() - setup_start) * 1000.0:.2f} ms for theta-weighted setup"
    )

    bucket_start = time.perf_counter()
    theta_pixel_offsets, theta_pixel_indices = _bucket_edge_pixels_by_theta(
        edge,
        magnitude_arr,
        angle_arr,
        theta_bin_size,
        theta_bin_count,
        theta_period
    )
    logger.debug(
        f"{(time.perf_counter() - bucket_start) * 1000.0:.2f} ms for theta pixel bucketing"
    )

    count_start = time.perf_counter()
    theta_rho_hit_counts = _count_theta_rho_weighted_hits(
        theta_pixel_offsets,
        theta_pixel_indices,
        magnitude_arr,
        angle_arr,
        cos_theta,
        sin_theta,
        theta_values,
        theta_period,
        rho_min,
        float(config.rho_bin_size),
        rho_bin_count,
        theta_bin_size,
        float(config.delta_theta),
        float(config.rho_epsilon),
        theta_lut_step,
        rho_lut_step,
        theta_rho_weight_lut,
    )
    theta_rho_offsets = np.zeros(
        (theta_bin_count, rho_bin_count + 1), dtype=np.int64)
    theta_rho_offsets[:, 1:] = np.cumsum(theta_rho_hit_counts, axis=1)
    max_theta_hits = int(np.max(theta_rho_offsets[:, -1])
                         ) if theta_rho_offsets.size > 0 else 0
    logger.debug(
        f"{(time.perf_counter() - count_start) * 1000.0:.2f} ms for theta-rho hit counting; "
        f"shape={theta_rho_hit_counts.shape}; max_theta_hits={max_theta_hits}"
    )

    allocation_start = time.perf_counter()

    scratch_t_bins = np.empty(
        (theta_bin_count, max_theta_hits), dtype=np.int32)
    scratch_weight = np.empty(
        (theta_bin_count, max_theta_hits),
        dtype=np.float32,
    )
    scratch_t_bin_weights = np.zeros(
        (thread_count, t_bin_count),
        dtype=np.float32,
    )
    scratch_touched_t_bins = np.empty(
        (thread_count, max_theta_hits),
        dtype=np.int32,
    )
    scratch_rho_counts = np.zeros(
        (thread_count, rho_bin_count),
        dtype=np.int64,
    )
    candidate_t_start = np.empty(
        (theta_bin_count, max_theta_hits), dtype=np.float32)
    candidate_t_end = np.empty(
        (theta_bin_count, max_theta_hits), dtype=np.float32)
    candidate_score = np.empty(
        (theta_bin_count, max_theta_hits), dtype=np.float32)
    candidate_quality = np.empty(
        (theta_bin_count, max_theta_hits), dtype=np.float32)
    candidate_rho_indices = np.empty(
        (theta_bin_count, max_theta_hits),
        dtype=np.int32,
    )
    output_capacity = int(theta_bin_count) * \
        int(config.max_output_candidates_per_theta)
    output_t_start = np.empty(output_capacity, dtype=np.float32)
    output_t_end = np.empty(output_capacity, dtype=np.float32)
    output_score = np.empty(output_capacity, dtype=np.float32)
    output_quality = np.empty(output_capacity, dtype=np.float32)
    output_theta_indices = np.empty(output_capacity, dtype=np.int32)
    output_rho_indices = np.empty(output_capacity, dtype=np.int32)
    theta_nms_accepted_mask = np.zeros(output_capacity, dtype=np.bool_)
    scratch_counts_by_theta = np.zeros(
        theta_bin_count, dtype=np.int64)
    candidate_counts_by_theta = np.zeros(
        theta_bin_count, dtype=np.int64)
    output_counts_by_theta = np.zeros(
        theta_bin_count, dtype=np.int64)
    logger.debug(
        f"{(time.perf_counter() - allocation_start) * 1000.0:.2f} ms for theta-weighted scratch allocation"
    )
    if max_theta_hits > 0:
        scratch_fill_start = time.perf_counter()
        _fill_theta_weighted_scratch(
            theta_pixel_offsets,
            theta_pixel_indices,
            magnitude_arr,
            angle_arr,
            cos_theta,
            sin_theta,
            theta_values,
            rho_min,
            float(config.rho_bin_size),
            rho_bin_count,
            theta_rho_offsets,
            t_min,
            float(config.t_bin_size),
            t_bin_count,
            theta_bin_size,
            theta_period,
            float(config.delta_theta),
            float(config.rho_epsilon),
            theta_lut_step,
            rho_lut_step,
            theta_rho_weight_lut,
            scratch_t_bins,
            scratch_weight,
            scratch_rho_counts,
            scratch_counts_by_theta,
        )
        logger.debug(
            f"{(time.perf_counter() - scratch_fill_start) * 1000.0:.2f} ms for theta-rho scratch fill"
        )

        t_maxima_start = time.perf_counter()
        _SCORE_MODE_CODES = {"density": 0, "contrast": 1, "combined": 2}
        # How many rho bins away (on each side) score_mode="contrast"/"combined"
        # samples as "background" — computed from rho_epsilon/rho_bin_size
        # (rather than a fixed bin count) so it always lands outside the
        # candidate's own vote-spreading radius (rho_epsilon), regardless of
        # how those are tuned. The 1.5x margin is a small buffer past the
        # spreading radius itself.
        contrast_rho_offset_bins = max(
            1, int(np.ceil((1.5 * config.rho_epsilon) / config.rho_bin_size)))
        _find_t_local_maxima_candidates(
            theta_rho_offsets,
            rho_bin_count,
            t_min,
            float(config.t_bin_size),
            scratch_t_bins,
            scratch_weight,
            scratch_t_bin_weights,
            scratch_touched_t_bins,
            candidate_t_start,
            candidate_t_end,
            candidate_score,
            candidate_quality,
            candidate_rho_indices,
            candidate_counts_by_theta,
            float(config.min_segment_length),
            float(config.max_segment_length),
            float(config.max_hit_gap),
            float(config.max_hit_gap_ratio),
            float(config.score_threshold),
            _SCORE_MODE_CODES[config.score_mode],
            contrast_rho_offset_bins,
        )
        logger.debug(
            f"{(time.perf_counter() - t_maxima_start) * 1000.0:.2f} ms for t-bin scoring and local maxima"
        )

        rho_nms_start = time.perf_counter()
        _apply_rho_nms_output_candidates(
            candidate_t_start,
            candidate_t_end,
            candidate_score,
            candidate_quality,
            candidate_rho_indices,
            candidate_counts_by_theta,
            output_t_start,
            output_t_end,
            output_score,
            output_quality,
            output_theta_indices,
            output_rho_indices,
            output_counts_by_theta,
            int(config.rho_nms_radius_bins),
            float(config.rho_nms_overlap_ratio),
            int(config.max_output_candidates_per_theta),
        )
        logger.debug(
            f"{(time.perf_counter() - rho_nms_start) * 1000.0:.2f} ms for rho NMS output compaction"
        )

    theta_nms_start = time.perf_counter()
    _theta_nms_output_candidates(
        output_t_start,
        output_t_end,
        output_score,
        output_rho_indices,
        output_counts_by_theta,
        theta_values,
        cos_theta,
        sin_theta,
        rho_min,
        float(config.rho_bin_size),
        int(config.max_output_candidates_per_theta),
        int(config.theta_nms_radius_bins),
        float(config.theta_nms_endpoint_distance),
        float(config.theta_nms_overlap_ratio),
        theta_nms_accepted_mask,
    )
    theta_nms_accepted_count = int(np.count_nonzero(theta_nms_accepted_mask))
    logger.debug(
        f"{(time.perf_counter() - theta_nms_start) * 1000.0:.2f} ms for theta-weighted theta NMS"
    )

    segment_start = time.perf_counter()
    rho_min_bin = int(np.round(rho_min / float(config.rho_bin_size)))
    theta_offsets, rho_bins, t0_values, t1_values, quality_values = (
        _accepted_output_candidates_to_theta_record_arrays(
            output_t_start,
            output_t_end,
            output_quality,
            output_rho_indices,
            output_counts_by_theta,
            theta_nms_accepted_mask,
            rho_min_bin,
            int(config.max_output_candidates_per_theta),
        )
    )
    logger.debug(
        f"{(time.perf_counter() - segment_start) * 1000.0:.2f} ms for accepted theta-bin compaction"
    )
    logger.debug(f"Detected segments: {theta_nms_accepted_count}")
    return theta_offsets, rho_bins, t0_values, t1_values, quality_values


def _sort_theta_record_slices(
    theta_offsets: np.ndarray,
    rho_bins: np.ndarray,
    t0_values: np.ndarray,
    t1_values: np.ndarray,
    quality_values: np.ndarray,
) -> None:
    for theta_idx in range(theta_offsets.shape[0] - 1):
        start = int(theta_offsets[theta_idx])
        end = int(theta_offsets[theta_idx + 1])
        if end - start <= 1:
            continue
        order = np.lexsort((t0_values[start:end], rho_bins[start:end]))
        rho_bins[start:end] = rho_bins[start:end][order]
        t0_values[start:end] = t0_values[start:end][order]
        t1_values[start:end] = t1_values[start:end][order]
        quality_values[start:end] = quality_values[start:end][order]
