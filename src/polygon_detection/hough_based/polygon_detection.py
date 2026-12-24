
from __future__ import annotations
import time
import numpy as np
import numpy.typing as npt
from dataclasses import dataclass
from typing import Protocol
from numba import float64, njit, types
from loguru import logger

from .corner_visualization import (
    save_corner_connection_hover_html,
    save_corner_cycle_overlay,
    save_corner_edge_graph_overlay,
    save_corner_intersection_overlay,
    # save_corner_pair_hover_html,
    save_corner_xy_strip_nms_overlay,
)
from .area_score_expanded_records import build_area_score_expanded_records
from .corner_connection_lookup import (
    build_expanded_corner_lookup,
    build_corner_connection_edges_with_potential,
    build_corner_distance_candidate_edges,
    count_two_sided_corner_candidate_connections,
)
from .corner_cycle_search import find_long_4_cycles
from .corner_xy_pixel_scan_generation import (
    build_sampled_score_rho_lookup,
    emit_touched_pixel_corner_grid,
    flatten_touched_pixel_corner_grid,
    generate_xy_touched_pixels,
    nms_touched_pixel_directions_same_pixel,
    score_touched_pixel_directions,
)
from .corner_xy_strip_nms import (
    DEFAULT_CORNER_NMS_THETA_RADIUS_BINS,
    DEFAULT_CORNER_XY_STRIP_NMS_HALF_WIDTH_PX,
    DEFAULT_CORNER_XY_STRIP_NMS_RADIUS_PX,
    mark_corner_xy_strip_local_optima,
)
from .quadratic_interval_expansion_sweep import compute_quadratic_area_sweep_counts
from .theta_record_folding import fold_theta_records_to_pi
from .theta_score_visualization import save_theta_score_run_heatmap

# Keep visualization/debug rendering helpers in separate modules, not here.
# This detector file should stay focused on the polygon pipeline itself.

__all__ = [
    "PolygonDetector",
    "createPolygonDetector",
    "xyxy_segments_to_theta_bins",
]

F64_2D = float64[:, :]
F64_3D = float64[:, :, :]
I64_1D = types.int64[:]


class PolygonDetector(Protocol):
    """
    Public interface (like cv::LineSegmentDetector). Keep it small and stable.
    """

    def detect(
        self,
        image: np.ndarray,
        theta_offsets: np.ndarray,
        rho_bins: np.ndarray,
        t0_values: np.ndarray,
        t1_values: np.ndarray,
        quality_values: np.ndarray,
        theta_bin_size: float,
        rho_bin_size: float,
    ) -> npt.NDArray[np.float64]:
        """Return array of quads (4x2 float64 each) in clockwise order."""
        ...

    def bin_xyxy_segments(
        self,
        segments: np.ndarray,
        *,
        theta_bin_size: float,
        theta_period: float = np.pi,
        polarity_aware: bool = False,
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.int64]]:
        """Convert [x1, y1, x2, y2] segments to theta bins."""
        ...


@njit(types.Tuple((F64_3D, I64_1D))(F64_2D, float64, float64), cache=True)
def _xyxy_segments_to_theta_bins_numba(
    xyxy_segments: np.ndarray,
    theta_bin_size: float,
    theta_period: float,
) -> tuple[np.ndarray, np.ndarray]:
    theta_bin_count = int(np.ceil(theta_period / theta_bin_size))
    value_count = 3
    if xyxy_segments.shape[1] > 4:
        value_count = 4
    theta_bins = np.empty(
        (theta_bin_count, xyxy_segments.shape[0], value_count), dtype=np.float64)
    theta_bin_counts = np.zeros((theta_bin_count,), dtype=np.int64)

    for segment_idx in range(xyxy_segments.shape[0]):
        x1 = xyxy_segments[segment_idx, 0]
        y1 = xyxy_segments[segment_idx, 1]
        x2 = xyxy_segments[segment_idx, 2]
        y2 = xyxy_segments[segment_idx, 3]

        dx = x2 - x1
        dy = y2 - y1
        length = np.sqrt(dx * dx + dy * dy)
        if length == 0.0:
            raise ValueError("segments must have non-zero length")

        line_angle = np.arctan2(dy, dx)
        source_theta = (line_angle + np.pi / 2.0) % theta_period
        theta_bin_idx = int(np.floor(source_theta / theta_bin_size + 0.5))
        if theta_bin_idx >= theta_bin_count:
            theta_bin_idx -= theta_bin_count
        theta = (float(theta_bin_idx) * theta_bin_size) % theta_period

        normal_x = np.cos(theta)
        normal_y = np.sin(theta)
        tangent_x = -normal_y
        tangent_y = normal_x

        rho = x1 * normal_x + y1 * normal_y
        t1 = x1 * tangent_x + y1 * tangent_y
        t2 = x2 * tangent_x + y2 * tangent_y
        if t2 < t1:
            tmp = t1
            t1 = t2
            t2 = tmp

        bin_offset = theta_bin_counts[theta_bin_idx]
        theta_bins[theta_bin_idx, bin_offset, 0] = rho
        theta_bins[theta_bin_idx, bin_offset, 1] = t1
        theta_bins[theta_bin_idx, bin_offset, 2] = t2
        if value_count > 3:
            theta_bins[theta_bin_idx, bin_offset,
                       3] = xyxy_segments[segment_idx, 4]
        theta_bin_counts[theta_bin_idx] += 1

    return theta_bins, theta_bin_counts


def xyxy_segments_to_theta_bins(
    segments: np.ndarray,
    theta_bin_size: float,
    *,
    theta_period: float = np.pi,
    polarity_aware: bool = False,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.int64]]:
    """Convert [x1, y1, x2, y2] segments to theta-binned [rho, t1, t2].

    The current canonical representation uses theta modulo pi and signed rho.
    Within a line, t1/t2 are scalar projections onto the tangent
    [-sin(theta), cos(theta)] and are sorted so t1 <= t2.
    """
    if theta_bin_size <= 0.0:
        raise ValueError("theta_bin_size must be positive")
    if not np.isclose(theta_period, np.pi):
        raise NotImplementedError(
            "only theta_period=np.pi is supported for now")
    if polarity_aware:
        # TODO: support polarity-aware binning by using theta_period=2*pi or an
        # equivalent orientation channel once the detector consumes polarity.
        raise NotImplementedError(
            "polarity-aware binning is not implemented yet")

    xyxy_segments = np.asarray(segments, dtype=np.float64)
    if xyxy_segments.ndim != 2 or xyxy_segments.shape[1] < 4:
        raise ValueError(
            f"segments must be (N,>=4), got shape {xyxy_segments.shape}")

    return _xyxy_segments_to_theta_bins_numba(
        xyxy_segments,
        float(theta_bin_size),
        float(theta_period),
    )


@dataclass(frozen=True)
class PolygonDetectorConfig:
    """Configuration for polygon detection.

    - max_side_length: Maximum allowed quad side length in pixels, (default: 450 px)
    - min_side_length: Minimum allowed quad side length in pixels, (default: 20 px)
    - max_angle_deg: Upper bound for interior angles between adjacent sides, (default: 110 deg)
    - min_angle_deg: Lower bound for interior angles between adjacent sides, (default: 70 deg)
    - min_side_fill: Required fraction of supporting evidence along a side (0–1), (default: 0.65)
    - min_perimeter_fill: Required fraction of supporting evidence along the perimeter (0–1), (default: 0.75)
    - support_angle_tol_deg: Tolerance when aggregating line support around a side, (default: 30 deg)
    - band_half_width_px: Half-width of sampling band (pixels) around a side, (default: 8 px)
    - direction_response_angle_bin_deg: Angular bin width for the binned direction response, (default: 2.5 deg)
    - direction_response_min_angular_dist_deg: Minimum angular distance between selected response peaks, (default: 5 deg)
    """
    max_side_length: float = 300.0
    min_side_length: float = 10.0
    max_angle_deg: float = 150.0
    min_angle_deg: float = 30.0
    min_side_fill: float = 1.0
    min_perimeter_fill: float = 1.5
    support_angle_tol_deg: float = 15.0
    band_half_width_px: float = 2.0
    score_t_sample_bin_size: float = 1.0

    overlap_bin_size_px: float = 1.0
    debug_area_score_heatmap_path: str | None = "output/hough_score_heatmap.png"
    debug_xy_strip_nms_path: str | None = "output/hough_corners_xy_strip_nms.png"
    debug_post_xy_strip_nms_corner_candidates_path: str | None = (
        "output/hough_corners_post_xy_strip_nms.png"
    )
    debug_corner_edge_graph_path: str | None = "output/hough_corner_edges.png"
    debug_corner_connection_hover_html_path: str | None = (
        "output/hough_corner_connections_hover.html"
    )
    debug_corner_distance_edge_graph_path: str | None = (
        "output/hough_corner_distance_edges.png"
    )
    debug_corner_cycle_path: str | None = "output/hough_corner_cycles.png"
    debug_pre_xy_nms_corner_candidates_path: str | None = (
        "output/hough_corners_pre_xy_nms.png"
    )
    debug_pre_xy_nms_corner_hover_html_path: str | None = (
        "output/hough_corners_pre_xy_nms_hover.html"
    )

    @property
    def max_angle(self) -> float:
        return np.deg2rad(self.max_angle_deg)

    @property
    def min_angle(self) -> float:
        return np.deg2rad(self.min_angle_deg)

    @property
    def support_angle_tol(self) -> float:
        return np.deg2rad(self.support_angle_tol_deg)

    def __post_init__(self) -> None:
        """Validate configuration ranges and logical relations."""
        assert self.max_angle > self.min_angle, "max_angle must be greater than min_angle"

        assert self.max_angle >= 2 / 3 * np.pi - self.min_angle / 3, \
            f"max_angle ({self.max_angle_deg}°) is too small. If a quad has a corner of min_angle ({self.min_angle_deg}°), even three max_angles wouldn't be enough to reach 360deg."

        assert self.min_angle <= 2 / 3 * np.pi - self.max_angle / 3, \
            f"min_angle ({self.min_angle_deg}°) is too large. If a quad has a corner of max_angle ({self.max_angle_deg}°), even three min_angles would push the sum to 360deg."

        assert 0.0 < self.min_side_fill, "min_side_fill should be positive"
        assert 0.0 < self.min_perimeter_fill, "min_perimeter_fill should be positive"
        assert 0.0 < self.support_angle_tol < (
            np.pi / 2), "support_angle_tol should be in (0, 90deg)"
        assert self.band_half_width_px > 0.0
        assert self.score_t_sample_bin_size > 0.0
        assert self.overlap_bin_size_px > 0.0


def createPolygonDetector(config: PolygonDetectorConfig | None = None) -> PolygonDetector:
    """Create a polygon detector after validating configuration.

    Args:
        config: Optional detector configuration. Defaults are used if None.

    Returns:
        PolygonDetector: Instance implementing the detection protocol.

    Raises:
        AssertionError: If configuration values are invalid.
    """

    cfg = config or PolygonDetectorConfig()
    return PolygonDetectorImpl(cfg)


class PolygonDetectorImpl:

    def __init__(self, config: PolygonDetectorConfig) -> None:
        self._cfg = config

    def bin_xyxy_segments(
        self,
        segments: np.ndarray,
        *,
        theta_bin_size: float,
        theta_period: float = np.pi,
        polarity_aware: bool = False,
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.int64]]:
        """Convert [x1, y1, x2, y2] segments to binned [rho, t1, t2]."""
        return xyxy_segments_to_theta_bins(
            segments,
            theta_bin_size,
            theta_period=theta_period,
            polarity_aware=polarity_aware,
        )

    def detect(
        self,
        image: np.ndarray,
        theta_offsets: np.ndarray,
        rho_bins: np.ndarray,
        t0_values: np.ndarray,
        t1_values: np.ndarray,
        quality_values: np.ndarray,
        theta_bin_size: float,
        rho_bin_size: float,
    ) -> npt.NDArray[np.float64]:
        """Detect quadrilaterals from theta-sliced SoA Hough segments."""
        theta_offsets = np.asarray(theta_offsets, dtype=np.int64)
        rho_bins = np.asarray(rho_bins, dtype=np.int32)
        t0_values = np.asarray(t0_values, dtype=np.float32)
        t1_values = np.asarray(t1_values, dtype=np.float32)
        quality_values = np.asarray(quality_values, dtype=np.float32)

        if theta_offsets.ndim != 1 or theta_offsets.shape[0] < 1:
            raise ValueError("theta_offsets must be a 1D array")
        if (
            rho_bins.ndim != 1
            or t0_values.ndim != 1
            or t1_values.ndim != 1
            or quality_values.ndim != 1
            or rho_bins.shape[0] != t0_values.shape[0]
            or rho_bins.shape[0] != t1_values.shape[0]
            or rho_bins.shape[0] != quality_values.shape[0]
        ):
            raise ValueError(
                "rho_bins, t0, t1, quality must be 1D arrays with equal length")
        if theta_offsets[0] != 0 or theta_offsets[-1] > rho_bins.shape[0]:
            raise ValueError("theta_offsets has invalid bounds")
        if theta_bin_size <= 0.0:
            raise ValueError("theta_bin_size must be positive")
        if rho_bin_size <= 0.0:
            raise ValueError("rho_bin_size must be positive")

        pi_theta_count = int(round(np.pi / float(theta_bin_size)))
        (
            theta_offsets,
            rho_bins,
            t0_values,
            t1_values,
            quality_values,
            rho_min_bin,
            theta_rho_group_lookup,
            theta_group_offsets,
            group_rho_bins,
            group_record_offsets,
        ) = fold_theta_records_to_pi(
            theta_offsets,
            rho_bins,
            t0_values,
            t1_values,
            quality_values,
            pi_theta_count,
        )

        return self._run_detection(
            image,
            theta_offsets,
            rho_bins,
            t0_values,
            t1_values,
            quality_values,
            rho_min_bin,
            theta_rho_group_lookup,
            theta_group_offsets,
            group_rho_bins,
            group_record_offsets,
            theta_bin_size,
            rho_bin_size,
        )

    # @profile
    def _run_detection(
        self,
        image: np.ndarray,
        theta_offsets: np.ndarray,
        rho_bins: np.ndarray,
        t0_values: np.ndarray,
        t1_values: np.ndarray,
        quality_values: np.ndarray,
        rho_min_bin: int,
        theta_rho_group_lookup: np.ndarray,
        theta_group_offsets: np.ndarray,
        group_rho_bins: np.ndarray,
        group_record_offsets: np.ndarray,
        theta_bin_size: float,
        rho_bin_size: float,
    ) -> np.ndarray:
        """Pipeline: candidates → intersections → intervals → quads.

        Args:
            theta_offsets: Slice offsets for each pi-period theta bin.
            rho_bins: Signed rho-bin ids for all segment records.
            t0_values: Segment start coordinates in theta-local tangent space.
            t1_values: Segment end coordinates in theta-local tangent space.
            quality_values: Segment quality normalized by segment length.
            theta_bin_size: Angular size of each theta bin in radians.
            rho_bin_size: Rho bin size in pixels.

        Returns:
            (M, 4, 2) float64 quadrilaterals passing geometric checks.
        """
        cfg = self._cfg
        area_score_start = time.perf_counter()
        expanded_records_start = time.perf_counter()
        (
            expanded_theta_offsets,
            expanded_segment_ids,
            expanded_delta_bins,
            expanded_seam_signs,
            expanded_lengths,
            expanded_tolerance_bins,
        ) = build_area_score_expanded_records(
            theta_offsets,
            t0_values,
            t1_values,
            theta_bin_size,
            cfg.support_angle_tol,
            cfg.band_half_width_px,
        )
        logger.debug(
            f"{(time.perf_counter() - expanded_records_start)*1000:.2f} ms for area-score expanded segment records; "
            f"records={expanded_segment_ids.shape[0]}; "
            f"source_rho_min_bin={rho_min_bin}; "
            f"source_rho_span={theta_rho_group_lookup.shape[1]}; "
            f"source_rho_groups={group_rho_bins.shape[0]}; "
            f"source_group_offsets={theta_group_offsets.shape[0]}; "
            f"source_record_group_offsets={group_record_offsets.shape[0]}"
        )
        (
            score_theta_offsets,
            score_rhos,
            score_rho_offsets,
            score_offsets,
            score_run_rhos,
            score_t0,
            score_t1,
            score_dirs,
            score_values,
        ) = compute_quadratic_area_sweep_counts(
            theta_offsets,
            rho_bins,
            t0_values,
            t1_values,
            quality_values,
            expanded_theta_offsets,
            expanded_segment_ids,
            expanded_delta_bins,
            expanded_seam_signs,
            expanded_lengths,
            expanded_tolerance_bins,
            theta_bin_size=theta_bin_size,
            rho_bin_size=rho_bin_size,
            band_half_width_px=cfg.band_half_width_px,
            min_length=cfg.min_side_length,
            max_length=cfg.max_side_length,
            alpha=cfg.min_side_fill,
            rho_subdiv=4,
            t_sample_bin_size=cfg.score_t_sample_bin_size,
            zero_eps=1e-6,
            same_x_eps=1e-6,
        )
        logger.debug(
            f"{(time.perf_counter() - area_score_start)*1000:.2f} ms for theta-rho score index; "
            f"rhos={score_rhos.shape[0]}; runs={score_offsets.shape[0]}; values={score_values.shape[0]}"
        )
        touched_generation_start = time.perf_counter()
        (
            touched_interval_count,
            touched_max_intervals_per_theta,
            touched_delta_job_count,
            touched_theta_pair_count,
            touched_projected_a_count,
            touched_b_interval_count,
            touched_polarity_pair_count,
            touched_sort_move_count,
            touched_intersection_count,
            touched_in_bounds_count,
            touched_hit_count,
            touched_skipped_outside_count,
            touched_theta_count,
            touched_grid_width,
            touched_grid_height,
            touched_pixel_count,
            touched_thread_entries,
            touched_pixel_offsets,
            touched_pixels,
        ) = generate_xy_touched_pixels(
            score_theta_offsets,
            score_rho_offsets,
            score_run_rhos,
            score_t0,
            score_t1,
            score_dirs,
            theta_bin_size,
            cfg.overlap_bin_size_px,
            image.shape[1],
            image.shape[0],
            cfg.min_angle,
            cfg.max_angle,
        )
        logger.debug(
            f"{(time.perf_counter() - touched_generation_start)*1000:.2f} ms for XY touched-pixel generation; "
            f"intervals={touched_interval_count}; "
            f"max_intervals_per_theta={touched_max_intervals_per_theta}; "
            f"delta_jobs={touched_delta_job_count}; "
            f"theta_pairs={touched_theta_pair_count}; "
            f"projected_a_intervals={touched_projected_a_count}; "
            f"b_intervals={touched_b_interval_count}; "
            f"polarity_interval_pairs={touched_polarity_pair_count}; "
            f"sort_moves={touched_sort_move_count}; "
            f"intersections={touched_intersection_count}; "
            f"in_bounds_intersections={touched_in_bounds_count}; "
            f"touched_hits={touched_hit_count}; "
            f"outside_intersections={touched_skipped_outside_count}; "
            f"thread_touched_entries={touched_thread_entries}; "
            f"touched_pixels={touched_pixels.shape[0]}; "
            f"pixel_count={touched_pixel_count}; "
            f"grid={touched_grid_width}x{touched_grid_height}"
        )
        score_lookup_start = time.perf_counter()
        score_rho_min_bin, score_rho_lookup = build_sampled_score_rho_lookup(
            score_theta_offsets,
            score_rhos,
            rho_bin_size,
        )
        logger.debug(
            f"{(time.perf_counter() - score_lookup_start)*1000:.2f} ms for sampled score rho lookup; "
            f"rho_min_bin={score_rho_min_bin}; "
            f"rho_span={score_rho_lookup.shape[1]}; "
            f"theta_count={score_rho_lookup.shape[0]}"
        )
        direction_score_start = time.perf_counter()
        (
            positive_direction_count,
            direction_scores,
            direction_run_idx,
            direction_t,
        ) = score_touched_pixel_directions(
            touched_pixels,
            touched_grid_width,
            cfg.overlap_bin_size_px,
            theta_bin_size,
            cfg.overlap_bin_size_px * 1.5,
            rho_bin_size,
            score_rho_min_bin,
            score_rho_lookup,
            score_rho_offsets,
            score_offsets,
            score_run_rhos,
            score_t0,
            score_t1,
            score_dirs,
            score_values,
            cfg.score_t_sample_bin_size,
        )
        logger.debug(
            f"{(time.perf_counter() - direction_score_start)*1000:.2f} ms for touched-pixel dense theta score scan; "
            f"touched_pixels={touched_pixels.shape[0]}; "
            f"channels={direction_scores.shape[1]}; "
            f"scored={direction_scores.size}; "
            f"positive_scores={positive_direction_count}; "
            f"max_direction_score={float(np.max(direction_scores)) if direction_scores.size else 0.0:.3f}"
        )
        direction_nms_start = time.perf_counter()
        (
            direction_same_pixel_count,
            direction_nms_count,
            direction_keep_final,
        ) = nms_touched_pixel_directions_same_pixel(
            touched_pixels,
            DEFAULT_CORNER_NMS_THETA_RADIUS_BINS,
            direction_scores,
            direction_run_idx,
        )
        logger.debug(
            f"{(time.perf_counter() - direction_nms_start)*1000:.2f} ms for touched-pixel angular direction NMS; "
            f"touched_pixels={touched_pixels.shape[0]}; "
            f"same_pixel_kept={direction_same_pixel_count}; "
            f"kept={direction_nms_count}; "
            f"suppressed={positive_direction_count - direction_nms_count}; "
            f"theta_radius={DEFAULT_CORNER_NMS_THETA_RADIUS_BINS}"
        )
        pair_emit_start = time.perf_counter()
        (
            local_corner_count,
            local_corner_overflow_count,
            corner_counts,
            corner_theta_a_grid,
            corner_theta_b_grid,
            corner_dir_a_grid,
            corner_dir_b_grid,
            corner_score_a_grid,
            corner_score_b_grid,
            corner_run_a_grid,
            corner_run_b_grid,
            corner_t_a_grid,
            corner_t_b_grid,
        ) = emit_touched_pixel_corner_grid(
            touched_pixels,
            touched_grid_width,
            cfg.overlap_bin_size_px,
            theta_bin_size,
            cfg.min_angle,
            cfg.max_angle,
            direction_keep_final,
            direction_scores,
            direction_run_idx,
            direction_t,
            max_corners_per_pixel=128,
        )
        logger.debug(
            f"{(time.perf_counter() - pair_emit_start)*1000:.2f} ms for touched-pixel local corner-grid emission; "
            f"corners={local_corner_count}; "
            f"overflow={local_corner_overflow_count}; "
            f"max_corners_per_pixel=128; "
            f"directions_after_nms={direction_nms_count}"
        )
        xy_strip_nms_start = time.perf_counter()
        (
            strip_kept_count,
            strip_suppressed_count,
            strip_keep_grid,
            strip_keep_pixels,
        ) = mark_corner_xy_strip_local_optima(
            touched_pixels,
            touched_pixel_offsets,
            touched_grid_width,
            touched_grid_height,
            cfg.overlap_bin_size_px,
            theta_bin_size,
            corner_counts,
            corner_theta_a_grid,
            corner_theta_b_grid,
            corner_dir_a_grid,
            corner_dir_b_grid,
            corner_score_a_grid,
            corner_score_b_grid,
        )
        logger.debug(
            f"{(time.perf_counter() - xy_strip_nms_start)*1000:.2f} ms for corner XY strip-local-optimal NMS; "
            f"kept={strip_kept_count}; "
            f"suppressed={strip_suppressed_count}; "
            f"radius_px={DEFAULT_CORNER_XY_STRIP_NMS_RADIUS_PX:.2f}; "
            f"strip_half_width_px={DEFAULT_CORNER_XY_STRIP_NMS_HALF_WIDTH_PX:.2f}; "
            f"theta_radius={DEFAULT_CORNER_NMS_THETA_RADIUS_BINS}"
        )

        post_xy_strip_flatten_start = time.perf_counter()
        (
            post_xy_strip_corner_count,
            _post_xy_strip_offsets,
            _post_xy_strip_pixel_ids,
            post_xy_strip_x,
            post_xy_strip_y,
            post_xy_strip_theta_a,
            post_xy_strip_theta_b,
            post_xy_strip_dir_a,
            post_xy_strip_dir_b,
            post_xy_strip_score_a,
            post_xy_strip_score_b,
            post_xy_strip_run_a,
            post_xy_strip_run_b,
            post_xy_strip_t_a,
            post_xy_strip_t_b,
        ) = flatten_touched_pixel_corner_grid(
            touched_pixels,
            touched_grid_width,
            cfg.overlap_bin_size_px,
            corner_counts,
            strip_keep_grid,
            corner_theta_a_grid,
            corner_theta_b_grid,
            corner_dir_a_grid,
            corner_dir_b_grid,
            corner_score_a_grid,
            corner_score_b_grid,
            corner_run_a_grid,
            corner_run_b_grid,
            corner_t_a_grid,
            corner_t_b_grid,
        )
        logger.debug(
            f"{(time.perf_counter() - post_xy_strip_flatten_start)*1000:.2f} ms for post-XY-strip-NMS corner flattening; "
            f"pairs={post_xy_strip_corner_count}"
        )

        corner_lookup_start = time.perf_counter()
        (
            corner_lookup_rho_min_bin,
            corner_theta_rho_lookup,
            corner_group_offsets,
            corner_group_theta,
            corner_group_rho_bin,
            corner_record_corner_idx,
            corner_record_side_idx,
            _corner_record_dir,
            _corner_record_turn_sign,
            _corner_record_rho,
            _corner_record_t,
        ) = build_expanded_corner_lookup(
            post_xy_strip_theta_a,
            post_xy_strip_theta_b,
            post_xy_strip_dir_a,
            post_xy_strip_dir_b,
            post_xy_strip_run_a,
            post_xy_strip_run_b,
            post_xy_strip_t_a,
            post_xy_strip_t_b,
            score_run_rhos,
            theta_bin_size,
            rho_bin_size,
            theta_radius_deg=7.0,
            rho_radius_bins=3,
        )
        logger.debug(
            f"{(time.perf_counter() - corner_lookup_start)*1000:.2f} ms for expanded corner theta-rho lookup; "
            f"rho_min_bin={corner_lookup_rho_min_bin}; "
            f"rho_span={corner_theta_rho_lookup.shape[1]}; "
            f"groups={corner_group_theta.shape[0]}; "
            f"group_offsets={corner_group_offsets.shape[0]}; "
            f"group_rho_bins={corner_group_rho_bin.shape[0]}; "
            f"records={corner_record_corner_idx.shape[0]}"
        )

        candidate_connection_start = time.perf_counter()
        (
            two_sided_candidate_corners,
            side_a_candidate_corners,
            side_b_candidate_corners,
            candidate_connection_count,
            _side_a_candidate_counts,
            _side_b_candidate_counts,
        ) = count_two_sided_corner_candidate_connections(
            post_xy_strip_theta_a,
            post_xy_strip_theta_b,
            post_xy_strip_dir_a,
            post_xy_strip_dir_b,
            post_xy_strip_run_a,
            post_xy_strip_run_b,
            score_run_rhos,
            theta_bin_size,
            rho_bin_size,
            corner_lookup_rho_min_bin,
            corner_theta_rho_lookup,
            corner_group_offsets,
            corner_record_corner_idx,
            _corner_record_dir,
            _corner_record_turn_sign,
        )
        logger.debug(
            f"{(time.perf_counter() - candidate_connection_start)*1000:.2f} ms for corner candidate connection prepass; "
            f"both_sides={two_sided_candidate_corners}; "
            f"side_a={side_a_candidate_corners}; "
            f"side_b={side_b_candidate_corners}; "
            f"candidate_links={candidate_connection_count}; "
            f"records={corner_record_corner_idx.shape[0]}; "
            f"record_sides={corner_record_side_idx.shape[0]}"
        )

        distance_edge_from_corner = np.empty(0, dtype=np.int64)
        distance_edge_to_corner = np.empty(0, dtype=np.int64)
        distance_edge_distance = np.empty(0, dtype=np.float64)
        distance_side_a_counts = np.empty(0, dtype=np.int64)
        distance_side_b_counts = np.empty(0, dtype=np.int64)
        _distance_edge_from_side = np.empty(0, dtype=np.int8)
        _distance_edge_to_side = np.empty(0, dtype=np.int8)
        if (
            cfg.debug_corner_connection_hover_html_path is not None
            or cfg.debug_corner_distance_edge_graph_path is not None
        ):
            distance_edge_start = time.perf_counter()
            (
                distance_edge_from_corner,
                _distance_edge_from_side,
                distance_edge_to_corner,
                _distance_edge_to_side,
                distance_edge_distance,
                distance_side_a_counts,
                distance_side_b_counts,
            ) = build_corner_distance_candidate_edges(
                post_xy_strip_theta_a,
                post_xy_strip_theta_b,
                post_xy_strip_dir_a,
                post_xy_strip_dir_b,
                post_xy_strip_run_a,
                post_xy_strip_run_b,
                post_xy_strip_t_a,
                post_xy_strip_t_b,
                score_run_rhos,
                theta_bin_size,
                rho_bin_size,
                corner_lookup_rho_min_bin,
                cfg.min_side_length,
                cfg.max_side_length,
                corner_theta_rho_lookup,
                corner_group_offsets,
                corner_record_corner_idx,
                corner_record_side_idx,
                _corner_record_dir,
                _corner_record_turn_sign,
                _corner_record_t,
            )
            logger.debug(
                f"{(time.perf_counter() - distance_edge_start)*1000:.2f} ms for pre-potential corner distance edges; "
                f"edges={distance_edge_from_corner.shape[0]}; "
                f"side_a={int(np.sum(distance_side_a_counts))}; "
                f"side_b={int(np.sum(distance_side_b_counts))}"
            )

        edge_build_start = time.perf_counter()
        (
            edge_from_corner,
            edge_from_side,
            edge_to_corner,
            edge_to_side,
            edge_distance,
            edge_side_fill,
            edge_side_a_counts,
            edge_side_b_counts,
            edge_side_a_distance_candidate_counts,
            edge_side_b_distance_candidate_counts,
        ) = build_corner_connection_edges_with_potential(
            post_xy_strip_theta_a,
            post_xy_strip_theta_b,
            post_xy_strip_dir_a,
            post_xy_strip_dir_b,
            post_xy_strip_run_a,
            post_xy_strip_run_b,
            post_xy_strip_t_a,
            post_xy_strip_t_b,
            score_run_rhos,
            rho_bin_size,
            corner_lookup_rho_min_bin,
            cfg.min_side_length,
            cfg.max_side_length,
            corner_theta_rho_lookup,
            corner_group_offsets,
            corner_record_corner_idx,
            corner_record_side_idx,
            _corner_record_dir,
            _corner_record_turn_sign,
            _corner_record_t,
            expanded_theta_offsets,
            expanded_segment_ids,
            expanded_delta_bins,
            expanded_seam_signs,
            expanded_lengths,
            expanded_tolerance_bins,
            rho_bins,
            t0_values,
            t1_values,
            quality_values,
            theta_bin_size,
            cfg.band_half_width_px,
            cfg.min_side_fill,
            rho_subdiv=4,
            zero_eps=1e-6,
            same_x_eps=1e-6,
        )
        logger.debug(
            f"{(time.perf_counter() - edge_build_start)*1000:.2f} ms for potential-filtered corner edge build; "
            f"edges={edge_from_corner.shape[0]}; "
            f"from_corners={np.unique(edge_from_corner).shape[0] if edge_from_corner.shape[0] else 0}; "
            f"to_corners={np.unique(edge_to_corner).shape[0] if edge_to_corner.shape[0] else 0}; "
            f"distance_side_a={int(np.sum(edge_side_a_distance_candidate_counts))}; "
            f"distance_side_b={int(np.sum(edge_side_b_distance_candidate_counts))}; "
            f"side_a_edges={int(np.sum(edge_side_a_counts))}; "
            f"side_b_edges={int(np.sum(edge_side_b_counts))}; "
            f"mean_distance={float(np.mean(edge_distance)) if edge_distance.shape[0] else 0.0:.2f}; "
            f"mean_side_fill={float(np.mean(edge_side_fill)) if edge_side_fill.shape[0] else 0.0:.4f}"
        )

        cycle_search_start = time.perf_counter()
        (
            cycle_nodes,
            cycle_edges,
            cycle_scores,
        ) = find_long_4_cycles(
            post_xy_strip_corner_count,
            edge_from_corner,
            edge_from_side,
            edge_to_corner,
            edge_to_side,
            edge_distance,
            edge_side_fill,
            min_average_fill=cfg.min_perimeter_fill,
        )
        triangle_count = int(np.count_nonzero(
            cycle_nodes[:, 3] == cycle_nodes[:, 0])) if cycle_nodes.shape[0] else 0
        quad_count = int(cycle_nodes.shape[0] - triangle_count)
        logger.debug(
            f"{(time.perf_counter() - cycle_search_start)*1000:.2f} ms for 3/4-cycle search; "
            f"cycles={cycle_nodes.shape[0]}; "
            f"triangles={triangle_count}; "
            f"quads={quad_count}; "
            f"best_score={float(cycle_scores[0]) if cycle_scores.shape[0] else 0.0:.2f}; "
            f"cycle_edges={cycle_edges.shape[0]}"
        )
        polygons = np.empty((cycle_nodes.shape[0], 4, 2), dtype=np.float64)
        for cycle_idx in range(cycle_nodes.shape[0]):
            for vertex_idx in range(4):
                corner_idx = int(cycle_nodes[cycle_idx, vertex_idx])
                polygons[cycle_idx, vertex_idx,
                         0] = post_xy_strip_x[corner_idx]
                polygons[cycle_idx, vertex_idx,
                         1] = post_xy_strip_y[corner_idx]
        algorithm_elapsed_ms = (time.perf_counter() -
                                area_score_start) * 1000.0
        logger.debug(
            f"[bold red blink]Total[/] {algorithm_elapsed_ms:.2f} ms for polygon detection"
        )

        # if cfg.debug_corner_connection_hover_html_path is not None:
        #     corner_connection_hover_start = time.perf_counter()
        #     save_corner_connection_hover_html(
        #         cfg.debug_corner_connection_hover_html_path,
        #         image,
        #         post_xy_strip_x,
        #         post_xy_strip_y,
        #         post_xy_strip_theta_a,
        #         post_xy_strip_theta_b,
        #         post_xy_strip_dir_a,
        #         post_xy_strip_dir_b,
        #         post_xy_strip_score_a,
        #         post_xy_strip_score_b,
        #         edge_from_corner,
        #         edge_from_side,
        #         edge_to_corner,
        #         edge_to_side,
        #         edge_distance,
        #         edge_side_fill,
        #         theta_bin_size,
        #         candidate_edge_from_corner=distance_edge_from_corner,
        #         candidate_edge_from_side=_distance_edge_from_side,
        #         candidate_edge_to_corner=distance_edge_to_corner,
        #         candidate_edge_to_side=_distance_edge_to_side,
        #         candidate_edge_distance=distance_edge_distance,
        #     )
        #     logger.debug(
        #         f"{(time.perf_counter() - corner_connection_hover_start)*1000:.2f} ms for corner connection hover HTML; "
        #         f"path={cfg.debug_corner_connection_hover_html_path}; "
        #         f"corners={post_xy_strip_corner_count}; "
        #         f"edges={edge_from_corner.shape[0]}; "
        #         f"pre_potential_edges={distance_edge_from_corner.shape[0]}"
        #     )

        # if cfg.debug_corner_cycle_path is not None:
        #     cycle_debug_start = time.perf_counter()
        #     save_corner_cycle_overlay(
        #         cfg.debug_corner_cycle_path,
        #         image,
        #         post_xy_strip_x,
        #         post_xy_strip_y,
        #         cycle_nodes,
        #         cycle_scores,
        #     )
        #     logger.debug(
        #         f"{(time.perf_counter() - cycle_debug_start)*1000:.2f} ms for corner 4-cycle overlay; "
        #         f"path={cfg.debug_corner_cycle_path}; "
        #         f"cycles={cycle_nodes.shape[0]}"
        #     )

        # if cfg.debug_corner_distance_edge_graph_path is not None:
        #     distance_edge_start = time.perf_counter()
        #     save_corner_edge_graph_overlay(
        #         cfg.debug_corner_distance_edge_graph_path,
        #         image,
        #         post_xy_strip_x,
        #         post_xy_strip_y,
        #         distance_edge_from_corner,
        #         distance_edge_to_corner,
        #         distance_edge_distance,
        #         highlight_edge_from_corner=edge_from_corner,
        #         highlight_edge_to_corner=edge_to_corner,
        #         highlight_edge_weight=edge_side_fill,
        #     )
        #     logger.debug(
        #         f"{(time.perf_counter() - distance_edge_start)*1000:.2f} ms for distance-valid corner edge graph overlay; "
        #         f"path={cfg.debug_corner_distance_edge_graph_path}; "
        #         f"edges={distance_edge_from_corner.shape[0]}; "
        #         f"side_a={int(np.sum(distance_side_a_counts))}; "
        #         f"side_b={int(np.sum(distance_side_b_counts))}; "
        #         f"from_corners={np.unique(distance_edge_from_corner).shape[0] if distance_edge_from_corner.shape[0] else 0}; "
        #         f"to_corners={np.unique(distance_edge_to_corner).shape[0] if distance_edge_to_corner.shape[0] else 0}"
        #     )

        # if cfg.debug_corner_edge_graph_path is not None:
        #     edge_graph_debug_start = time.perf_counter()
        #     save_corner_edge_graph_overlay(
        #         cfg.debug_corner_edge_graph_path,
        #         image,
        #         post_xy_strip_x,
        #         post_xy_strip_y,
        #         edge_from_corner,
        #         edge_to_corner,
        #         edge_side_fill,
        #     )
        #     logger.debug(
        #         f"{(time.perf_counter() - edge_graph_debug_start)*1000:.2f} ms for corner edge graph overlay; "
        #         f"path={cfg.debug_corner_edge_graph_path}; "
        #         f"corners={post_xy_strip_corner_count}; "
        #         f"edges={edge_from_corner.shape[0]}"
        #     )

        # pair_flatten_start = time.perf_counter()
        # pre_xy_keep_grid = np.zeros(corner_theta_a_grid.shape, dtype=np.int8)
        # for touched_idx in range(corner_counts.shape[0]):
        #     count = int(corner_counts[touched_idx])
        #     if count > pre_xy_keep_grid.shape[1]:
        #         count = pre_xy_keep_grid.shape[1]
        #     pre_xy_keep_grid[touched_idx, :count] = 1
        # (
        #     pre_xy_corner_count,
        #     _pre_xy_offsets,
        #     pre_xy_pixel_ids,
        #     pre_xy_x,
        #     pre_xy_y,
        #     pre_xy_theta_a,
        #     pre_xy_theta_b,
        #     pre_xy_dir_a,
        #     pre_xy_dir_b,
        #     pre_xy_score_a,
        #     pre_xy_score_b,
        #     pre_xy_run_a,
        #     pre_xy_run_b,
        #     pre_xy_t_a,
        #     pre_xy_t_b,
        # ) = flatten_touched_pixel_corner_grid(
        #     touched_pixels,
        #     touched_grid_width,
        #     cfg.overlap_bin_size_px,
        #     corner_counts,
        #     pre_xy_keep_grid,
        #     corner_theta_a_grid,
        #     corner_theta_b_grid,
        #     corner_dir_a_grid,
        #     corner_dir_b_grid,
        #     corner_score_a_grid,
        #     corner_score_b_grid,
        #     corner_run_a_grid,
        #     corner_run_b_grid,
        #     corner_t_a_grid,
        #     corner_t_b_grid,
        # )
        # logger.debug(
        #     f"{(time.perf_counter() - pair_flatten_start)*1000:.2f} ms for pre-NMS corner-grid flattening; "
        #     f"pairs={pre_xy_corner_count}"
        # )

        # # Debug outputs are kept after the algorithm path so they do not obscure
        # # the staged data flow above.
        # strip_nms_debug_enabled = (
        #     cfg.debug_xy_strip_nms_path is not None
        #     or cfg.debug_post_xy_strip_nms_corner_candidates_path is not None
        # )
        # if cfg.debug_area_score_heatmap_path is not None:
        #     heatmap_debug_start = time.perf_counter()
        #     save_theta_score_run_heatmap(
        #         cfg.debug_area_score_heatmap_path,
        #         image,
        #         score_theta_offsets,
        #         score_rho_offsets,
        #         score_offsets,
        #         score_run_rhos,
        #         score_t0,
        #         score_t1,
        #         score_dirs,
        #         score_values,
        #         theta_bin_size,
        #     )
        #     logger.debug(
        #         f"{(time.perf_counter() - heatmap_debug_start)*1000:.2f} ms for theta score heatmap debug output"
        #     )

        # if strip_nms_debug_enabled and cfg.debug_xy_strip_nms_path is not None:
        #     xy_strip_debug_start = time.perf_counter()
        #     save_corner_xy_strip_nms_overlay(
        #         cfg.debug_xy_strip_nms_path,
        #         image,
        #         touched_pixels,
        #         touched_grid_width,
        #         touched_grid_height,
        #         cfg.overlap_bin_size_px,
        #         strip_keep_pixels,
        #         strip_keep_pixels,
        #     )
        #     logger.debug(
        #         f"{(time.perf_counter() - xy_strip_debug_start)*1000:.2f} ms for corner XY strip-local-optimal overlay"
        #     )

        # if (
        #     strip_nms_debug_enabled
        #     and cfg.debug_post_xy_strip_nms_corner_candidates_path is not None
        # ):
        #     post_xy_strip_debug_start = time.perf_counter()
        #     post_xy_strip_theta_values = (
        #         post_xy_strip_theta_a.astype(np.float64) * theta_bin_size
        #     )
        #     post_xy_strip_rho_a = (
        #         post_xy_strip_x * np.cos(post_xy_strip_theta_values)
        #         + post_xy_strip_y * np.sin(post_xy_strip_theta_values)
        #     )
        #     save_corner_intersection_overlay(
        #         cfg.debug_post_xy_strip_nms_corner_candidates_path,
        #         image,
        #         post_xy_strip_theta_a,
        #         post_xy_strip_theta_b,
        #         post_xy_strip_rho_a,
        #         post_xy_strip_t_a,
        #         post_xy_strip_dir_a,
        #         post_xy_strip_dir_b,
        #         theta_bin_size,
        #         line_theta_offsets=theta_offsets,
        #         line_rho_bins=rho_bins,
        #         line_t0=t0_values,
        #         line_t1=t1_values,
        #         line_rho_bin_size=rho_bin_size,
        #         score_a=post_xy_strip_score_a,
        #         score_b=post_xy_strip_score_b,
        #     )
        #     logger.debug(
        #         f"{(time.perf_counter() - post_xy_strip_debug_start)*1000:.2f} ms for post-XY-strip-NMS corner overlay; "
        #         f"pairs={post_xy_strip_corner_count}"
        #     )

        # pre_xy_background_path = cfg.debug_pre_xy_nms_corner_candidates_path
        # if pre_xy_background_path is not None:
        #     pre_xy_debug_start = time.perf_counter()
        #     pre_xy_theta_values = pre_xy_theta_a.astype(
        #         np.float64) * theta_bin_size
        #     pre_xy_rho_a = (
        #         pre_xy_x * np.cos(pre_xy_theta_values)
        #         + pre_xy_y * np.sin(pre_xy_theta_values)
        #     )
        #     save_corner_intersection_overlay(
        #         pre_xy_background_path,
        #         image,
        #         pre_xy_theta_a,
        #         pre_xy_theta_b,
        #         pre_xy_rho_a,
        #         pre_xy_t_a,
        #         pre_xy_dir_a,
        #         pre_xy_dir_b,
        #         theta_bin_size,
        #         line_theta_offsets=theta_offsets,
        #         line_rho_bins=rho_bins,
        #         line_t0=t0_values,
        #         line_t1=t1_values,
        #         line_rho_bin_size=rho_bin_size,
        #         score_a=pre_xy_score_a,
        #         score_b=pre_xy_score_b,
        #     )
        #     logger.debug(
        #         f"{(time.perf_counter() - pre_xy_debug_start)*1000:.2f} ms for pre-NMS corner overlay; "
        #         f"pairs={pre_xy_corner_count}"
        #     )

        # if cfg.debug_pre_xy_nms_corner_hover_html_path is not None:
        #     pair_hover_start = time.perf_counter()
        #     save_corner_pair_hover_html(
        #         cfg.debug_pre_xy_nms_corner_hover_html_path,
        #         pre_xy_background_path,
        #         pre_xy_pixel_ids,
        #         pre_xy_x,
        #         pre_xy_y,
        #         pre_xy_theta_a,
        #         pre_xy_theta_b,
        #         pre_xy_dir_a,
        #         pre_xy_dir_b,
        #         pre_xy_score_a,
        #         pre_xy_score_b,
        #         pre_xy_run_a,
        #         pre_xy_run_b,
        #         pre_xy_t_a,
        #         pre_xy_t_b,
        #         theta_bin_size,
        #         touched_grid_width,
        #         touched_grid_height,
        #         cfg.overlap_bin_size_px,
        #     )
        #     logger.debug(
        #         f"{(time.perf_counter() - pair_hover_start)*1000:.2f} ms for pre-NMS corner hover HTML; "
        #         f"pairs={pre_xy_corner_count}"
        #     )

        return polygons
