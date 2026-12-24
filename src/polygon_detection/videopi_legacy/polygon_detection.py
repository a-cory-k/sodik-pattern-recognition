
from __future__ import annotations
import numpy as np
import numpy.typing as npt
from dataclasses import dataclass
from typing import Protocol

from .segment_intervals import build_candidates_and_regions
from .pairs import intersect_and_filter_pairs
from .pair_intervals import build_intersection_intervals
from .quad_gen import generate_quads
from .utils import compact_by_mask, compact_intersection_csr_nb, seed_competition

__all__ = [
    "PolygonDetector",
    "create_polygon_detector",
    "PolygonDetectorConfig",
]


class PolygonDetector(Protocol):
    """
    Public interface (like cv::LineSegmentDetector). Keep it small and stable.
    """

    def detect(self, image: np.ndarray, lines: np.ndarray) -> npt.NDArray[np.float64]:
        """Return array of quads (4x2 float64 each) in clockwise order."""
        ...


@dataclass(frozen=True)
class PolygonDetectorConfig:
    """Configuration for polygon detection.

    - max_side_length: Maximum allowed quad side length in pixels, (default: 450 px)
    - min_side_length: Minimum allowed quad side length in pixels, (default: 20 px)
    - max_angle_deg: Upper bound for interior angles between adjacent sides, (default: 110 deg)
    - min_angle_deg: Lower bound for interior angles between adjacent sides, (default: 70 deg)
    - parallel_tolerance_deg: Tolerance for opposite-side near-parallel check, (default: 15 deg)
    - side_fill: Required fraction of supporting evidence along a side (0–1), (default: 0.65)
    - support_angle_tol_deg: Tolerance when aggregating line support around a side, (default: 30 deg)
    - band_half_width_px: Half-width of sampling band (pixels) around a side, (default: 8 px)
    - max_aspect_ratio: Max ratio of longer to shorter side of quad, (default: 6)
    - max_parallel_aspect_ratio: Max ratio of opposite sides for parallel check, (default: 1.5)
    """
    max_side_length: float = 450.0
    min_side_length: float = 25.0
    max_angle_deg: float = 105.0
    min_angle_deg: float = 75.0
    parallel_tolerance_deg: float = 15.0
    side_fill: float = 0.6
    support_angle_tol_deg: float = 30.0
    band_half_width_px: float = 8.0
    max_aspect_ratio: float = 6.0
    max_parallel_aspect_ratio: float = 1.5

    @property
    def max_angle(self) -> float:
        return np.deg2rad(self.max_angle_deg)

    @property
    def min_angle(self) -> float:
        return np.deg2rad(self.min_angle_deg)

    @property
    def parallel_tolerance(self) -> float:
        return np.deg2rad(self.parallel_tolerance_deg)

    @property
    def support_angle_tol(self) -> float:
        return np.deg2rad(self.support_angle_tol_deg)


def create_polygon_detector(config: PolygonDetectorConfig | None = None) -> PolygonDetector:
    """Create a polygon detector after validating configuration.

    Args:
        config: Optional detector configuration. Defaults are used if None.

    Returns:
        PolygonDetector: Instance implementing the detection protocol.

    Raises:
        AssertionError: If configuration values are invalid.
    """
    cfg = config or PolygonDetectorConfig()
    _validate_config(cfg)
    return PolygonDetectorImpl(cfg)


def _validate_config(cfg: PolygonDetectorConfig) -> None:
    """Validate configuration ranges and logical relations."""
    assert cfg.max_angle > cfg.min_angle, "max_angle must be greater than min_angle"
    assert 0.0 < cfg.parallel_tolerance < (
        np.pi / 2), "parallel_tolerance in (0, 90deg)"
    assert 0.0 < cfg.side_fill < 1.0, "side_fill in (0,1)"
    assert 0.0 < cfg.support_angle_tol < (
        np.pi / 2), "support_angle_tol in (0, 90deg)"
    assert cfg.band_half_width_px > 0.0
    assert cfg.max_aspect_ratio >= 1.0
    assert cfg.max_parallel_aspect_ratio >= 1.0


class PolygonDetectorImpl:

    def __init__(self, config: PolygonDetectorConfig) -> None:
        self._cfg = config

    def detect(self, image: np.ndarray, lines: np.ndarray) -> npt.NDArray[np.float64]:
        """Detect quadrilaterals from line segments.

        Args:
            image: The input image. (currently unused, but may be used for future extensions)
            lines: Array of shape (N, 4) with segments [x1, y1, x2, y2].

        Returns:
            (M, 4, 2) float64 array of quads in clockwise order.
        """
        if lines is None or lines.size == 0:
            return np.empty((0, 4, 2), np.float64)

        lines = lines if (
            lines.dtype == np.float64) else lines.astype(np.float64)
        if lines.ndim != 2 or lines.shape[1] != 4:
            raise ValueError(f"lines must be (N,4), got shape {lines.shape}")

        return self._run_detection(lines)

    def _run_detection(self, lines: np.ndarray) -> np.ndarray:
        """Pipeline: candidates → intersections → intervals → quads.

        Args:
            lines: (N, 4) float64 line segments.

        Returns:
            (M, 4, 2) float64 quadrilaterals passing geometric checks.
        """
        cfg = self._cfg

        p1s = lines[:, :2]
        p2s = lines[:, 2:4]

        N = p1s.shape[0]
        centers = (0.5 * (p1s + p2s))
        dirs = (p2s - p1s)
        lens = np.sqrt((dirs*dirs).sum(axis=1))
        dirs = dirs / (lens[:, None] + 1e-12)  # normalize

        # Build coverge interavls and viable regions for the first intersection
        ids_offsets, ids_all, \
            cov_full_offsets, U_full, V_full, \
            cov_merged_offsets, U_cov, V_cov, \
            vr_offsets, L_all, R_all = build_candidates_and_regions(
                p1s, p2s, centers, dirs, lens, cfg.band_half_width_px, cfg.support_angle_tol,
                cfg.max_side_length, cfg.side_fill
            )

        # Seed competition to select mutually supporting segment pairs
        seed_mask = seed_competition(ids_offsets, ids_all)

        pairs = np.triu_indices(N, 1)
        pairs_i = pairs[0]
        pairs_j = pairs[1]

        # Intersect pairs and filter by angle constraints,
        # as well as interval membership of the intersection withing L_all, R_all
        keep, X, Xti, Xtj = intersect_and_filter_pairs(
            centers, dirs, lens,
            pairs_i, pairs_j,
            U_full, V_full, cov_full_offsets,
            L_all, R_all, vr_offsets,
            ids_all, ids_offsets, seed_mask,
            cfg.min_angle, cfg.max_angle
        )

        # Compact arrays by mask (remove filtered-out pairs)
        pairs_i, pairs_j, Xti, Xtj, X = compact_by_mask(
            keep.astype(np.bool_), pairs_i, pairs_j, Xti, Xtj, X)

        # Build intervals for the second intersection knowing the first one
        Li, Ri, vr_offsets_i, Lj, Rj, vr_offsets_j, T_lims_i, T_lims_j, keep_mask = build_intersection_intervals(
            pairs_i, pairs_j, Xti, Xtj, lens,
            U_cov, V_cov, cov_merged_offsets,
            cfg.side_fill, cfg.max_side_length, cfg.min_side_length,
            1e-9
        )

        # Compact CSR and associated arrays for kept pairs
        (pairs_i, pairs_j,
            X, Xti, Xtj,
            Li, Ri, vr_offsets_i,
            Lj, Rj, vr_offsets_j,
            T_lims_i, T_lims_j) = compact_intersection_csr_nb(
            keep_mask,
            pairs_i, pairs_j, X, Xti, Xtj,
            vr_offsets_i, Li, Ri,
            vr_offsets_j, Lj, Rj,
            T_lims_i, T_lims_j
        )

        # Assemble quadrilaterals and apply final geometric checks
        quads = generate_quads(
            pairs_i, pairs_j,
            T_lims_i, T_lims_j,
            X, Xti, Xtj, centers, dirs,
            Li, Ri, vr_offsets_i, Lj, Rj, vr_offsets_j,
            cfg.min_angle, cfg.max_angle, cfg.min_side_length, cfg.max_side_length,
            cfg.parallel_tolerance, cfg.max_aspect_ratio, cfg.max_parallel_aspect_ratio
        )

        return quads
