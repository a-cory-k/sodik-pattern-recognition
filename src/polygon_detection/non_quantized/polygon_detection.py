
from __future__ import annotations
from enum import Enum
from functools import partial
import os
import cv2
import numpy as np
import numpy.typing as npt
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol
from line_profiler import profile
from loguru import logger
from scipy.sparse import csr_matrix

from .segment_intervals import (
    build_virtual_segments_and_coverage_intervals,
)
from .pairs import accepted_for_all_i, symmetric_pairs_from_Ai
from .pair_intervals import build_intersection_intervals
# from .quad_gen_legacy import generate_quads
from .quad_gen import generate_quads
from .refinement import extract_edge_points_with_orientation, refine_quads_with_edges
__all__ = [
    "PolygonDetector",
    "createPolygonDetector",
    "PolygonDetectorConfig",
]


class PolygonDetector(Protocol):
    """
    Public interface (like cv::LineSegmentDetector). Keep it small and stable.
    """

    def detect(
        self,
        image: np.ndarray,
        lines: np.ndarray,
        visualize: bool = False,
        visualization_output_dir: str | Path | None = None,
    ) -> npt.NDArray[np.float64]:
        """Return array of quads (4x2 float64 each) in clockwise order."""
        ...


class RefinementLevel(Enum):
    NONE = 0
    EDGE_LS = 1


@dataclass(frozen=True)
class PolygonDetectorConfig:
    """Configuration for polygon detection.

    - max_side_length: Maximum allowed quad side length in pixels, (default: 450 px)
    - min_side_length: Minimum allowed quad side length in pixels, (default: 20 px)
    - max_angle_deg: Upper bound for interior angles between adjacent sides, (default: 110 deg)
    - min_angle_deg: Lower bound for interior angles between adjacent sides, (default: 70 deg)
    - parallel_tolerance_deg: Tolerance for opposite-side near-parallel check, (default: 15 deg)
    - side_fill: Required fraction of supporting evidence along a side (0–1), (default: 0.65)
    - edge_similarity_fraction: Max allowed deviation fraction for connecting sides (score <= fraction * side length)
    - support_angle_tol_deg: Tolerance when aggregating line support around a side, (default: 30 deg)
    - band_half_width_px: Half-width of sampling band (pixels) around a side, (default: 8 px)
    - max_aspect_ratio: Max ratio of longer to shorter side of quad, (default: 6)
    - max_parallel_aspect_ratio: Max ratio of opposite sides for parallel check, (default: 1.5)
    """
    refine: RefinementLevel | int = RefinementLevel.NONE
    max_side_length: float = 450.0
    min_side_length: float = 25.0
    max_angle_deg: float = 105.0
    min_angle_deg: float = 75.0
    parallel_tolerance_deg: float = 15.0
    side_fill: float = 0.5
    average_side_fill: float = 0.7
    support_angle_tol_deg: float = 30.0
    band_half_width_px: float = 8.0
    max_aspect_ratio: float = 6.0
    max_parallel_aspect_ratio: float = 2
    edge_similarity_fraction: float = 0.1
    max_quad_area: float = 200000.0  # px^2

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
    _validate_config(cfg)
    return PolygonDetectorImpl(cfg)


def _validate_config(cfg: PolygonDetectorConfig) -> None:
    """Validate configuration ranges and logical relations."""
    assert cfg.refine in RefinementLevel, "refine must be a RefinementLevel enum value"
    assert cfg.max_angle > cfg.min_angle, "max_angle must be greater than min_angle"
    assert 0.0 < cfg.parallel_tolerance < (
        np.pi / 2), "parallel_tolerance in (0, 90deg)"
    assert 0.0 < cfg.side_fill < 1.0, "side_fill in (0,1)"
    assert 0.0 < cfg.support_angle_tol < (
        np.pi / 2), "support_angle_tol in (0, 90deg)"
    assert cfg.band_half_width_px > 0.0
    assert cfg.max_aspect_ratio >= 1.0
    assert cfg.max_parallel_aspect_ratio >= 1.0
    assert cfg.edge_similarity_fraction >= 0.0, "edge_similarity_fraction must be non-negative"


class PolygonDetectorImpl:

    def __init__(self, config: PolygonDetectorConfig) -> None:
        self._cfg = config

    def detect(
        self,
        image: np.ndarray,
        lines: np.ndarray,
        visualize: bool = False,
        visualization_output_dir: str | Path | None = None,
    ) -> npt.NDArray[np.float64]:
        """Detect quadrilaterals from line segments.

        Args:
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

        # if log is None:
        #     log = logger.bind(component="PolygonDetector")

        # if visualize and log is not None and hasattr(log, "bind"):
        #     bind_kwargs: dict[str, object] = {"viz": True}
        #     if visualization_output_dir is not None:
        #         bind_kwargs["viz_output_dir"] = str(visualization_output_dir)
        #     log = log.bind(**bind_kwargs)

        return self._run_detection(
            image,
            lines,
            visualize=visualize,
            visualization_output_dir=visualization_output_dir,
        )

    @staticmethod
    def _draw_quad(image, quad):
        if image.ndim == 2:
            canvas = cv2.cvtColor(image.copy(), cv2.COLOR_GRAY2BGR)
        else:
            canvas = image.copy()

        for i in range(4):
            p1 = quad[i]
            p2 = quad[(i + 1) % 4]
            cv2.line(canvas, (int(p1[0]), int(p1[1])),
                     (int(p2[0]), int(p2[1])), (0, 255, 0), 1)

        return canvas

    @staticmethod
    def _clamp_point_to_image(image: np.ndarray, x: float, y: float) -> tuple[int, int]:
        h, w = image.shape[:2]
        x_clamped = int(np.clip(x, 0, w - 1))
        y_clamped = int(np.clip(y, 0, h - 1))
        return x_clamped, y_clamped

    @staticmethod
    def _draw_clipped_line(
        image: np.ndarray,
        p1: np.ndarray | tuple[float, float],
        p2: np.ndarray | tuple[float, float],
        *,
        color: tuple[int, int, int],
        thickness: int,
    ) -> None:
        if image.ndim != 3:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

        h, w = image.shape[:2]
        rect = (0, 0, w, h)
        x1, y1 = int(round(float(p1[0]))), int(round(float(p1[1])))
        x2, y2 = int(round(float(p2[0]))), int(round(float(p2[1])))
        ok, cp1, cp2 = cv2.clipLine(rect, (x1, y1), (x2, y2))
        if ok:
            cv2.line(image, cp1, cp2, color, thickness)

    @staticmethod
    def _draw_line(image, *, p1, p2, color=(0, 255, 0)):
        if image.ndim != 3:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        PolygonDetectorImpl._draw_clipped_line(
            image,
            p1,
            p2,
            color=color,
            thickness=1,
        )
        return image

    @staticmethod
    def _draw_line_intervals(image, p1, p2, center, direction, U, V):
        if image.ndim != 3:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        for k in range(U.size):
            t0 = U[k]
            t1 = V[k]
            ip1 = center + t0 * direction
            ip2 = center + t1 * direction
            PolygonDetectorImpl._draw_clipped_line(
                image,
                ip1,
                ip2,
                color=(255, 0, 0),
                thickness=1,
            )
        PolygonDetectorImpl._draw_clipped_line(
            image,
            p1,
            p2,
            color=(0, 255, 0),
            thickness=1,
        )
        cv2.circle(image, (int(center[0]), int(center[1])), 3, (0, 0, 255), -1)
        return image

    @staticmethod
    def _draw_line_pair(image, *, p1_a, p2_a, p1_b, p2_b, intersection):
        if image.ndim != 3:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        PolygonDetectorImpl._draw_clipped_line(
            image,
            p1_a,
            p2_a,
            color=(0, 255, 0),
            thickness=1,
        )
        PolygonDetectorImpl._draw_clipped_line(
            image,
            p1_b,
            p2_b,
            color=(255, 0, 0),
            thickness=1,
        )
        cv2.circle(image, (int(intersection[0]), int(
            intersection[1])), 3, (0, 0, 255), -1)
        return image

    @staticmethod
    def _draw_pair_second_intervals(image, *,
                                    p1_a, p2_a, center_a, direction_a, U_a, V_a,
                                    p1_b, p2_b, center_b, direction_b, U_b, V_b,
                                    intersection):
        if image.ndim != 3:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

        for t0, t1 in zip(U_a, V_a):
            ip1 = center_a + t0 * direction_a
            ip2 = center_a + t1 * direction_a
            PolygonDetectorImpl._draw_clipped_line(
                image,
                ip1,
                ip2,
                color=(255, 0, 0),
                thickness=2,
            )

        for t0, t1 in zip(U_b, V_b):
            ip1 = center_b + t0 * direction_b
            ip2 = center_b + t1 * direction_b
            PolygonDetectorImpl._draw_clipped_line(
                image,
                ip1,
                ip2,
                color=(255, 0, 0),
                thickness=2,
            )

        PolygonDetectorImpl._draw_clipped_line(
            image,
            p1_a,
            p2_a,
            color=(0, 255, 0),
            thickness=1,
        )
        PolygonDetectorImpl._draw_clipped_line(
            image,
            p1_b,
            p2_b,
            color=(255, 165, 0),
            thickness=1,
        )
        cv2.circle(image, (int(intersection[0]), int(intersection[1])),
                   3, (0, 0, 255), -1)
        return image

    @staticmethod
    def _draw_lines_from_vectors(image, *, dirs, lens, centers, color):
        empty = np.zeros((image.shape[0], image.shape[1], 3), dtype=np.uint8)
        for i in range(dirs.shape[0]):
            dir = dirs[i]
            hlen = 0.5 * lens[i]
            center = centers[i]
            p1 = center - hlen * dir
            p2 = center + hlen * dir
            PolygonDetectorImpl._draw_clipped_line(
                empty,
                p1,
                p2,
                color=color,
                thickness=1,
            )
        return empty

    @staticmethod
    def _draw_lines_from_ranked_modes(
        image,
        *,
        centers,
        mode_offsets,
        mode_dirs,
        mode_lens,
        rank,
        color,
    ):
        empty = np.zeros((image.shape[0], image.shape[1], 3), dtype=np.uint8)
        drawn = 0
        n = centers.shape[0]
        for i in range(n):
            a = int(mode_offsets[i])
            b = int(mode_offsets[i + 1])
            if (b - a) <= rank:
                continue

            idx = a + rank
            direction = mode_dirs[idx]
            hlen = 0.5 * mode_lens[idx]
            center = centers[i]
            p1 = center - hlen * direction
            p2 = center + hlen * direction
            PolygonDetectorImpl._draw_clipped_line(
                empty,
                p1,
                p2,
                color=color,
                thickness=1,
            )
            drawn += 1
        return empty, drawn

    @profile
    def _run_detection(
        self,
        image: np.ndarray,
        lines: np.ndarray,
        visualize: bool = False,
        visualization_output_dir: str | Path | None = None,
    ) -> np.ndarray:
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
        logger.info(f"Detecting polygons from {N} line segments")

        centers = (0.5 * (p1s + p2s))
        dirs = (p2s - p1s)
        lens = np.sqrt((dirs*dirs).sum(axis=1))
        dirs = dirs / (lens[:, None] + 1e-12)  # normalize
        centers_parent = centers
        viz_root: Path | None = None
        ranked_dir: Path | None = None
        coverage_dir: Path | None = None
        viable_dir: Path | None = None
        line_overlay_dir: Path | None = None
        pairs_dir: Path | None = None
        second_stage_pairs_dir: Path | None = None
        original: np.ndarray | None = None
        original_lines_bw: np.ndarray | None = None

        if visualize:
            assert visualization_output_dir is not None, "visualization_output_dir must be provided when visualize=True"
            viz_root = Path(visualization_output_dir)

            ranked_dir = viz_root / "lines_orientations_ranked"
            coverage_dir = viz_root / "coverage_intervals"
            viable_dir = viz_root / "viable_regions"
            line_overlay_dir = viz_root / "line_id_overlays"
            ranked_dir.mkdir(parents=True, exist_ok=True)
            coverage_dir.mkdir(parents=True, exist_ok=True)
            viable_dir.mkdir(parents=True, exist_ok=True)
            line_overlay_dir.mkdir(parents=True, exist_ok=True)

            empty = np.zeros(image.shape, dtype=np.uint8)

            original_lines_bw = self._draw_lines_from_vectors(
                empty, dirs=dirs, lens=lens, centers=centers, color=(255, 255, 255))
            cv2.imwrite(str(ranked_dir / "rank_0_original.png"),
                        original_lines_bw)
            cv2.imwrite(str(line_overlay_dir / "rank_0_original.png"),
                        original_lines_bw)

        # # Build virtual segments and coverage intervals first.
        # sweep_debug_enabled = os.getenv("SODIK_SWEEP_DEBUG", "0").strip().lower() in {
        #     "1", "true", "yes", "on"
        # }
        # sweep_debug_segment_raw = os.getenv(
        #     "SODIK_SWEEP_DEBUG_SEGMENT",
        #     os.getenv("SODIK_DEBUG_SEGMENT", "-1"),
        # )
        # try:
        #     sweep_debug_segment = int(sweep_debug_segment_raw)
        # except (TypeError, ValueError):
        #     sweep_debug_segment = -1
        logger.debug("Building virtual segments and coverage intervals")
        dirs, lens, \
            mode_offsets, mode_parent, mode_rank, centers, \
            U_cov, V_cov, cov_merged_offsets, \
            vr_offsets, L_all, R_all, \
            support_indices, support_offsets = build_virtual_segments_and_coverage_intervals(
                p1s,
                p2s,
                centers,
                dirs,
                lens,
                mode_k=1,
                band_half_w=cfg.band_half_width_px,
                angle_tol=cfg.support_angle_tol,
                max_side_len=cfg.max_side_length,
                side_fill_percent=cfg.side_fill,
                eps=1e-9,
            )

        p1s = centers - 0.5 * lens[:, None] * dirs
        p2s = centers + 0.5 * lens[:, None] * dirs

        normals = np.array([-dirs[:, 1], dirs[:, 0]]).T
        M = p1s.shape[0]
        logger.debug(f"Virtual segments and coverage intervals built: M={M}")

        # for seg_idx in range(N):
        #     logger.debug(
        #         f"Mode {seg_idx}: parent={mode_parent[seg_idx]}, support indicies: {support_indices[support_offsets[seg_idx]:support_offsets[seg_idx+1]]}")

        if visualize:
            assert ranked_dir is not None
            assert coverage_dir is not None
            assert viable_dir is not None
            assert line_overlay_dir is not None
            assert viz_root is not None
            assert original_lines_bw is not None
            original = original_lines_bw.copy()
            pairs_dir = viz_root / "pairs"
            second_stage_pairs_dir = viz_root / "pairs_second_stage"
            pairs_dir.mkdir(parents=True, exist_ok=True)
            second_stage_pairs_dir.mkdir(parents=True, exist_ok=True)

            parent_count = centers_parent.shape[0]
            for line_id in range(parent_count):
                line_img = original_lines_bw.copy()
                p1 = lines[line_id, :2]
                p2 = lines[line_id, 2:4]
                self._draw_clipped_line(
                    line_img,
                    p1,
                    p2,
                    color=(0, 255, 0),
                    thickness=1,
                )
                a_mode = int(mode_offsets[line_id])
                b_mode = int(mode_offsets[line_id + 1])
                mode_label = ",".join(str(idx)
                                      for idx in range(a_mode, b_mode))
                cv2.imwrite(
                    str(line_overlay_dir /
                        f"line_{line_id}_({mode_label}).png"),
                    line_img,
                )

            rank = 0
            while True:
                rank_image, drawn = self._draw_lines_from_ranked_modes(
                    image,
                    centers=centers_parent,
                    mode_offsets=mode_offsets,
                    mode_dirs=dirs,
                    mode_lens=lens,
                    rank=rank,
                    color=(255, 255, 255),
                )
                if drawn == 0:
                    break
                cv2.imwrite(
                    str(ranked_dir / f"rank_{rank + 1:02d}.png"), rank_image)
                rank += 1

            for v in range(M):
                parent_i = int(mode_parent[v])
                rank_i = int(mode_rank[v])
                mode_half_len = 0.5 * float(lens[v])
                mode_start = centers[v] - mode_half_len * dirs[v]
                mode_end = centers[v] + mode_half_len * dirs[v]

                a_cov = int(cov_merged_offsets[v])
                b_cov = int(cov_merged_offsets[v + 1])
                Uc = U_cov[a_cov:b_cov]
                Vc = V_cov[a_cov:b_cov]
                cov_img = original_lines_bw.copy()
                self._draw_clipped_line(
                    cov_img,
                    mode_start,
                    mode_end,
                    color=(255, 255, 255),
                    thickness=1,
                )
                for k in range(Uc.size):
                    p_start = centers[v] + Uc[k] * dirs[v]
                    p_end = centers[v] + Vc[k] * dirs[v]
                    self._draw_clipped_line(
                        cov_img,
                        p_start,
                        p_end,
                        color=(0, 255, 0),
                        thickness=4,
                    )
                cv2.imwrite(
                    str(coverage_dir / f"v{v}_p{parent_i}_r{rank_i}.png"),
                    cov_img,
                )

                a_vr = int(vr_offsets[v])
                b_vr = int(vr_offsets[v + 1])
                Lv = L_all[a_vr:b_vr]
                Rv = R_all[a_vr:b_vr]
                vr_img = original_lines_bw.copy()
                self._draw_clipped_line(
                    vr_img,
                    mode_start,
                    mode_end,
                    color=(255, 255, 255),
                    thickness=1,
                )
                for k in range(Lv.size):
                    p_start = centers[v] + Lv[k] * dirs[v]
                    p_end = centers[v] + Rv[k] * dirs[v]
                    self._draw_clipped_line(
                        vr_img,
                        p_start,
                        p_end,
                        color=(255, 0, 0),
                        thickness=3,
                    )
                cv2.imwrite(
                    str(viable_dir / f"v{v}_p{parent_i}_r{rank_i}.png"),
                    vr_img,
                )

        rowptr_acc, cols_acc, ti_acc, tj_acc = accepted_for_all_i(
            p1s, p2s, centers, dirs, normals, lens,
            support_indices, support_offsets,
            L_all, R_all, vr_offsets,
            mode_parent,
            cfg.band_half_width_px,
            cfg.support_angle_tol,
            cfg.max_angle,
            cfg.min_angle
        )

        logger.debug(
            f"Accepted line pairs for intersection: {cols_acc.size} candidates")

        pairs_i, pairs_j, Xti, Xtj, inverse_pair_offsets, inverse_pair_ids, inverse_side_ids = symmetric_pairs_from_Ai(
            rowptr_acc, cols_acc, ti_acc, tj_acc)

        logger.debug(
            f"Filtered pairs symmetrically non-blocking: {pairs_i.shape[0]}")
        # logger.debug(f"N: {N}, M: {M}, Accepted pairs: {pairs_i.shape[0]}")

        X = np.empty((pairs_i.shape[0], 2), np.float64)
        for k in range(pairs_i.shape[0]):
            i = pairs_i[k]
            j = pairs_j[k]
            # logger.debug(
            #     f"Acceptect pair {k}: ({i}, {j}) orig({mode_parent[i]}, {mode_parent[j]})")
            intersection = centers[i] + Xti[k] * dirs[i]
            X[k] = intersection
            if visualize:
                assert original is not None
                assert pairs_dir is not None
                pair_image = self._draw_line_pair(original.copy(), p1_a=p1s[i], p2_a=p2s[i],
                                                  p1_b=p1s[j], p2_b=p2s[j], intersection=intersection)
                cv2.imwrite(
                    str(pairs_dir /
                        f"pair_v{i}_v{j}_p{int(mode_parent[i])}_p{int(mode_parent[j])}.png"),
                    pair_image,
                )

        if visualize:
            assert original is not None
            assert viz_root is not None
            intersections_img = original.copy()
            n_intersections = X.shape[0]
            for k in range(n_intersections):
                i = pairs_i[k]
                j = pairs_j[k]
                d1x = float(dirs[i, 0])
                d1y = float(dirs[i, 1])
                d2x = float(dirs[j, 0])
                d2y = float(dirs[j, 1])

                # Align orientation before averaging so opposite directions do not cancel.
                if d1x * d2x + d1y * d2y < 0.0:
                    d2x = -d2x
                    d2y = -d2y

                ax = d1x + d2x
                ay = d1y + d2y
                if abs(ax) + abs(ay) < 1e-12:
                    ax = d1x
                    ay = d1y

                angle = np.arctan2(ay, ax)
                if angle < 0.0:
                    angle += np.pi
                if angle >= np.pi:
                    angle -= np.pi

                hue = int((angle / np.pi) * 179.0)
                hsv = np.array([[[hue, 255, 255]]], dtype=np.uint8)
                bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0]
                cx = int(round(float(X[k, 0])))
                cy = int(round(float(X[k, 1])))
                cv2.circle(
                    intersections_img,
                    (cx, cy),
                    1,
                    (int(bgr[0]), int(bgr[1]), int(bgr[2])),
                    -1,
                    lineType=cv2.LINE_AA,
                )
            cv2.imwrite(
                str(viz_root / "intersections_multicolored.png"),
                intersections_img,
            )

        # Build intervals for the second intersection knowing the first one
        Li, Ri, vr_offsets_i, Lj, Rj, vr_offsets_j = build_intersection_intervals(
            pairs_i, pairs_j, Xti, Xtj, lens,
            U_cov, V_cov, cov_merged_offsets,
            cfg.side_fill, cfg.max_side_length, cfg.min_side_length,
            1e-9
        )

        if visualize:
            assert original is not None
            assert second_stage_pairs_dir is not None
            for k in range(pairs_i.shape[0]):
                i = pairs_i[k]
                j = pairs_j[k]
                Li_pair = Li[vr_offsets_i[k]:vr_offsets_i[k+1]]
                Ri_pair = Ri[vr_offsets_i[k]:vr_offsets_i[k+1]]
                Lj_pair = Lj[vr_offsets_j[k]:vr_offsets_j[k+1]]
                Rj_pair = Rj[vr_offsets_j[k]:vr_offsets_j[k+1]]
                second_stage_image = self._draw_pair_second_intervals(
                    original.copy(),
                    p1_a=p1s[i],
                    p2_a=p2s[i],
                    center_a=centers[i],
                    direction_a=dirs[i],
                    U_a=Li_pair,
                    V_a=Ri_pair,
                    p1_b=p1s[j],
                    p2_b=p2s[j],
                    center_b=centers[j],
                    direction_b=dirs[j],
                    U_b=Lj_pair,
                    V_b=Rj_pair,
                    intersection=X[k],
                )
                cv2.imwrite(
                    str(second_stage_pairs_dir /
                        f"pair_v{i}_v{j}_p{int(mode_parent[i])}_p{int(mode_parent[j])}_second_stage_intervals.png"),
                    second_stage_image,
                )

        # if os.getenv("SODIK_FAIL_TEST") == "1":
        #     assert False, "Intentional failure for testing visualization of failed cases"

        def find_mutual_virtual_supports(support_offsets, support_indices, mode_parent, M, N):
            # 1. Build the M x N Support Matrix (S)
            data_S = np.ones(len(support_indices), dtype=np.int8)
            S = csr_matrix(
                (data_S, support_indices, support_offsets), shape=(M, N))

            # 2. Build the M x N Parent Matrix (P)
            row_P = np.arange(M)
            col_P = mode_parent  # The original segment ID for each virtual segment
            data_P = np.ones(M, dtype=np.int8)
            P = csr_matrix((data_P, (row_P, col_P)), shape=(M, N))

            # 3. Map Virtual supports to Virtual targets
            E = S.dot(P.T)

            # 4. Find mutuals
            mutual_matrix = E.multiply(E.T)
            mutual_rows, mutual_cols = mutual_matrix.nonzero()

            # Filter for upper triangle to avoid duplicates
            # We are not including self support, because it's not in the support indicies
            # we are adding that afterwards.
            mask = mutual_rows < mutual_cols
            return mutual_rows[mask], mutual_cols[mask]

        logger.debug("Finding mutual virtual supports for quad assembly")
        mutual_rows, mutual_cols = find_mutual_virtual_supports(
            support_offsets, support_indices, mode_parent, M, N)

        # Create self-edges: [0, 1, 2... M]
        self_edges = np.arange(M, dtype=np.int32)

        # Append them to your existing mutual arrays
        mutual_rows = np.concatenate([mutual_rows, self_edges])
        mutual_cols = np.concatenate([mutual_cols, self_edges])

        # logger.debug(
        #     "Mutual virtual support edges generated: {}",
        #     mutual_rows.shape[0],
        # )
        # for e_idx in range(mutual_rows.shape[0]):
        #     logger.debug(
        #         "Mutual support edge: {} -- {}",
        #         int(mutual_rows[e_idx]),
        #         int(mutual_cols[e_idx]),
        #     )
        logger.debug(
            f"Mutual virtual support edges generated: {mutual_rows.shape[0]} total (including self-edges)"
        )

        # Assemble quadrilaterals and apply final geometric checks
        quads, quad_pairs = generate_quads(mutual_rows, mutual_cols,
                                           inverse_pair_offsets, inverse_pair_ids, inverse_side_ids,
                                           pairs_i, pairs_j,
                                           X, Xti, Xtj,
                                           centers, dirs,
                                           U_cov, V_cov, cov_merged_offsets,
                                           Li, Ri, vr_offsets_i,
                                           Lj, Rj, vr_offsets_j,
                                           M,
                                           cfg.min_side_length, cfg.max_side_length,
                                           cfg.average_side_fill)
        logger.debug(f"Generated quads: {quads.shape[0]}")

        # quads = generate_quads(
        #     pairs_i, pairs_j,
        #     X, Xti, Xtj,
        #     centers, dirs,
        #     U_cov, V_cov, cov_merged_offsets,
        #     Li, Ri, vr_offsets_i,
        #     Lj, Rj, vr_offsets_j,
        #     cfg.min_side_length, cfg.max_side_length, cfg.edge_similarity_fraction,
        #     cfg.band_half_width_px, cfg.parallel_tolerance, cfg.average_side_fill,
        #     cfg.max_aspect_ratio, cfg.max_parallel_aspect_ratio, cfg.max_quad_area,
        # )

        if cfg.refine == RefinementLevel.EDGE_LS or cfg.refine == RefinementLevel.EDGE_LS.value:
            # log.info("Refining detected quads with edge line segments")
            edge_points, edge_tangents, edge_strength = extract_edge_points_with_orientation(
                image)
            if edge_points.shape[0] == 0:
                return quads

            quads = refine_quads_with_edges(
                image,
                quads,
                edge_points,
                edge_tangents,
                edge_strength,
                margin=cfg.band_half_width_px,
                orientation_threshold_deg=cfg.support_angle_tol_deg,
                distance_threshold=cfg.band_half_width_px,
            )

        if visualize:
            assert viz_root is not None
            quad_dir = viz_root / "quadrilaterals"
            os.makedirs(quad_dir, exist_ok=True)
            for idx, quad in enumerate(quads):
                assert original is not None
                quad_image = self._draw_quad(
                    original.copy(),
                    quad
                )
                cv2.imwrite(
                    str(quad_dir /
                        f"final_quad_{idx}_({quad_pairs[idx][0]},{quad_pairs[idx][1]},{quad_pairs[idx][2]},{quad_pairs[idx][3]}).png"),
                    quad_image,
                )

        return quads
