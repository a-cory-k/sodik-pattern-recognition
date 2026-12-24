
from __future__ import annotations
from enum import Enum
import os
import cv2
import numpy as np
import numpy.typing as npt
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol
from line_profiler import profile
import time
from loguru import logger


from visualize import *
from .corner_detection import *
from .corner_detection_inverted import *

from .fast_corner_detection import *
from .butterfly_tables import *
from .direction_response import *
from .region_rasterization import *
from .region_generation import *
from .connecting_intervals import *
from .quads import *
from .polygon_detection import PolygonDetectorConfig

__all__ = [
    "PolygonDetector",
    "createPolygonDetector",
]


def _draw_butterfly_interval_table_pngs(
    output_dir: Path,
    length_values: np.ndarray,
    x_min_bins: np.ndarray,
    y_min_bins: np.ndarray,
    x_sizes: np.ndarray,
    y_sizes: np.ndarray,
    bases: np.ndarray,
    piece_count: np.ndarray,
    angle_start: np.ndarray,
    angle_end: np.ndarray,
    radial_start: np.ndarray,
    radial_end: np.ndarray,
    permitted: np.ndarray | None = None,
) -> None:
    table_dir = output_dir / "butterfly_interval_tables"
    os.makedirs(table_dir, exist_ok=True)

    region_names = ("center", "right", "left")
    region_colors = (
        (220, 248, 224),  # center: green tint
        (214, 235, 255),  # right wing: orange/blue-safe tint in BGR
        (250, 224, 250),  # left wing: magenta tint
    )
    region_text_colors = (
        (20, 90, 35),
        (20, 70, 130),
        (110, 35, 110),
    )
    max_image_side = 32760
    target_cell_w = 58
    target_cell_h = 26
    min_cell_w = 12
    min_cell_h = 12
    header_w = 42
    header_h = 32

    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.22
    font_thickness = 1

    def put_fit_text(
        img: np.ndarray,
        text: str,
        origin: tuple[int, int],
        max_w: int,
        color: tuple[int, int, int],
        scale: float = font_scale,
    ) -> None:
        if max_w <= 4:
            return

        draw_text = text
        (text_w, _), _ = cv2.getTextSize(
            draw_text, font, scale, font_thickness)
        if text_w > max_w:
            while len(draw_text) > 1:
                candidate = draw_text[:-1]
                (candidate_w, _), _ = cv2.getTextSize(
                    candidate + ".", font, scale, font_thickness)
                if candidate_w <= max_w:
                    draw_text = candidate + "."
                    break
                draw_text = candidate
            else:
                return

        cv2.putText(
            img,
            draw_text,
            origin,
            font,
            scale,
            color,
            font_thickness,
            cv2.LINE_AA,
        )

    for li, length_value in enumerate(length_values):
        x_size = int(x_sizes[li])
        y_size = int(y_sizes[li])
        x_min = int(x_min_bins[li])
        y_min = int(y_min_bins[li])
        region_size = x_size * y_size
        base = int(bases[li])

        cell_w = min(target_cell_w, max(
            min_cell_w, (max_image_side - header_w - 1) // max(1, x_size)))
        cell_h = min(target_cell_h, max(
            min_cell_h, (max_image_side - header_h - 1) // max(1, y_size)))
        draw_cell_text = cell_w >= 34 and cell_h >= 20

        image_w = header_w + x_size * cell_w + 1
        image_h = header_h + y_size * cell_h + 1
        if image_w > max_image_side or image_h > max_image_side:
            logger.warning(
                "Butterfly interval table visualization is too large to draw "
                f"for length={length_value:.2f}: {image_w}x{image_h}"
            )
            continue

        img = np.full((image_h, image_w, 3), 245, dtype=np.uint8)

        title = (
            f"L={length_value:.2f} x[{x_min},{x_min + x_size - 1}] "
            f"y[{y_min},{y_min + y_size - 1}]"
        )
        put_fit_text(img, title, (6, 20), image_w - 330, (20, 20, 20), 0.45)

        legend_x = max(6, image_w - 300)
        for region_id, region_name in enumerate(region_names):
            lx = legend_x + region_id * 98
            cv2.rectangle(
                img,
                (lx, 8),
                (lx + 14, 22),
                region_colors[region_id],
                -1,
            )
            cv2.rectangle(
                img, (lx, 8), (lx + 14, 22), (120, 120, 120), 1)
            put_fit_text(
                img,
                f"R{region_id} {region_name}",
                (lx + 18, 21),
                76,
                (20, 20, 20),
                0.32,
            )

        label_stride_x = max(1, int(np.ceil(28 / max(1, cell_w))))
        label_stride_y = max(1, int(np.ceil(16 / max(1, cell_h))))

        for xi in range(x_size):
            if xi % label_stride_x != 0:
                continue
            label = str(x_min + xi)
            x = header_w + xi * cell_w + 1
            put_fit_text(
                img,
                label,
                (x, header_h - 7),
                max(6, cell_w * label_stride_x - 2),
                (70, 70, 70),
                0.28,
            )

        for yi in range(y_size):
            if yi % label_stride_y != 0:
                continue
            label = str(y_min + yi)
            y = header_h + yi * cell_h + min(cell_h - 2, 12)
            put_fit_text(
                img,
                label,
                (4, y),
                header_w - 6,
                (70, 70, 70),
                0.28,
            )

        for yi in range(y_size):
            for xi in range(x_size):
                x0 = header_w + xi * cell_w
                y0 = header_h + yi * cell_h
                x1 = x0 + cell_w
                y1 = y0 + cell_h

                active_regions = 0
                permitted_empty_regions = 0
                active_entry_idx = -1
                active_region_id = -1
                for region_id in range(3):
                    entry_idx = base + region_id * region_size + yi * x_size + xi
                    if int(piece_count[entry_idx]) > 0:
                        active_regions += 1
                        active_entry_idx = entry_idx
                        active_region_id = region_id
                    elif permitted is not None and int(permitted[entry_idx]) > 0:
                        permitted_empty_regions += 1

                if active_regions == 0:
                    fill_color = (225, 225, 255) if permitted_empty_regions > 0 else (
                        232, 232, 232)
                elif active_regions == 1:
                    fill_color = region_colors[active_region_id]
                else:
                    fill_color = (175, 175, 255)

                cv2.rectangle(img, (x0, y0), (x1, y1), fill_color, -1)

                if draw_cell_text and active_regions > 1:
                    put_fit_text(
                        img,
                        "overlap",
                        (x0 + 3, y0 + min(cell_h - 4, 16)),
                        cell_w - 6,
                        (0, 0, 180),
                        0.24,
                    )
                elif draw_cell_text and active_regions == 1:
                    entry_idx = active_entry_idx
                    n_pieces = int(piece_count[entry_idx])
                    if n_pieces == 1:
                        angle_text = (
                            f"{np.rad2deg(angle_start[entry_idx, 0]):.0f},"
                            f"{np.rad2deg(angle_end[entry_idx, 0]):.0f}"
                        )
                        radial_text = (
                            f"{radial_start[entry_idx, 0]:.0f},"
                            f"{radial_end[entry_idx, 0]:.0f}"
                        )
                    else:
                        angle_text = (
                            f"{np.rad2deg(angle_start[entry_idx, 0]):.0f},"
                            f"{np.rad2deg(angle_end[entry_idx, 0]):.0f};"
                            f"{np.rad2deg(angle_start[entry_idx, 1]):.0f},"
                            f"{np.rad2deg(angle_end[entry_idx, 1]):.0f}"
                        )
                        radial_text = (
                            f"{radial_start[entry_idx, 0]:.0f},"
                            f"{radial_end[entry_idx, 0]:.0f};"
                            f"{radial_start[entry_idx, 1]:.0f},"
                            f"{radial_end[entry_idx, 1]:.0f}"
                        )

                    text_x = x0 + 3
                    put_fit_text(
                        img,
                        angle_text,
                        (text_x, y0 + 10),
                        cell_w - 6,
                        region_text_colors[active_region_id],
                    )
                    put_fit_text(
                        img,
                        radial_text,
                        (text_x, y1 - 3),
                        cell_w - 6,
                        region_text_colors[active_region_id],
                    )

                grid_color = (190, 190, 190) if cell_w >= 24 else (
                    205, 205, 205)
                cv2.rectangle(img, (x0, y0), (x1, y1), grid_color, 1)

                if active_regions > 1:
                    cv2.rectangle(img, (x0 + 1, y0 + 1),
                                  (x1 - 1, y1 - 1), (0, 0, 220), 1)

        safe_length = str(f"{length_value:.2f}").replace(".", "p")
        filename = f"len_{li:03d}_{safe_length}_all_regions.png"
        path = table_dir / filename
        if not cv2.imwrite(str(path), img):
            logger.warning(
                f"Failed to write butterfly interval table PNG: {path}")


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

        return self._run_detection(
            image,
            lines,
            visualize=visualize,
            visualization_output_dir=visualization_output_dir,
        )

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
        h, w = image.shape[:2]
        qs = cfg.quantization_step_px

        p1s = lines[:, :2]
        p2s = lines[:, 2:4]
        dirs = p2s - p1s
        centers = 0.5 * (p1s + p2s)
        lens = np.linalg.norm(dirs, axis=1)
        dirs = dirs / lens[:, np.newaxis]
        normals = np.empty_like(dirs)
        normals[:, 0] = -dirs[:, 1]
        normals[:, 1] = dirs[:, 0]
        N = lines.shape[0]
        logger.debug(f"Detecting polygons from {N} line segments")

        quads = np.empty((0, 4, 2), dtype=np.float64)
        vis_image: np.ndarray | None = None
        vis_output_dir: Path | None = None

        viable_region_generation_ms = time.perf_counter()
        polys, \
            offsets, \
            hit_segment_ids, \
            hit_interval_counts, \
            hit_angle_s1, \
            hit_angle_e1, \
            hit_angle_s2, \
            hit_angle_e2, \
            hit_min_dist, \
            hit_max_dist = generate_salient_segment_regions(p1s, p2s,
                                                            dirs, normals, centers, lens,
                                                            cfg.support_angle_tol,
                                                            cfg.band_half_width_px,
                                                            cfg.max_side_length
                                                            )

        sweep_hit_events_and_score_viable_regions(lens, offsets, hit_interval_counts,
                                                  hit_angle_s1, hit_angle_e1, hit_angle_s2, hit_angle_e2, hit_min_dist, hit_max_dist, cfg.min_side_fill, cfg.min_side_length, cfg.max_side_length)

        logger.debug(
            f"{(time.perf_counter() - viable_region_generation_ms) * 1000:.2f} ms -- Viable region generation.")
        # if visualize:
        #     assert visualization_output_dir is not None, "visualization_output_dir must be provided when visualize=True"
        #     vis_output_dir = Path(visualization_output_dir)
        #     os.makedirs(vis_output_dir, exist_ok=True)
        #     vis_image = np.zeros((h, w, 3), dtype=np.uint8)
        #     for line in lines:
        #         draw_line(line, vis_image, color=(255, 255, 255), width=1)
        #     # if DEBUG and DEBUGGED_CELL is not None:
        #     #     cell_x, cell_y = DEBUGGED_CELL
        #     #     vis_image = cv2.circle(
        #     #         vis_image,
        #     #         (round(cell_x * qs + qs // 2),
        #     #          round(cell_y * qs + qs // 2)),
        #     #         1,
        #     #         color=(0, 0, 255), thickness=-1
        #     #     )
        #     visualize_line_segment_indices(
        #         vis_image,
        #         vis_output_dir / "line_segment_indices.png",
        #         p1s,
        #         p2s,
        #     )

        # polys_not_expanded = np.empty((N, 3, 4, 2), dtype=np.float64)
        # polys_expanded = np.empty((N, 3, 4, 2), dtype=np.float64)

        # fill_all_butterfly_quads(
        #     centers,
        #     dirs,
        #     normals,
        #     lens,
        #     cfg.band_half_width_px,
        #     cfg.max_side_length,
        #     cfg.support_angle_tol,
        #     0,
        #     polys_not_expanded,
        # )

        # region_generation_start = time.perf_counter()
        # fill_all_butterfly_quads(
        #     centers,
        #     dirs,
        #     normals,
        #     lens,
        #     cfg.band_half_width_px,
        #     cfg.max_side_length,
        #     cfg.support_angle_tol,
        #     0.5 * qs,
        #     polys_expanded,
        # )
        # logger.debug(
        #     f"Butterfly quad generation took {(time.perf_counter() - region_generation_start) * 1000:.2f} ms")

        # if visualize:
        #     assert vis_image is not None
        #     assert vis_output_dir is not None
        #     empty_vis = vis_image.copy()
        #     for poly in polys_not_expanded.reshape(-1, 4, 2):
        #         draw_polygon(poly, empty_vis, color=(0, 255, 0))
        #     cv2.imwrite(str(vis_output_dir / "butterfly_quads.png"), empty_vis)

        # region_hit_start = time.perf_counter()
        # offsets, hit_segment_ids, hit_region_ids, counts = build_cell_hit_csr_from_butterfly_quads(
        #     w, h, qs, polys_expanded)
        # logger.debug(
        #     f"Cell hit building took {(time.perf_counter() - region_hit_start) * 1000:.2f} ms")

        # logger.debug(
        #     f"Average hits per cell: {counts.mean():.2f}, max hits in a cell: {counts.max()}, total hits: {counts.sum()}")

        # if visualize:
        #     assert vis_image is not None
        #     assert vis_output_dir is not None
        #     empty_vis = np.zeros_like(vis_image)

        #     n_x = int(round(w / qs))
        #     n_y = int(round(h / qs))
        #     colors = {
        #         0: (0, 255, 0),      # central band: green
        #         1: (0, 165, 255),    # right wing: orange
        #         2: (255, 0, 255),    # left wing: magenta
        #     }

        #     for cell_idx in range(n_x * n_y):
        #         start = offsets[cell_idx]
        #         end = offsets[cell_idx + 1]

        #         yi = cell_idx // n_x
        #         xi = cell_idx - yi * n_x

        #         x0 = int(np.floor(xi * qs))
        #         y0 = int(np.floor(yi * qs))
        #         x1 = int(np.floor((xi + 1) * qs))
        #         y1 = int(np.floor((yi + 1) * qs))

        #         if x1 <= x0:
        #             x1 = x0 + 1
        #         if y1 <= y0:
        #             y1 = y0 + 1

        #         if x0 < 0:
        #             x0 = 0
        #         if y0 < 0:
        #             y0 = 0
        #         if x1 > w:
        #             x1 = int(w)
        #         if y1 > h:
        #             y1 = int(h)

        #         if start == end:
        #             cv2.rectangle(
        #                 empty_vis,
        #                 (x0, y0),
        #                 (x1 - 1, y1 - 1),
        #                 (100, 0, 0),
        #                 thickness=-1,
        #             )
        #             continue

        #         region_id = int(hit_region_ids[start])
        #         color = colors.get(region_id, (255, 255, 255))

        #         cv2.rectangle(
        #             empty_vis,
        #             (x0, y0),
        #             (x1 - 1, y1 - 1),
        #             color,
        #             thickness=-1,
        #         )

        #     for line in lines:
        #         draw_line(line, empty_vis, color=(255, 255, 255), width=1)
        #     for poly in polys_not_expanded.reshape(-1, 4, 2):
        #         draw_polygon(poly, empty_vis, color=(0, 255, 0))

        #     cv2.imwrite(str(vis_output_dir / "cell_hits.png"), empty_vis)

        # # logger.debug(
        # #     f"Segment lengths: avg={lens.mean():.2f}, min={lens.min():.2f}, max={lens.max():.2f}")
        # # butterflies_start = time.perf_counter()

        # # length_values = np.arange(
        # #     np.floor(lens.min()),
        # #     np.ceil(lens.max()) + 2.0,
        # #     2.0,
        # #     dtype=np.float64,
        # # )

        # # table_quantization_step = 0.5

        # # (
        # #     x_min_bins,
        # #     y_min_bins,
        # #     x_sizes,
        # #     y_sizes,
        # #     bases,
        # #     piece_count,
        # #     angle_start,
        # #     angle_end,
        # #     radial_start,
        # #     radial_end,
        # #     permitted,
        # # ) = build_butterfly_interval_table(
        # #     length_values,
        # #     table_quantization_step,
        # #     cfg.band_half_width_px,
        # #     cfg.max_side_length,
        # #     cfg.support_angle_tol,
        # #     np.deg2rad(0.5),
        # #     0.5 * qs,             # increased expansion just in case
        # # )
        # # logger.debug(
        # #     f"Butterfly interval table building took {(time.perf_counter() - butterflies_start) * 1000:.2f} ms")

        # # if visualize:
        # #     assert vis_output_dir is not None
        # #     table_vis_start = time.perf_counter()
        # #     _draw_butterfly_interval_table_pngs(
        # #         vis_output_dir,
        # #         length_values,
        # #         x_min_bins,
        # #         y_min_bins,
        # #         x_sizes,
        # #         y_sizes,
        # #         bases,
        # #         piece_count,
        # #         angle_start,
        # #         angle_end,
        # #         radial_start,
        # #         radial_end,
        # #         permitted,
        # #     )
        # #     logger.debug(
        # #         f"Butterfly interval table visualization took {(time.perf_counter() - table_vis_start) * 1000:.2f} ms"
        # #     )

        # segment_angles = compute_segment_angles(dirs)

        # directions_start = time.perf_counter()
        # phis, scores, counts = process_cells_with_direct_intervals_binary_matrix_sweep(
        #     w,
        #     h,
        #     qs,
        #     offsets,
        #     hit_segment_ids,
        #     hit_region_ids,
        #     centers,
        #     dirs,
        #     normals,
        #     segment_angles,
        #     lens,
        #     cfg.band_half_width_px,
        #     cfg.support_angle_tol,
        #     np.deg2rad(0.5),
        #     cfg.min_side_fill,
        #     cfg.min_side_length,
        #     cfg.max_side_length,
        #     5,  # top_k
        #     np.deg2rad(5.0),  # min_angular_dist
        #     360,  # angle_bin_count
        #     2.0,  # radial_bin_size
        # )

        # logger.debug(
        #     f"Direction processing took {(time.perf_counter() - directions_start) * 1000:.2f} ms")
        # logger.debug(
        #     f"Total directions found: {counts.sum()}, average per cell: {counts.mean():.2f}, max in a cell: {counts.max()}")

        # # n_x = int(round(w / qs))
        # # n_y = int(round(h / qs))
        # # n_cells = n_x * n_y
        # # logger.debug(
        # #     f"Image size: {w}x{h}, quantization step: {qs}, grid size: {n_x}x{n_y}, total cells: {n_cells}")

        # # time_start = time.perf_counter()
        # # phis, scores, counts, ev_mean, ev_min, ev_max, ev_median = process_sweep_grid_inverted(
        # #     w, h, qs,
        # #     p1s, p2s, centers, dirs, lens, normals,
        # #     cfg.band_half_width_px,
        # #     cfg.min_side_length, cfg.max_side_length,
        # #     cfg.support_angle_tol, cfg.min_side_fill, top_k=5,
        # #     min_angular_dist=np.deg2rad(5.0),
        # #     min_angular_span=np.deg2rad(0.1),
        # # )
        # # # phis, scores, counts, ev_mean, ev_min, ev_max, ev_median = process_sweep_grid(
        # # #     w, h, qs,
        # # #     p1s, p2s, dirs, normals,
        # # #     cfg.band_half_width_px,
        # # #     cfg.min_side_length, cfg.max_side_length,
        # # #     cfg.support_angle_tol, cfg.min_side_fill, top_k=5,
        # # #     min_angular_dist=np.deg2rad(10.0),
        # # #     min_angular_span=np.deg2rad(0.1),
        # # # )

        # # # Take square root of scores to bring them back to linear scale (since they were accumulated quadratically), and also to keep them in a similar range as the original line lengths for easier thresholding and visualization.
        # # scores = np.sqrt(scores)
        # # time_end = time.perf_counter()
        # # logger.debug(
        # #     f"{(time_end - time_start) * 1000:.2f} ms -- Sweeping. Directions: {counts.sum()} in {phis.shape[0]} cells")
        # # logger.debug(
        # #     "Sweep event counts per cell: "
        # #     f"avg={ev_mean:.2f}, min={int(ev_min)}, max={int(ev_max)}, median={ev_median:.2f}"
        # # )

        # if visualize:
        #     assert vis_image is not None
        #     assert vis_output_dir is not None
        #     empty_vis = np.zeros_like(vis_image)
        #     # if DEBUG_CELL is not None:
        #     #     px = int(round(DEBUG_CELL[0] * qs + qs / 2))
        #     #     py = int(round(DEBUG_CELL[1] * qs + qs / 2))
        #     #     cv2.circle(empty_vis, (px, py), 3, (255, 255, 255), 1)
        #     # for poly in polys_not_expanded.reshape(-1, 4, 2):
        #     #     draw_polygon(poly, empty_vis, color=(0, 255, 0))
        #     visualize_corner_sweep_vectors(
        #         empty_vis,
        #         vis_output_dir / "corner_sweep_vectors.png",
        #         lines,
        #         phis,
        #         scores,
        #         counts,
        #         qs,
        #     )

        # time_pairs_start = time.perf_counter()
        # phis, scores, offsets, cell_ids, pair_indices = extract_valid_peak_pairs(
        #     phis, scores, counts, cfg.min_angle, cfg.max_angle
        # )
        # time_pairs_end = time.perf_counter()
        # logger.debug(
        #     f"{(time_pairs_end - time_pairs_start) * 1000:.2f} ms -- Filtering. Pairs: {pair_indices.shape[0]}, Directions: {phis.shape[0]}")

        # if visualize:
        #     assert vis_image is not None
        #     assert vis_output_dir is not None
        #     visualize_corner_pairs_vectors(
        #         np.zeros_like(vis_image),
        #         vis_output_dir / "corner_pairs.png",
        #         lines,
        #         qs,
        #         phis, offsets, cell_ids, scores,
        #         pair_indices
        #     )
        #     visualize_corner_pair_axis_heatmaps(
        #         vis_image,
        #         vis_output_dir / "corner_heatmaps.png",
        #         qs,
        #         phis, scores, cell_ids,
        #         pair_indices
        #     )

       # centers = np.column_stack((
       #     (cell_ids % n_x) * qs + qs / 2,
       #     (cell_ids // n_x) * qs + qs / 2,
       # ))

       # uv_u, uv_v, uv_offsets, lr_l, lr_r, lr_offsets = build_uv_lr_intervals(
       #     p1s,
       #     p2s,
       #     dirs,
       #     phis,
       #     centers,
       #     cfg.band_half_width_px,
       #     # TODO: minimum segment length should be a config parameter, then filter segments by it first
       #     np.min(lens),
       #     cfg.min_side_length,
       #     cfg.max_side_length,
       #     cfg.support_angle_tol,
       #     cfg.min_side_fill,
       # )

       # if visualize:
       #     assert vis_image is not None
       #     assert vis_output_dir is not None
       #     empty_image = np.zeros_like(vis_image)
       #     visualize_corner_pair_intervals_hover_html(
       #         empty_image,
       #         vis_output_dir / "pair_intervals.html",
       #         lines,
       #         centers,
       #         phis,
       #         uv_u,
       #         uv_v,
       #         uv_offsets,
       #         lr_l,
       #         lr_r,
       #         lr_offsets,
       #         qs,
       #         cfg.band_half_width_px,
       #         cfg.min_side_length,
       #         cfg.max_side_length,
       #         hover_radius_px=1.0,
       #     )

       # time_cluster_start = time.perf_counter()
       # active_labels, cluster_centers, cluster_dirs = cluster_peak_pairs(phis, scores, cell_ids, pair_indices,
       #                                                                   n_x, n_y, qs, cfg.min_side_length, cfg.max_side_length,
       #                                                                   score_ratio=0.90
       #                                                                   )
       # time_cluster_end = time.perf_counter()

       # logger.debug(
       #     f"{(time_cluster_end - time_cluster_start) * 1000:.2f} ms -- Clustering. Clusters: {cluster_centers.shape[0]}")

       # if visualize:
       #     assert vis_image is not None
       #     assert vis_output_dir is not None
       #     pair_cell_indices = cell_ids[pair_indices[:, 0]].astype(np.int32)
       #     pair_phis = np.column_stack((
       #         phis[pair_indices[:, 0]],
       #         phis[pair_indices[:, 1]],
       #     )).astype(np.float32)
       #     pair_direction_scores = np.column_stack((
       #         scores[pair_indices[:, 0]],
       #         scores[pair_indices[:, 1]],
       #     )).astype(np.float32)
       #     visualize_corner_pair_clusters(
       #         np.zeros_like(vis_image).astype(np.uint8),
       #         vis_output_dir,
       #         lines,
       #         pair_cell_indices,
       #         active_labels,
       #         cluster_centers,
       #         cluster_dirs,
       #         pair_phis,
       #         pair_direction_scores,
       #         qs,
       #     )

       # direction_phis = cluster_dirs.reshape(-1)
       # direction_centers = np.repeat(
       #     cluster_centers, cluster_dirs.shape[1], axis=0)

       # uv_u, uv_v, uv_offsets, lr_l, lr_r, lr_offsets = build_uv_lr_intervals(
       #     p1s,
       #     p2s,
       #     dirs,
       #     direction_phis,
       #     direction_centers,
       #     cfg.band_half_width_px,
       #     # TODO: minimum segment length should be a config parameter, then filter segments by it first
       #     np.min(lens),
       #     cfg.min_side_length,
       #     cfg.max_side_length,
       #     cfg.support_angle_tol,
       #     cfg.min_side_fill,
       # )

       # pair_cells = cell_ids[pair_indices[:, 0]]
       # pair_r = pair_cells // n_x
       # pair_c = pair_cells % n_x
       # pair_x = (pair_c + 0.5) * qs
       # pair_y = (pair_r + 0.5) * qs

       # time_edges_start = time.perf_counter()

       # edges_i, edges_j, dir_i, dir_j, edge_coverages, edges_lengths = extract_quadrilateral_edges(
       #     cluster_centers,
       #     cluster_dirs,
       #     uv_u, uv_v, uv_offsets,
       #     lr_l, lr_r, lr_offsets,
       #     active_labels,
       #     pair_x, pair_y,
       #     qs,
       #     cfg.min_side_length, cfg.max_side_length,
       #     cfg.band_half_width_px,
       #     cfg.support_angle_tol,
       # )

       # time_edges_end = time.perf_counter()
       # logger.debug(
       #     f"{(time_edges_end - time_edges_start) * 1000:.2f} ms -- Edge Extraction. Edges found: {edges_i.shape[0]}")

       # if visualize:
       #     assert vis_image is not None
       #     assert vis_output_dir is not None
       #     empty_image = np.zeros_like(vis_image)
       #     visualize_corner_pair_intervals_hover_html(
       #         empty_image,
       #         vis_output_dir / "cluster_intervals.html",
       #         lines,
       #         direction_centers,
       #         direction_phis,
       #         uv_u,
       #         uv_v,
       #         uv_offsets,
       #         lr_l,
       #         lr_r,
       #         lr_offsets,
       #         qs,
       #         cfg.band_half_width_px,
       #         cfg.min_side_length,
       #         cfg.max_side_length,
       #         edges_i,
       #         edges_j,
       #         edge_coverages,
       #     )

       # if visualize:
       #     assert vis_image is not None
       #     assert vis_output_dir is not None
       #     visualize_cluster_edge_connections(
       #         vis_image,
       #         vis_output_dir / "cluster_edge_connections.png",
       #         cluster_centers,
       #         cluster_dirs,
       #         edges_i,
       #         edges_j,
       #         edge_coverages,
       #     )

       # time_quads_start = time.perf_counter()
       # quads = find_quadrilaterals(
       #     cluster_centers,
       #     cluster_dirs,
       #     edges_i,
       #     edges_j,
       #     dir_i,
       #     dir_j,
       #     edge_coverages,
       #     edges_lengths,
       #     cfg.min_perimeter_fill,
       #     cfg.min_angle,
       #     cfg.max_angle,
       # )
       # time_quads_end = time.perf_counter()
       # logger.debug(
       #     f"{(time_quads_end - time_quads_start) * 1000:.2f} ms -- Quadrilateral Formation. Quads found: {quads.shape[0]}")
       # # for quad in quads:
       # #     logger.debug(f"Quad corners: {quad}")
       # if visualize:
       #     assert vis_image is not None
       #     assert vis_output_dir is not None
       #     quad_dir = vis_output_dir / "quads"
       #     os.makedirs(quad_dir, exist_ok=True)
       #     vis_copy = vis_image.copy()
       #     for id, quad in enumerate(quads):
       #         draw_polygon(quad, vis_copy, color=(0, 255, 0))
       #         quad_image = draw_polygon(
       #             quad, vis_image.copy(), color=(0, 255, 0))
       #         cv2.imwrite(
       #             str(quad_dir / f"quad_{id}.png"), quad_image)
       #     cv2.imwrite(str(vis_output_dir / "final_quads.png"), vis_copy)

        if os.getenv("SODIK_TEST_FAIL", "0") == "1":
            raise RuntimeError("Intentional failure for testing")

        return quads
