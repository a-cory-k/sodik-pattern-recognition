from dataclasses import asdict, dataclass

import cv2
from numba import njit, prange
import numpy as np
from rich.console import Console
from rich.table import Table

from annotation_classes import ImageSample, InstanceAnnotation



@dataclass(frozen=True)
class EdgeSideEvaluationRow:
    sequence: str
    image: str
    image_id: int | None
    annotation_id: int | None
    track_id: int | None
    category: str | None
    polygon: list[list[float]]
    side_index: int
    x1: float
    y1: float
    x2: float
    y2: float
    side_length: float
    covered_length: float
    side_fill: float
    largest_gap: float      # longest uncovered stretch of the side in pixels
    orient_side_fill: float  # cos-weighted coverage (NaN when angles not provided)


@dataclass(frozen=True)
class EdgeImageEvaluationRow:
    sequence: str
    image: str
    image_id: int | None
    edge_pixels: int


_EDGE_EVALUATION_ROWS: list[EdgeSideEvaluationRow] = []
_EDGE_IMAGE_EVALUATION_ROWS: list[EdgeImageEvaluationRow] = []


@njit(cache=True, inline="always")
def _clip_int_floor(value: float, lower: int, upper: int) -> int:
    out = int(np.floor(value))
    if out < lower:
        return lower
    if out > upper:
        return upper
    return out


@njit(cache=True, inline="always")
def _clip_int_ceil(value: float, lower: int, upper: int) -> int:
    out = int(np.ceil(value))
    if out < lower:
        return lower
    if out > upper:
        return upper
    return out


@njit(cache=True, parallel=True)
def _edge_side_covered_lengths_numba(
    edge_mask: np.ndarray,
    sides: np.ndarray,
    band_half_width: float,
) -> np.ndarray:
    """
    Measure how much of each side is covered by edge pixels in a surrounding band.

    Args:
        edge_mask: 2D mask where non-zero pixels are edge pixels.
        sides: Array with shape (n_sides, 2, 2). Coordinates are (x, y).
        band_half_width: Maximum orthogonal distance from a side to accept a pixel.

    Returns:
        Covered side length in pixels for each side. Each accepted edge pixel covers
        a one-pixel interval along the side direction, and overlapping intervals are
        merged before measuring coverage.
    """
    height = edge_mask.shape[0]
    width = edge_mask.shape[1]
    n_sides = sides.shape[0]
    covered_lengths = np.zeros(n_sides, dtype=np.float64)

    if band_half_width < 0.0:
        return covered_lengths

    for side_idx in prange(n_sides):
        x1 = float(sides[side_idx, 0, 0])
        y1 = float(sides[side_idx, 0, 1])
        x2 = float(sides[side_idx, 1, 0])
        y2 = float(sides[side_idx, 1, 1])

        dx = x2 - x1
        dy = y2 - y1
        side_length = np.sqrt(dx * dx + dy * dy)
        if side_length <= 1e-12:
            continue

        dir_x = dx / side_length
        dir_y = dy / side_length

        search_pad = band_half_width + 1.0
        min_x = _clip_int_floor(min(x1, x2) - search_pad, 0, width - 1)
        max_x = _clip_int_ceil(max(x1, x2) + search_pad, 0, width - 1)
        min_y = _clip_int_floor(min(y1, y2) - search_pad, 0, height - 1)
        max_y = _clip_int_ceil(max(y1, y2) + search_pad, 0, height - 1)

        max_intervals = (max_x - min_x + 1) * (max_y - min_y + 1)
        starts = np.empty(max_intervals, dtype=np.float64)
        ends = np.empty(max_intervals, dtype=np.float64)
        interval_count = 0

        for py in range(min_y, max_y + 1):
            rel_y = float(py) - y1
            for px in range(min_x, max_x + 1):
                if edge_mask[py, px] == 0:
                    continue

                rel_x = float(px) - x1
                projected = rel_x * dir_x + rel_y * dir_y
                orthogonal = rel_x * (-dir_y) + rel_y * dir_x

                if abs(orthogonal) > band_half_width:
                    continue

                start = projected - 0.5
                end = projected + 0.5
                if end <= 0.0 or start >= side_length:
                    continue

                if start < 0.0:
                    start = 0.0
                if end > side_length:
                    end = side_length

                starts[interval_count] = start
                ends[interval_count] = end
                interval_count += 1

        if interval_count == 0:
            continue

        order = np.argsort(starts[:interval_count])

        first_interval_idx = order[0]
        merged_start = starts[first_interval_idx]
        merged_end = ends[first_interval_idx]
        covered = 0.0

        for order_idx in range(1, interval_count):
            interval_idx = order[order_idx]
            start = starts[interval_idx]
            end = ends[interval_idx]

            if start <= merged_end:
                if end > merged_end:
                    merged_end = end
            else:
                covered += merged_end - merged_start
                merged_start = start
                merged_end = end

        covered += merged_end - merged_start
        covered_lengths[side_idx] = covered

    return covered_lengths


@njit(cache=True, parallel=True)
def _edge_side_all_metrics_numba(
    edge_mask: np.ndarray,
    angles: np.ndarray,
    sides: np.ndarray,
    band_half_width: float,
    theta_tol: float,
) -> tuple:
    """Like _edge_side_covered_lengths_numba but also returns largest_gap and orient_fill.

    orient_fill[i] = sum(cos(angle_diff)) for oriented edge pixels / side_length.
    largest_gap[i] = longest uncovered stretch including gaps at start/end of side.
    When theta_tol <= 0 orient_fill will be 0 for all sides.
    """
    height = edge_mask.shape[0]
    width = edge_mask.shape[1]
    n_sides = sides.shape[0]
    covered_lengths = np.zeros(n_sides, dtype=np.float64)
    largest_gaps = np.zeros(n_sides, dtype=np.float64)
    orient_fills = np.zeros(n_sides, dtype=np.float64)

    if band_half_width < 0.0:
        return covered_lengths, largest_gaps, orient_fills

    half_pi = np.pi * 0.5

    for side_idx in prange(n_sides):
        x1 = float(sides[side_idx, 0, 0])
        y1 = float(sides[side_idx, 0, 1])
        x2 = float(sides[side_idx, 1, 0])
        y2 = float(sides[side_idx, 1, 1])

        dx = x2 - x1
        dy = y2 - y1
        side_length = np.sqrt(dx * dx + dy * dy)
        if side_length <= 1e-12:
            largest_gaps[side_idx] = 0.0
            continue

        dir_x = dx / side_length
        dir_y = dy / side_length

        theta_raw = np.arctan2(dx, -dy)
        if theta_raw < 0.0:
            theta_raw += np.pi
        elif theta_raw >= np.pi:
            theta_raw -= np.pi

        search_pad = band_half_width + 1.0
        min_xi = _clip_int_floor(min(x1, x2) - search_pad, 0, width - 1)
        max_xi = _clip_int_ceil(max(x1, x2) + search_pad, 0, width - 1)
        min_yi = _clip_int_floor(min(y1, y2) - search_pad, 0, height - 1)
        max_yi = _clip_int_ceil(max(y1, y2) + search_pad, 0, height - 1)

        max_intervals = (max_xi - min_xi + 1) * (max_yi - min_yi + 1)
        starts = np.empty(max_intervals, dtype=np.float64)
        ends = np.empty(max_intervals, dtype=np.float64)
        interval_count = 0

        # orient_side_fill: sum cos(angle_diff) into per-bin best-of, instead
        # of accumulating raw per-pixel contributions, so overlapping pixel
        # projections along the side can't push the fill above 1.0 (the
        # unbinned sum had no such bound and could exceed 1 on real data).
        n_t_bins = int(np.ceil(side_length))
        if n_t_bins < 1:
            n_t_bins = 1
        bin_best_cos = np.zeros(n_t_bins, dtype=np.float64)

        for py in range(min_yi, max_yi + 1):
            rel_y = float(py) - y1
            for px in range(min_xi, max_xi + 1):
                if edge_mask[py, px] == 0:
                    continue

                rel_x = float(px) - x1
                projected = rel_x * dir_x + rel_y * dir_y
                orthogonal = rel_x * (-dir_y) + rel_y * dir_x

                if abs(orthogonal) > band_half_width:
                    continue

                start = projected - 0.5
                end = projected + 0.5
                if end <= 0.0 or start >= side_length:
                    continue
                if start < 0.0:
                    start = 0.0
                if end > side_length:
                    end = side_length

                starts[interval_count] = start
                ends[interval_count] = end
                interval_count += 1

                if theta_tol > 0.0:
                    pixel_theta = float(angles[py, px])
                    if pixel_theta >= np.pi:
                        pixel_theta -= np.pi
                    diff = pixel_theta - theta_raw
                    if diff < 0.0:
                        diff = -diff
                    if diff > half_pi:
                        diff = np.pi - diff
                    if diff < theta_tol:
                        bin_idx = int(projected)
                        if bin_idx < 0:
                            bin_idx = 0
                        elif bin_idx >= n_t_bins:
                            bin_idx = n_t_bins - 1
                        cos_diff = np.cos(diff)
                        if cos_diff > bin_best_cos[bin_idx]:
                            bin_best_cos[bin_idx] = cos_diff

        orient_fills[side_idx] = np.sum(bin_best_cos) / n_t_bins

        if interval_count == 0:
            largest_gaps[side_idx] = side_length
            continue

        order = np.argsort(starts[:interval_count])
        first_idx = order[0]
        merged_start = starts[first_idx]
        merged_end = ends[first_idx]
        covered = 0.0
        largest_gap = merged_start  # gap before first interval

        for order_idx in range(1, interval_count):
            interval_idx = order[order_idx]
            s = starts[interval_idx]
            e = ends[interval_idx]
            if s <= merged_end:
                if e > merged_end:
                    merged_end = e
            else:
                gap = s - merged_end
                if gap > largest_gap:
                    largest_gap = gap
                covered += merged_end - merged_start
                merged_start = s
                merged_end = e

        covered += merged_end - merged_start
        end_gap = side_length - merged_end
        if end_gap > largest_gap:
            largest_gap = end_gap

        covered_lengths[side_idx] = covered
        largest_gaps[side_idx] = largest_gap

    return covered_lengths, largest_gaps, orient_fills


def _normalize_sides(sides: np.ndarray) -> np.ndarray:
    sides = np.asarray(sides, dtype=np.float64)
    if sides.ndim == 2 and sides.shape[1] == 4:
        return sides.reshape((-1, 2, 2))
    if sides.ndim == 3 and sides.shape[1:] == (2, 2):
        return sides
    raise ValueError("sides must have shape (n_sides, 2, 2) or (n_sides, 4)")


def edge_side_covered_lengths(
    edge_mask: np.ndarray,
    sides: np.ndarray,
    band_half_width: float,
) -> np.ndarray:
    """
    Measure covered side length in pixels for each side.

    This is the public wrapper around the parallel numba kernel. ``sides`` may be
    shaped either as ``(n_sides, 2, 2)`` with ``p1, p2`` points or as flattened
    ``(n_sides, 4)`` rows ``x1, y1, x2, y2``.
    """
    return _edge_side_covered_lengths_numba(
        edge_mask,
        _normalize_sides(sides),
        band_half_width,
    )


def edge_side_coverages(
    edge_mask: np.ndarray,
    sides: np.ndarray,
    band_half_width: float,
) -> np.ndarray:
    """
    Return per-side edge coverage fractions for side segments.

    The fraction is ``covered_length / side_length``. Coverage is based on the
    union of edge-pixel projections onto each side, so several edge pixels stacked
    orthogonally to a side only cover the same one-pixel interval along that side.
    """
    sides = _normalize_sides(sides)
    covered_lengths = edge_side_covered_lengths(
        edge_mask, sides, band_half_width)

    deltas = sides[:, 1, :] - sides[:, 0, :]
    side_lengths = np.sqrt(np.sum(deltas * deltas, axis=1))
    coverages = np.zeros_like(covered_lengths)
    np.divide(
        covered_lengths,
        side_lengths,
        out=coverages,
        where=side_lengths > 1e-12,
    )
    return coverages


def _annotation_polygon(annotation: InstanceAnnotation) -> np.ndarray | None:
    if annotation.polygon is None:
        return None
    polygon = np.asarray(annotation.polygon, dtype=np.float64)
    if polygon.ndim != 2 or polygon.shape[1] != 2 or polygon.shape[0] < 2:
        return None
    return polygon


def annotation_polygon_sides(polygon: np.ndarray) -> np.ndarray:
    polygon = np.asarray(polygon, dtype=np.float64)
    side_count = polygon.shape[0]
    sides = np.empty((side_count, 2, 2), dtype=np.float64)
    for idx in range(side_count):
        sides[idx, 0, :] = polygon[idx]
        sides[idx, 1, :] = polygon[(idx + 1) % side_count]
    return sides


def evaluate_edge_detection_sample(
    image_sample: ImageSample,
    edge_mask: np.ndarray,
    band_half_width: float,
    angles: np.ndarray | None = None,
    theta_tol: float = float(np.deg2rad(22.5)),
):
    """Evaluate edge-mask coverage of all annotated polygon sides.

    Returns a DataFrame with one row per side. Key metrics:
    ``side_fill`` – coverage fraction; ``largest_gap`` – longest uncovered
    stretch in pixels; ``orient_side_fill`` – cos-weighted coverage (requires
    ``angles`` in radians [0, 2π)).
    """
    pd = _import_pandas()
    rows = _evaluate_edge_detection_sample_rows(
        image_sample, edge_mask, band_half_width, angles, theta_tol,
    )
    return pd.DataFrame.from_records(asdict(row) for row in rows)


def _evaluate_edge_detection_sample_rows(
    image_sample: ImageSample,
    edge_mask: np.ndarray,
    band_half_width: float,
    angles: np.ndarray | None = None,
    theta_tol: float = float(np.deg2rad(22.5)),
) -> list[EdgeSideEvaluationRow]:
    rows: list[EdgeSideEvaluationRow] = []

    edge_u8 = np.ascontiguousarray(edge_mask, dtype=np.uint8)
    if angles is not None:
        ang_f32 = np.ascontiguousarray(angles, dtype=np.float32)
        has_angles = True
    else:
        ang_f32 = np.zeros(edge_u8.shape, dtype=np.float32)
        has_angles = False

    for annotation in image_sample.annotations:
        polygon = _annotation_polygon(annotation)
        if polygon is None:
            continue

        sides = _normalize_sides(annotation_polygon_sides(polygon))
        covered_lengths, largest_gaps, orient_fills = _edge_side_all_metrics_numba(
            edge_u8, ang_f32, sides, band_half_width,
            theta_tol if has_angles else 0.0,
        )
        deltas = sides[:, 1, :] - sides[:, 0, :]
        side_lengths = np.sqrt(np.sum(deltas * deltas, axis=1))
        side_fills = np.divide(
            covered_lengths,
            side_lengths,
            out=np.zeros_like(covered_lengths),
            where=side_lengths > 1e-12,
        )

        polygon_list = polygon.tolist()
        category = None if annotation.category is None else str(annotation.category)
        nan = float("nan")
        for side_index in range(sides.shape[0]):
            rows.append(
                EdgeSideEvaluationRow(
                    sequence=image_sample.sequence_name,
                    image=image_sample.filename,
                    image_id=image_sample.id,
                    annotation_id=annotation.id,
                    track_id=annotation.track_id,
                    category=category,
                    polygon=polygon_list,
                    side_index=side_index,
                    x1=float(sides[side_index, 0, 0]),
                    y1=float(sides[side_index, 0, 1]),
                    x2=float(sides[side_index, 1, 0]),
                    y2=float(sides[side_index, 1, 1]),
                    side_length=float(side_lengths[side_index]),
                    covered_length=float(covered_lengths[side_index]),
                    side_fill=float(side_fills[side_index]),
                    largest_gap=float(largest_gaps[side_index]),
                    orient_side_fill=float(orient_fills[side_index]) if has_angles else nan,
                )
            )

    return rows


def reset_edge_detection_evaluation() -> None:
    _EDGE_EVALUATION_ROWS.clear()
    _EDGE_IMAGE_EVALUATION_ROWS.clear()


def record_edge_detection_sample(
    image_sample: ImageSample,
    edge_mask: np.ndarray,
    band_half_width: float,
    angles: np.ndarray | None = None,
    theta_tol: float = float(np.deg2rad(22.5)),
) -> None:
    _EDGE_IMAGE_EVALUATION_ROWS.append(
        EdgeImageEvaluationRow(
            sequence=image_sample.sequence_name,
            image=image_sample.filename,
            image_id=image_sample.id,
            edge_pixels=int(np.count_nonzero(edge_mask)),
        )
    )
    _EDGE_EVALUATION_ROWS.extend(
        _evaluate_edge_detection_sample_rows(
            image_sample, edge_mask, band_half_width, angles, theta_tol,
        )
    )


def edge_detection_evaluation_dataframe():
    pd = _import_pandas()
    return pd.DataFrame.from_records(asdict(row) for row in _EDGE_EVALUATION_ROWS)


def edge_detection_image_evaluation_dataframe():
    pd = _import_pandas()
    return pd.DataFrame.from_records(
        asdict(row) for row in _EDGE_IMAGE_EVALUATION_ROWS
    )


def render_edge_detection_evaluation_report(
    console: Console | None = None,
    worst_case_count: int = 5,
) -> None:
    console = console if console is not None else Console()
    if not _EDGE_EVALUATION_ROWS and not _EDGE_IMAGE_EVALUATION_ROWS:
        console.print(
            "Edge detection evaluation: no annotated polygon sides evaluated.")
        return

    try:
        df = edge_detection_evaluation_dataframe()
        image_df = edge_detection_image_evaluation_dataframe()
        _render_edge_detection_evaluation_report_dataframe(
            df,
            image_df,
            console,
            worst_case_count,
        )
    except RuntimeError:
        _render_edge_detection_evaluation_report_plain(
            console, worst_case_count)


def _render_edge_detection_evaluation_report_dataframe(
    df,
    image_df,
    console: Console,
    worst_case_count: int,
) -> None:
    if len(df) > 0:
        image_summary = (
            df.groupby(["sequence", "image"], dropna=False)["side_fill"]
            .agg(image_mean_side_fill="mean", image_worst_side_fill="min")
            .reset_index()
        )
        mean_over_images = float(image_summary["image_mean_side_fill"].mean())
        worst_over_images = float(image_summary["image_worst_side_fill"].min())
        mean_over_sides = float(df["side_fill"].mean())
        worst_over_sides = float(df["side_fill"].min())
        image_count = len(image_summary)
        side_count = len(df)
        mean_largest_gap = float(df["largest_gap"].mean())
        worst_largest_gap = float(df["largest_gap"].max())
        orient_vals = df["orient_side_fill"].dropna()
        mean_orient = float(orient_vals.mean()) if len(orient_vals) else float("nan")
    else:
        mean_over_images = float("nan")
        worst_over_images = float("nan")
        mean_over_sides = float("nan")
        worst_over_sides = float("nan")
        mean_largest_gap = float("nan")
        worst_largest_gap = float("nan")
        mean_orient = float("nan")
        image_count = len(image_df)
        side_count = 0

    edge_pixel_stats = _edge_pixel_stats_from_values(
        image_df["edge_pixels"].to_numpy(dtype=np.float64)
        if len(image_df) > 0
        else np.empty(0, dtype=np.float64)
    )

    _render_edge_detection_summary_table(
        console,
        image_count=image_count,
        side_count=side_count,
        mean_image_side_fill=mean_over_images,
        worst_image_side_fill=worst_over_images,
        mean_side_fill=mean_over_sides,
        worst_side_fill=worst_over_sides,
        mean_largest_gap=mean_largest_gap,
        worst_largest_gap=worst_largest_gap,
        mean_orient_side_fill=mean_orient,
        edge_pixel_stats=edge_pixel_stats,
    )

    if len(df) == 0:
        return

    worst_rows = df.nsmallest(worst_case_count, "side_fill")
    table = _edge_detection_worst_cases_table()
    for row in worst_rows.itertuples(index=False):
        table.add_row(
            str(row.image),
            str(row.annotation_id),
            str(row.track_id),
            str(row.side_index),
            f"{row.side_fill:.4f}",
            f"({row.x1:.1f},{row.y1:.1f})->({row.x2:.1f},{row.y2:.1f})",
            # _format_polygon(row.polygon),
        )
    console.print(table)


def _render_edge_detection_evaluation_report_plain(
    console: Console,
    worst_case_count: int,
) -> None:
    rows = _EDGE_EVALUATION_ROWS
    images = sorted({(row.sequence, row.image) for row in rows})
    image_means = []
    image_worsts = []
    for image_key in images:
        fills = [
            row.side_fill
            for row in rows
            if (row.sequence, row.image) == image_key
        ]
        image_means.append(float(np.mean(fills)))
        image_worsts.append(float(np.min(fills)))

    fills = np.array([row.side_fill for row in rows], dtype=np.float64)
    edge_pixel_stats = _edge_pixel_stats_from_values(
        np.array(
            [row.edge_pixels for row in _EDGE_IMAGE_EVALUATION_ROWS],
            dtype=np.float64,
        )
    )
    gaps = np.array([r.largest_gap for r in rows], dtype=np.float64)
    orient = np.array(
        [r.orient_side_fill for r in rows if not np.isnan(r.orient_side_fill)],
        dtype=np.float64,
    )
    _render_edge_detection_summary_table(
        console,
        image_count=max(len(images), len(_EDGE_IMAGE_EVALUATION_ROWS)),
        side_count=len(rows),
        mean_image_side_fill=float(np.mean(image_means)) if image_means else float("nan"),
        worst_image_side_fill=float(np.min(image_worsts)) if image_worsts else float("nan"),
        mean_side_fill=float(np.mean(fills)) if fills.size else float("nan"),
        worst_side_fill=float(np.min(fills)) if fills.size else float("nan"),
        mean_largest_gap=float(np.mean(gaps)) if gaps.size else float("nan"),
        worst_largest_gap=float(np.max(gaps)) if gaps.size else float("nan"),
        mean_orient_side_fill=float(np.mean(orient)) if orient.size else float("nan"),
        edge_pixel_stats=edge_pixel_stats,
    )

    if not rows:
        return

    table = _edge_detection_worst_cases_table()
    for row in sorted(rows, key=lambda item: item.side_fill)[:worst_case_count]:
        table.add_row(
            row.image,
            str(row.annotation_id),
            str(row.track_id),
            str(row.side_index),
            f"{row.side_fill:.4f}",
            f"({row.x1:.1f},{row.y1:.1f})->({row.x2:.1f},{row.y2:.1f})",
            # _format_polygon(row.polygon),
        )
    console.print(table)


def _render_edge_detection_summary_table(
    console: Console,
    image_count: int,
    side_count: int,
    mean_image_side_fill: float,
    worst_image_side_fill: float,
    mean_side_fill: float,
    worst_side_fill: float,
    edge_pixel_stats: tuple[float, float, float, float],
    mean_largest_gap: float = float("nan"),
    worst_largest_gap: float = float("nan"),
    mean_orient_side_fill: float = float("nan"),
) -> None:
    table = Table(title="Edge Detection Evaluation")
    table.add_column("Metric")
    table.add_column("Value", justify="right")
    table.add_row("Images evaluated", str(image_count))
    table.add_row("Polygon sides evaluated", str(side_count))
    table.add_row("Mean over image mean side fill",
                  _format_float(mean_image_side_fill))
    table.add_row("Worst over image worst side fill",
                  _format_float(worst_image_side_fill))
    table.add_row("Mean side fill", _format_float(mean_side_fill))
    table.add_row("Worst side fill", _format_float(worst_side_fill))
    table.add_row("Mean largest gap (px)", _format_float(mean_largest_gap, digits=1))
    table.add_row("Worst largest gap (px)", _format_float(worst_largest_gap, digits=1))
    table.add_row("Mean orient side fill", _format_float(mean_orient_side_fill))
    edge_mean, edge_min, edge_median, edge_max = edge_pixel_stats
    table.add_row("Mean edge pixels per image",
                  _format_float(edge_mean, digits=1))
    table.add_row("Min edge pixels per image",
                  _format_float(edge_min, digits=0))
    table.add_row("Median edge pixels per image",
                  _format_float(edge_median, digits=1))
    table.add_row("Max edge pixels per image",
                  _format_float(edge_max, digits=0))
    console.print(table)


def _edge_detection_worst_cases_table() -> Table:
    table = Table(title="Worst Edge Detection Sides")
    table.add_column("Image")
    table.add_column("Ann", justify="right")
    table.add_column("Track", justify="right")
    table.add_column("Side", justify="right")
    table.add_column("Fill", justify="right")
    table.add_column("Side Segment")
    # table.add_column("Polygon")
    return table


def _format_polygon(polygon: list[list[float]]) -> str:
    return "[" + ", ".join(f"({x:.1f},{y:.1f})" for x, y in polygon) + "]"


def _format_float(value: float, digits: int = 4) -> str:
    if np.isnan(value):
        return "n/a"
    return f"{value:.{digits}f}"


def _edge_pixel_stats_from_values(values: np.ndarray) -> tuple[float, float, float, float]:
    if values.size == 0:
        return float("nan"), float("nan"), float("nan"), float("nan")
    return (
        float(np.mean(values)),
        float(np.min(values)),
        float(np.median(values)),
        float(np.max(values)),
    )


def visualize_edge_side_coverage(
    background_image: np.ndarray,
    edge_mask: np.ndarray,
    sides: np.ndarray,
    band_half_width: float,
    *,
    alpha: float = 0.65,
    edge_color: tuple[int, int, int] = (255, 255, 255),
    matched_edge_color: tuple[int, int, int] = (255, 255, 0),
    filled_side_color: tuple[int, int, int] = (0, 255, 0),
    missed_side_color: tuple[int, int, int] = (0, 0, 255),
    side_thickness: int = 1,
) -> np.ndarray:
    """
    Draw edge-side coverage on top of a background image.

    All edge pixels are white by default. Matched edge pixels are colored with
    ``matched_edge_color``. Side spans covered by edge pixels are green by default;
    uncovered spans are red by default. Colors are OpenCV BGR tuples.
    """
    sides = _normalize_sides(sides)
    output = _as_bgr_u8(background_image)
    overlay = output.copy()
    matched_mask = np.zeros(edge_mask.shape, dtype=np.bool_)
    edge_pixel_mask = edge_mask != 0
    overlay[edge_pixel_mask] = edge_color

    for side in sides:
        intervals, side_matched_mask = _side_coverage_intervals_and_mask(
            edge_mask,
            side,
            band_half_width,
        )
        matched_mask |= side_matched_mask
        _draw_side_intervals(
            overlay,
            side,
            intervals,
            missed_side_color,
            filled_side_color,
            side_thickness,
        )

    overlay[matched_mask] = matched_edge_color
    return cv2.addWeighted(overlay, alpha, output, 1.0 - alpha, 0.0)


def visualize_edge_detection_sample(
    background_image: np.ndarray,
    image_sample: ImageSample,
    edge_mask: np.ndarray,
    band_half_width: float,
    **kwargs,
) -> np.ndarray:
    sides = []
    for annotation in image_sample.annotations:
        polygon = _annotation_polygon(annotation)
        if polygon is not None:
            sides.append(annotation_polygon_sides(polygon))
    if not sides:
        return _as_bgr_u8(background_image)
    return visualize_edge_side_coverage(
        background_image,
        edge_mask,
        np.concatenate(sides, axis=0),
        band_half_width,
        **kwargs,
    )


def _side_coverage_intervals_and_mask(
    edge_mask: np.ndarray,
    side: np.ndarray,
    band_half_width: float,
) -> tuple[list[tuple[float, float]], np.ndarray]:
    height, width = edge_mask.shape
    x1, y1 = float(side[0, 0]), float(side[0, 1])
    x2, y2 = float(side[1, 0]), float(side[1, 1])
    dx = x2 - x1
    dy = y2 - y1
    side_length = float(np.hypot(dx, dy))
    matched_mask = np.zeros(edge_mask.shape, dtype=np.bool_)
    if side_length <= 1e-12 or band_half_width < 0.0:
        return [], matched_mask

    dir_x = dx / side_length
    dir_y = dy / side_length
    search_pad = band_half_width + 1.0
    min_x = max(0, int(np.floor(min(x1, x2) - search_pad)))
    max_x = min(width - 1, int(np.ceil(max(x1, x2) + search_pad)))
    min_y = max(0, int(np.floor(min(y1, y2) - search_pad)))
    max_y = min(height - 1, int(np.ceil(max(y1, y2) + search_pad)))

    intervals: list[tuple[float, float]] = []
    for py in range(min_y, max_y + 1):
        rel_y = float(py) - y1
        for px in range(min_x, max_x + 1):
            if edge_mask[py, px] == 0:
                continue
            rel_x = float(px) - x1
            projected = rel_x * dir_x + rel_y * dir_y
            orthogonal = rel_x * (-dir_y) + rel_y * dir_x
            if abs(orthogonal) > band_half_width:
                continue

            start = max(0.0, projected - 0.5)
            end = min(side_length, projected + 0.5)
            if end <= start:
                continue
            intervals.append((start, end))
            matched_mask[py, px] = True

    return _merge_intervals(intervals), matched_mask


def _merge_intervals(intervals: list[tuple[float, float]]) -> list[tuple[float, float]]:
    if not intervals:
        return []
    intervals = sorted(intervals, key=lambda item: item[0])
    merged = [intervals[0]]
    for start, end in intervals[1:]:
        prev_start, prev_end = merged[-1]
        if start <= prev_end:
            merged[-1] = (prev_start, max(prev_end, end))
        else:
            merged.append((start, end))
    return merged


def _draw_side_intervals(
    image: np.ndarray,
    side: np.ndarray,
    intervals: list[tuple[float, float]],
    missed_color: tuple[int, int, int],
    filled_color: tuple[int, int, int],
    thickness: int,
) -> None:
    x1, y1 = float(side[0, 0]), float(side[0, 1])
    x2, y2 = float(side[1, 0]), float(side[1, 1])
    dx = x2 - x1
    dy = y2 - y1
    side_length = float(np.hypot(dx, dy))
    if side_length <= 1e-12:
        return

    cv2.line(
        image,
        _point_at_side_offset(x1, y1, dx, dy, side_length, 0.0),
        _point_at_side_offset(x1, y1, dx, dy, side_length, side_length),
        missed_color,
        thickness,
        lineType=cv2.LINE_AA,
    )
    for start, end in intervals:
        cv2.line(
            image,
            _point_at_side_offset(x1, y1, dx, dy, side_length, start),
            _point_at_side_offset(x1, y1, dx, dy, side_length, end),
            filled_color,
            thickness,
            lineType=cv2.LINE_AA,
        )


def _point_at_side_offset(
    x1: float,
    y1: float,
    dx: float,
    dy: float,
    side_length: float,
    offset: float,
) -> tuple[int, int]:
    ratio = offset / side_length
    return int(round(x1 + dx * ratio)), int(round(y1 + dy * ratio))


def _as_bgr_u8(image: np.ndarray) -> np.ndarray:
    arr = np.asarray(image)
    if arr.ndim == 2:
        arr = _to_uint8(arr)
        return cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
    if arr.ndim != 3 or arr.shape[2] not in (3, 4):
        raise ValueError(
            "background_image must be grayscale, BGR/RGB, or BGRA/RGBA")
    arr = _to_uint8(arr)
    if arr.shape[2] == 4:
        arr = arr[:, :, :3]
    return np.ascontiguousarray(arr.copy())


def _to_uint8(image: np.ndarray) -> np.ndarray:
    arr = np.asarray(image)
    if arr.dtype == np.uint8:
        return arr.copy()
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return np.zeros(arr.shape, dtype=np.uint8)
    min_value = float(np.min(finite))
    max_value = float(np.max(finite))
    if max_value <= min_value:
        return np.zeros(arr.shape, dtype=np.uint8)
    scaled = (arr.astype(np.float64) - min_value) * \
        (255.0 / (max_value - min_value))
    return np.clip(scaled, 0.0, 255.0).astype(np.uint8)


def _import_pandas():
    try:
        import pandas as pd
    except ImportError as exc:
        raise RuntimeError(
            "pandas is required for DataFrame edge evaluation output"
        ) from exc
    return pd


# ─────────────────────────────────────────────────────────────────────────────
# Hough-score evaluation  (line segment detection step)
# ─────────────────────────────────────────────────────────────────────────────
#
# For each annotated polygon side we parameterize it as a Hough hypothesis
# (θ_gt, ρ_gt, t1_gt, t2_gt) and then scan the edge mask to compute:
#
#   Ep           – count of edge pixels whose vote touches this hypothesis
#   Eo           – mean cos(Δθ) over voting pixels (orientation agreement, ∈ [0,1])
#   hough_score  – Σ w(Δθ, Δρ) · magnitude  (same formula as the detector, but
#                  computed analytically instead of via the LUT approximation)
#
# Pixel gradient angles are folded from [0, 2π) → [0, π) to match the
# polarity_aware=False output convention of HoughSegmentDetector.
# Weight formula: w = max(0, 1 − u_θ² − u_ρ²)  where
#   u_θ = Δθ / delta_theta,   u_ρ = |ρ_pixel − ρ_gt| / rho_epsilon.


@dataclass(frozen=True)
class HoughSideEvaluationRow:
    sequence: str
    image: str
    image_id: int | None
    annotation_id: int | None
    track_id: int | None
    category: str | None
    polygon: list[list[float]]
    side_index: int
    x1: float
    y1: float
    x2: float
    y2: float
    side_length: float
    theta_gt: float       # GT line normal angle in [0, π)
    rho_gt: float         # GT signed distance from origin
    t1_gt: float          # GT segment start along line coordinate
    t2_gt: float          # GT segment end along line coordinate
    ep: int               # edge pixels inside the voting band
    eo: float             # mean orientation agreement in [0, 1]
    hough_score: float    # accumulated analytical Hough score


_HOUGH_EVALUATION_ROWS: list[HoughSideEvaluationRow] = []


@njit(cache=True)
def _side_hough_metrics_numba(
    edge_mask: np.ndarray,
    angles: np.ndarray,
    magnitude: np.ndarray,
    theta_gt: float,
    rho_gt: float,
    t1_gt: float,
    t2_gt: float,
    delta_theta: float,
    rho_epsilon: float,
) -> tuple:
    height = edge_mask.shape[0]
    width = edge_mask.shape[1]

    cos_gt = np.cos(theta_gt)
    sin_gt = np.sin(theta_gt)

    t_lo = t1_gt if t1_gt < t2_gt else t2_gt
    t_hi = t2_gt if t1_gt < t2_gt else t1_gt
    rho_lo = rho_gt - rho_epsilon
    rho_hi = rho_gt + rho_epsilon

    # Back-project the four corners of the (rho, t) search rectangle to image
    # coordinates (x = ρ cos θ − t sin θ, y = ρ sin θ + t cos θ) to get a
    # tight bounding box without scanning the whole image.
    x00 = rho_lo * cos_gt - t_lo * sin_gt
    x01 = rho_lo * cos_gt - t_hi * sin_gt
    x10 = rho_hi * cos_gt - t_lo * sin_gt
    x11 = rho_hi * cos_gt - t_hi * sin_gt
    y00 = rho_lo * sin_gt + t_lo * cos_gt
    y01 = rho_lo * sin_gt + t_hi * cos_gt
    y10 = rho_hi * sin_gt + t_lo * cos_gt
    y11 = rho_hi * sin_gt + t_hi * cos_gt

    min_xf = min(min(x00, x01), min(x10, x11)) - 1.0
    max_xf = max(max(x00, x01), max(x10, x11)) + 1.0
    min_yf = min(min(y00, y01), min(y10, y11)) - 1.0
    max_yf = max(max(y00, y01), max(y10, y11)) + 1.0

    min_xi = int(max(0.0, np.floor(min_xf)))
    max_xi = int(min(float(width - 1), np.ceil(max_xf)))
    min_yi = int(max(0.0, np.floor(min_yf)))
    max_yi = int(min(float(height - 1), np.ceil(max_yf)))

    ep = 0
    eo_sum = 0.0
    score_sum = 0.0
    half_pi = np.pi * 0.5

    for py in range(min_yi, max_yi + 1):
        for px in range(min_xi, max_xi + 1):
            if edge_mask[py, px] == 0:
                continue

            xf = float(px)
            yf = float(py)
            pixel_rho = xf * cos_gt + yf * sin_gt
            pixel_t = -xf * sin_gt + yf * cos_gt

            if pixel_t < t_lo or pixel_t > t_hi:
                continue

            delta_rho = pixel_rho - rho_gt
            if delta_rho < 0.0:
                delta_rho = -delta_rho
            if delta_rho >= rho_epsilon:
                continue

            # Fold [0, 2π) → [0, π) for unsigned comparison.
            pixel_theta = float(angles[py, px])
            if pixel_theta >= np.pi:
                pixel_theta -= np.pi

            diff = pixel_theta - theta_gt
            if diff < 0.0:
                diff = -diff
            if diff > half_pi:
                diff = np.pi - diff

            if diff >= delta_theta:
                continue

            u_theta = diff / delta_theta
            u_rho = delta_rho / rho_epsilon
            u_sq = u_theta * u_theta + u_rho * u_rho
            if u_sq >= 1.0:
                continue

            ep += 1
            eo_sum += np.cos(diff)
            score_sum += (1.0 - u_sq) * float(magnitude[py, px])

    eo = eo_sum / float(ep) if ep > 0 else 0.0
    return ep, eo, score_sum


def _side_hough_params(
    x1: float, y1: float, x2: float, y2: float,
) -> tuple[float, float, float, float, float]:
    """Return (theta_gt, rho_gt, t1_gt, t2_gt, side_length) for a side.

    theta_gt is the Hough normal angle in [0, π) s.t. (cos θ, sin θ) ⊥ side.
    """
    dx = x2 - x1
    dy = y2 - y1
    length = float(np.hypot(dx, dy))
    if length < 1e-12:
        return 0.0, 0.0, 0.0, 0.0, length
    # Normal angle: atan2(dx, −dy) gives one of the two perpendicular directions.
    # Normalize to [0, π) for unsigned/polarity-folded comparison.
    theta_raw = float(np.arctan2(dx, -dy))
    if theta_raw < 0.0:
        theta_raw += np.pi
    elif theta_raw >= np.pi:
        theta_raw -= np.pi
    cos_t = float(np.cos(theta_raw))
    sin_t = float(np.sin(theta_raw))
    rho_gt = x1 * cos_t + y1 * sin_t
    t1_gt = -x1 * sin_t + y1 * cos_t
    t2_gt = -x2 * sin_t + y2 * cos_t
    return theta_raw, rho_gt, t1_gt, t2_gt, length


def _evaluate_hough_detection_sample_rows(
    image_sample: ImageSample,
    edge_mask: np.ndarray,
    angles: np.ndarray,
    magnitude: np.ndarray,
    delta_theta: float,
    rho_epsilon: float,
) -> list[HoughSideEvaluationRow]:
    rows: list[HoughSideEvaluationRow] = []
    edge_u8 = np.ascontiguousarray(edge_mask, dtype=np.uint8)
    angles_f32 = np.ascontiguousarray(angles, dtype=np.float32)
    magnitude_f32 = np.ascontiguousarray(magnitude, dtype=np.float32)

    for annotation in image_sample.annotations:
        polygon = _annotation_polygon(annotation)
        if polygon is None:
            continue

        sides = annotation_polygon_sides(polygon)
        polygon_list = polygon.tolist()
        category = None if annotation.category is None else str(annotation.category)

        for side_index in range(sides.shape[0]):
            x1 = float(sides[side_index, 0, 0])
            y1 = float(sides[side_index, 0, 1])
            x2 = float(sides[side_index, 1, 0])
            y2 = float(sides[side_index, 1, 1])

            theta_gt, rho_gt, t1_gt, t2_gt, length = _side_hough_params(
                x1, y1, x2, y2,
            )
            if length < 1e-12:
                continue

            ep, eo, score = _side_hough_metrics_numba(
                edge_u8, angles_f32, magnitude_f32,
                theta_gt, rho_gt, t1_gt, t2_gt,
                delta_theta, rho_epsilon,
            )
            rows.append(HoughSideEvaluationRow(
                sequence=image_sample.sequence_name,
                image=image_sample.filename,
                image_id=image_sample.id,
                annotation_id=annotation.id,
                track_id=annotation.track_id,
                category=category,
                polygon=polygon_list,
                side_index=side_index,
                x1=x1, y1=y1, x2=x2, y2=y2,
                side_length=length,
                theta_gt=theta_gt,
                rho_gt=rho_gt,
                t1_gt=t1_gt,
                t2_gt=t2_gt,
                ep=int(ep),
                eo=float(eo),
                hough_score=float(score),
            ))

    return rows


def evaluate_hough_detection_sample(
    image_sample: ImageSample,
    edge_mask: np.ndarray,
    angles: np.ndarray,
    magnitude: np.ndarray,
    delta_theta: float,
    rho_epsilon: float,
):
    """Evaluate Hough-score support for each annotated polygon side in one image.

    ``angles`` must be gradient orientations in radians in [0, 2π),
    ``magnitude`` must be the normalized magnitude used as vote weights,
    ``delta_theta`` and ``rho_epsilon`` come from HoughSegmentDetectorConfig.

    Returns a pandas DataFrame with one row per side.
    """
    pd = _import_pandas()
    rows = _evaluate_hough_detection_sample_rows(
        image_sample, edge_mask, angles, magnitude, delta_theta, rho_epsilon,
    )
    return pd.DataFrame.from_records(asdict(row) for row in rows)


def record_hough_detection_sample(
    image_sample: ImageSample,
    edge_mask: np.ndarray,
    angles: np.ndarray,
    magnitude: np.ndarray,
    delta_theta: float,
    rho_epsilon: float,
) -> None:
    _HOUGH_EVALUATION_ROWS.extend(
        _evaluate_hough_detection_sample_rows(
            image_sample, edge_mask, angles, magnitude, delta_theta, rho_epsilon,
        )
    )


def reset_hough_detection_evaluation() -> None:
    _HOUGH_EVALUATION_ROWS.clear()


def hough_detection_evaluation_dataframe():
    pd = _import_pandas()
    return pd.DataFrame.from_records(
        asdict(row) for row in _HOUGH_EVALUATION_ROWS
    )


def render_hough_detection_evaluation_report(
    console: Console | None = None,
    worst_case_count: int = 5,
) -> None:
    console = console if console is not None else Console()
    if not _HOUGH_EVALUATION_ROWS:
        console.print(
            "Hough detection evaluation: no annotated polygon sides evaluated."
        )
        return

    rows = _HOUGH_EVALUATION_ROWS
    scores = np.array([r.hough_score for r in rows], dtype=np.float64)
    eps = np.array([r.ep for r in rows], dtype=np.float64)
    eos = np.array([r.eo for r in rows], dtype=np.float64)

    table = Table(title="Hough Detection Evaluation")
    table.add_column("Metric")
    table.add_column("Value", justify="right")
    table.add_row("Polygon sides evaluated", str(len(rows)))
    table.add_row("Mean Hough score", _format_float(float(np.mean(scores))))
    table.add_row("Worst Hough score", _format_float(float(np.min(scores))))
    table.add_row("Mean Ep (supporting edge pixels)",
                  _format_float(float(np.mean(eps)), digits=1))
    table.add_row("Mean Eo (orientation agreement)",
                  _format_float(float(np.mean(eos))))
    table.add_row("Sides with Ep = 0", str(int(np.sum(eps == 0.0))))
    console.print(table)

    if worst_case_count <= 0:
        return

    worst = sorted(rows, key=lambda r: r.hough_score)[:worst_case_count]
    wtable = Table(title="Worst Hough Scoring Sides")
    wtable.add_column("Image")
    wtable.add_column("Ann", justify="right")
    wtable.add_column("Track", justify="right")
    wtable.add_column("Side", justify="right")
    wtable.add_column("Ep", justify="right")
    wtable.add_column("Eo", justify="right")
    wtable.add_column("Score", justify="right")
    for r in worst:
        wtable.add_row(
            r.image,
            str(r.annotation_id),
            str(r.track_id),
            str(r.side_index),
            str(r.ep),
            _format_float(r.eo, digits=3),
            _format_float(r.hough_score),
        )
    console.print(wtable)


# ─────────────────────────────────────────────────────────────────────────────
# Gradient computation metrics  (step 1)
# ─────────────────────────────────────────────────────────────────────────────
#
# For each GT polygon side, scan all pixels (not just NMS maxima) in a band:
#   grad_mean    – mean raw Sobel magnitude in band (signal strength)
#   orient_frac  – fraction of those pixels whose gradient angle is within
#                  theta_tol of the GT side normal (orientation quality)
#
# Low grad_mean → the sign boundary produces little gradient response.
# High grad_mean + low orient_frac → noisy/mis-oriented gradients (texture).


@dataclass(frozen=True)
class GradientSideEvaluationRow:
    sequence: str
    image: str
    image_id: int | None
    annotation_id: int | None
    track_id: int | None
    category: str | None
    polygon: list[list[float]]
    side_index: int
    x1: float
    y1: float
    x2: float
    y2: float
    side_length: float
    theta_gt: float       # GT side normal angle in [0, π)
    pixel_count: int      # pixels with non-zero magnitude in band
    grad_mean: float      # mean raw magnitude over those pixels
    orient_frac: float    # fraction with angle within theta_tol of GT normal


_GRADIENT_EVALUATION_ROWS: list[GradientSideEvaluationRow] = []


@njit(cache=True)
def _side_gradient_metrics_numba(
    magnitude_raw: np.ndarray,
    angles: np.ndarray,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    theta_gt: float,
    band_half_width: float,
    theta_tol: float,
) -> tuple:
    height = magnitude_raw.shape[0]
    width = magnitude_raw.shape[1]

    cos_gt = np.cos(theta_gt)
    sin_gt = np.sin(theta_gt)
    rho_gt = x1 * cos_gt + y1 * sin_gt
    t1_v = -x1 * sin_gt + y1 * cos_gt
    t2_v = -x2 * sin_gt + y2 * cos_gt
    t_lo = t1_v if t1_v < t2_v else t2_v
    t_hi = t2_v if t1_v < t2_v else t1_v

    search_pad = band_half_width + 1.0
    min_xi = int(max(0.0, np.floor(min(x1, x2) - search_pad)))
    max_xi = int(min(float(width - 1), np.ceil(max(x1, x2) + search_pad)))
    min_yi = int(max(0.0, np.floor(min(y1, y2) - search_pad)))
    max_yi = int(min(float(height - 1), np.ceil(max(y1, y2) + search_pad)))

    pixel_count = 0
    magnitude_sum = 0.0
    oriented_count = 0
    half_pi = np.pi * 0.5

    for py in range(min_yi, max_yi + 1):
        for px in range(min_xi, max_xi + 1):
            m = float(magnitude_raw[py, px])
            if m <= 0.0:
                continue

            xf = float(px)
            yf = float(py)
            pixel_t = -xf * sin_gt + yf * cos_gt
            if pixel_t < t_lo or pixel_t > t_hi:
                continue

            delta_rho = xf * cos_gt + yf * sin_gt - rho_gt
            if delta_rho < 0.0:
                delta_rho = -delta_rho
            if delta_rho > band_half_width:
                continue

            pixel_count += 1
            magnitude_sum += m

            pixel_theta = float(angles[py, px])
            if pixel_theta >= np.pi:
                pixel_theta -= np.pi
            diff = pixel_theta - theta_gt
            if diff < 0.0:
                diff = -diff
            if diff > half_pi:
                diff = np.pi - diff
            if diff < theta_tol:
                oriented_count += 1

    return pixel_count, magnitude_sum, oriented_count


def _evaluate_gradient_sample_rows(
    image_sample: ImageSample,
    magnitude_raw: np.ndarray,
    angles: np.ndarray,
    band_half_width: float,
    theta_tol: float,
) -> list[GradientSideEvaluationRow]:
    rows: list[GradientSideEvaluationRow] = []
    mag_f32 = np.ascontiguousarray(magnitude_raw, dtype=np.float32)
    ang_f32 = np.ascontiguousarray(angles, dtype=np.float32)

    for annotation in image_sample.annotations:
        polygon = _annotation_polygon(annotation)
        if polygon is None:
            continue

        sides = annotation_polygon_sides(polygon)
        polygon_list = polygon.tolist()
        category = None if annotation.category is None else str(annotation.category)

        for side_index in range(sides.shape[0]):
            x1 = float(sides[side_index, 0, 0])
            y1 = float(sides[side_index, 0, 1])
            x2 = float(sides[side_index, 1, 0])
            y2 = float(sides[side_index, 1, 1])

            theta_gt, _, _, _, length = _side_hough_params(x1, y1, x2, y2)
            if length < 1e-12:
                continue

            pixel_count, magnitude_sum, oriented_count = _side_gradient_metrics_numba(
                mag_f32, ang_f32,
                x1, y1, x2, y2,
                theta_gt, band_half_width, theta_tol,
            )
            grad_mean = magnitude_sum / pixel_count if pixel_count > 0 else 0.0
            orient_frac = oriented_count / pixel_count if pixel_count > 0 else 0.0

            rows.append(GradientSideEvaluationRow(
                sequence=image_sample.sequence_name,
                image=image_sample.filename,
                image_id=image_sample.id,
                annotation_id=annotation.id,
                track_id=annotation.track_id,
                category=category,
                polygon=polygon_list,
                side_index=side_index,
                x1=x1, y1=y1, x2=x2, y2=y2,
                side_length=length,
                theta_gt=theta_gt,
                pixel_count=int(pixel_count),
                grad_mean=float(grad_mean),
                orient_frac=float(orient_frac),
            ))

    return rows


def evaluate_gradient_sample(
    image_sample: ImageSample,
    magnitude_raw: np.ndarray,
    angles: np.ndarray,
    band_half_width: float,
    theta_tol: float,
):
    """Evaluate gradient signal quality for each annotated polygon side.

    ``magnitude_raw`` is the raw (pre-NMS) Sobel magnitude.
    ``angles`` are gradient orientations in radians in [0, 2π).
    Returns a pandas DataFrame with one row per side.
    """
    pd = _import_pandas()
    rows = _evaluate_gradient_sample_rows(
        image_sample, magnitude_raw, angles, band_half_width, theta_tol,
    )
    return pd.DataFrame.from_records(asdict(row) for row in rows)


def record_gradient_sample(
    image_sample: ImageSample,
    magnitude_raw: np.ndarray,
    angles: np.ndarray,
    band_half_width: float,
    theta_tol: float,
) -> None:
    _GRADIENT_EVALUATION_ROWS.extend(
        _evaluate_gradient_sample_rows(
            image_sample, magnitude_raw, angles, band_half_width, theta_tol,
        )
    )


def reset_gradient_evaluation() -> None:
    _GRADIENT_EVALUATION_ROWS.clear()


def gradient_evaluation_dataframe():
    pd = _import_pandas()
    return pd.DataFrame.from_records(
        asdict(row) for row in _GRADIENT_EVALUATION_ROWS
    )


def render_gradient_evaluation_report(
    console: Console | None = None,
    worst_case_count: int = 5,
) -> None:
    console = console if console is not None else Console()
    if not _GRADIENT_EVALUATION_ROWS:
        console.print("Gradient evaluation: no annotated polygon sides evaluated.")
        return

    rows = _GRADIENT_EVALUATION_ROWS
    means = np.array([r.grad_mean for r in rows], dtype=np.float64)
    fracs = np.array([r.orient_frac for r in rows], dtype=np.float64)

    table = Table(title="Gradient Computation Evaluation")
    table.add_column("Metric")
    table.add_column("Value", justify="right")
    table.add_row("Polygon sides evaluated", str(len(rows)))
    table.add_row("Mean gradient magnitude on side", _format_float(float(np.mean(means))))
    table.add_row("Worst gradient magnitude on side", _format_float(float(np.min(means))))
    table.add_row("Mean orientation fraction", _format_float(float(np.mean(fracs))))
    table.add_row("Worst orientation fraction", _format_float(float(np.min(fracs))))
    table.add_row("Sides with orient_frac < 0.5",
                  str(int(np.sum(fracs < 0.5))))
    console.print(table)

    if worst_case_count <= 0:
        return

    worst = sorted(rows, key=lambda r: r.orient_frac)[:worst_case_count]
    wtable = Table(title="Worst Orientation Sides (gradient step)")
    wtable.add_column("Image")
    wtable.add_column("Ann", justify="right")
    wtable.add_column("Side", justify="right")
    wtable.add_column("Pixels", justify="right")
    wtable.add_column("GradMean", justify="right")
    wtable.add_column("OrientFrac", justify="right")
    for r in worst:
        wtable.add_row(
            r.image,
            str(r.annotation_id),
            str(r.side_index),
            str(r.pixel_count),
            _format_float(r.grad_mean),
            _format_float(r.orient_frac),
        )
    console.print(wtable)


# ─────────────────────────────────────────────────────────────────────────────
# Edge detection precision  (step 2, complement to existing side_fill recall)
# ─────────────────────────────────────────────────────────────────────────────
#
# side_fill (already implemented) = recall: fraction of each GT side covered.
# precision (added here) = fraction of all edge pixels that lie near any GT side.
#
# Relationship:
#   high recall + low precision  → many spurious edges (noisy background)
#   high recall + high precision → clean edge detection on sign boundaries
#   low recall  + high precision → edges are sharp but incomplete coverage
#
# These two are at different granularities (side_fill is per-side; precision
# is per-image), so they are reported separately and not combined.


@dataclass(frozen=True)
class EdgePrecisionRow:
    sequence: str
    image: str
    image_id: int | None
    total_edge_pixels: int
    matched_edge_pixels: int   # within band_half_width of any GT side
    precision: float


_EDGE_PRECISION_ROWS: list[EdgePrecisionRow] = []


@njit(cache=True)
def _count_matched_edge_pixels_numba(
    edge_mask: np.ndarray,
    sides: np.ndarray,
    band_half_width: float,
) -> int:
    height = edge_mask.shape[0]
    width = edge_mask.shape[1]
    n_sides = sides.shape[0]
    matched = 0

    for py in range(height):
        for px in range(width):
            if edge_mask[py, px] == 0:
                continue

            xf = float(px)
            yf = float(py)
            near = False

            for s in range(n_sides):
                x1 = float(sides[s, 0, 0])
                y1 = float(sides[s, 0, 1])
                x2 = float(sides[s, 1, 0])
                y2 = float(sides[s, 1, 1])
                dx = x2 - x1
                dy = y2 - y1
                length = np.sqrt(dx * dx + dy * dy)
                if length < 1e-12:
                    continue

                # Orthogonal distance from pixel to infinite line through side
                ortho = abs(-dy * (xf - x1) + dx * (yf - y1)) / length
                if ortho > band_half_width:
                    continue

                # t-projection: must land within the finite segment
                t_proj = (dx * (xf - x1) + dy * (yf - y1)) / length
                if t_proj < 0.0 or t_proj > length:
                    continue

                near = True
                break

            if near:
                matched += 1

    return matched


def _collect_all_sides(image_sample: ImageSample) -> np.ndarray | None:
    all_sides = []
    for annotation in image_sample.annotations:
        polygon = _annotation_polygon(annotation)
        if polygon is None:
            continue
        all_sides.append(annotation_polygon_sides(polygon))
    if not all_sides:
        return None
    return np.concatenate(all_sides, axis=0)


def evaluate_edge_precision_sample(
    image_sample: ImageSample,
    edge_mask: np.ndarray,
    band_half_width: float,
) -> EdgePrecisionRow:
    """Compute per-image edge precision: fraction of edge pixels near any GT side."""
    edge_u8 = np.ascontiguousarray(edge_mask, dtype=np.uint8)
    total = int(np.count_nonzero(edge_u8))
    sides = _collect_all_sides(image_sample)

    if sides is None or total == 0:
        return EdgePrecisionRow(
            sequence=image_sample.sequence_name,
            image=image_sample.filename,
            image_id=image_sample.id,
            total_edge_pixels=total,
            matched_edge_pixels=0,
            precision=float("nan"),
        )

    matched = int(_count_matched_edge_pixels_numba(
        edge_u8,
        np.ascontiguousarray(sides, dtype=np.float64),
        band_half_width,
    ))
    return EdgePrecisionRow(
        sequence=image_sample.sequence_name,
        image=image_sample.filename,
        image_id=image_sample.id,
        total_edge_pixels=total,
        matched_edge_pixels=matched,
        precision=matched / total,
    )


def record_edge_precision_sample(
    image_sample: ImageSample,
    edge_mask: np.ndarray,
    band_half_width: float,
) -> None:
    _EDGE_PRECISION_ROWS.append(
        evaluate_edge_precision_sample(image_sample, edge_mask, band_half_width)
    )


def reset_edge_precision_evaluation() -> None:
    _EDGE_PRECISION_ROWS.clear()


def edge_precision_evaluation_dataframe():
    pd = _import_pandas()
    return pd.DataFrame.from_records(asdict(row) for row in _EDGE_PRECISION_ROWS)


def render_edge_precision_report(console: Console | None = None) -> None:
    console = console if console is not None else Console()
    if not _EDGE_PRECISION_ROWS:
        console.print("Edge precision: no images evaluated.")
        return

    rows = _EDGE_PRECISION_ROWS
    prec = np.array(
        [r.precision for r in rows if not np.isnan(r.precision)], dtype=np.float64
    )
    table = Table(title="Edge Detection Precision")
    table.add_column("Metric")
    table.add_column("Value", justify="right")
    table.add_row("Images evaluated", str(len(rows)))
    table.add_row(
        "Mean precision", _format_float(float(np.mean(prec))) if prec.size else "n/a"
    )
    table.add_row(
        "Worst precision", _format_float(float(np.min(prec))) if prec.size else "n/a"
    )
    console.print(table)


# ─────────────────────────────────────────────────────────────────────────────
# Segment detection recall / precision  (step 3, post-NMS)
# ─────────────────────────────────────────────────────────────────────────────
#
# Matches detected Hough segments (theta_bins format) to GT polygon sides.
# A GT side is recalled when a detected segment satisfies:
#   |rho_det − rho_gt| < rho_tol  AND  t-overlap / gt_length >= min_overlap
# searching within ±radius_bins theta bins of the GT side's theta bin.
#
# These metrics answer "does the detector OUTPUT contain the GT side?" —
# complementing hough_score which answers "is the signal present pre-NMS?".


@dataclass(frozen=True)
class SegmentDetectionRow:
    sequence: str
    image: str
    image_id: int | None
    gt_sides: int
    recalled_sides: int
    recall: float
    detected_segments: int
    matched_segments: int
    precision: float


_SEGMENT_DETECTION_ROWS: list[SegmentDetectionRow] = []


def evaluate_segment_detection_sample(
    image_sample: ImageSample,
    theta_bins: np.ndarray,
    theta_bin_counts: np.ndarray,
    theta_bin_size: float,
    rho_tol: float = 2.5,
    radius_bins: int = 3,
    min_overlap_ratio: float = 0.3,
) -> SegmentDetectionRow:
    """Match detected Hough segments to GT polygon sides and return recall/precision.

    ``theta_bins`` has shape ``(B, M, >=3)`` with ``[rho, t1, t2, ...]`` rows.
    ``rho_tol``, ``radius_bins``, ``min_overlap_ratio`` control matching leniency.
    """
    B = theta_bins.shape[0]

    # Collect GT sides as Hough parameters
    gt_sides: list[tuple[float, float, float, float]] = []
    for annotation in image_sample.annotations:
        polygon = _annotation_polygon(annotation)
        if polygon is None:
            continue
        sides = annotation_polygon_sides(polygon)
        for i in range(sides.shape[0]):
            x1, y1 = float(sides[i, 0, 0]), float(sides[i, 0, 1])
            x2, y2 = float(sides[i, 1, 0]), float(sides[i, 1, 1])
            theta_gt, rho_gt, t1_gt, t2_gt, length = _side_hough_params(
                x1, y1, x2, y2,
            )
            if length >= 1e-12:
                gt_sides.append((theta_gt, rho_gt, t1_gt, t2_gt))

    def _overlaps_gt(rho_det, t1_det, t2_det, theta_det):
        t1_d = min(t1_det, t2_det)
        t2_d = max(t1_det, t2_det)
        theta_tol_seg = (radius_bins + 0.5) * theta_bin_size
        for theta_gt, rho_gt, t1_gt, t2_gt in gt_sides:
            diff = abs(theta_det - theta_gt)
            if diff > np.pi * 0.5:
                diff = np.pi - diff
            if diff > theta_tol_seg:
                continue
            if abs(rho_det - rho_gt) > rho_tol:
                continue
            t_lo = min(t1_gt, t2_gt)
            t_hi = max(t1_gt, t2_gt)
            gt_len = t_hi - t_lo
            if gt_len < 1e-12:
                return True
            overlap = max(0.0, min(t2_d, t_hi) - max(t1_d, t_lo))
            if overlap / gt_len >= min_overlap_ratio:
                return True
        return False

    # Recall: for each GT side, does any detected segment match it?
    recalled = 0
    for theta_gt, rho_gt, t1_gt, t2_gt in gt_sides:
        t_lo = min(t1_gt, t2_gt)
        t_hi = max(t1_gt, t2_gt)
        gt_len = t_hi - t_lo
        theta_bin_gt = int(round(theta_gt / theta_bin_size)) % B
        found = False
        for offset in range(-radius_bins, radius_bins + 1):
            if found:
                break
            bin_idx = (theta_bin_gt + offset) % B
            for j in range(int(theta_bin_counts[bin_idx])):
                rho_det = float(theta_bins[bin_idx, j, 0])
                if abs(rho_det - rho_gt) > rho_tol:
                    continue
                t1_det = float(theta_bins[bin_idx, j, 1])
                t2_det = float(theta_bins[bin_idx, j, 2])
                t1_d = min(t1_det, t2_det)
                t2_d = max(t1_det, t2_det)
                if gt_len < 1e-12:
                    found = True
                    break
                overlap = max(0.0, min(t2_d, t_hi) - max(t1_d, t_lo))
                if overlap / gt_len >= min_overlap_ratio:
                    found = True
                    break
        if found:
            recalled += 1

    # Precision: for each detected segment, does it match any GT side?
    total_det = 0
    matched_det = 0
    for bin_idx in range(B):
        theta_det = float(bin_idx) * theta_bin_size
        for j in range(int(theta_bin_counts[bin_idx])):
            total_det += 1
            rho_det = float(theta_bins[bin_idx, j, 0])
            t1_det = float(theta_bins[bin_idx, j, 1])
            t2_det = float(theta_bins[bin_idx, j, 2])
            if _overlaps_gt(rho_det, t1_det, t2_det, theta_det):
                matched_det += 1

    gt_total = len(gt_sides)
    recall = recalled / gt_total if gt_total > 0 else float("nan")
    precision = matched_det / total_det if total_det > 0 else float("nan")

    return SegmentDetectionRow(
        sequence=image_sample.sequence_name,
        image=image_sample.filename,
        image_id=image_sample.id,
        gt_sides=gt_total,
        recalled_sides=recalled,
        recall=recall,
        detected_segments=total_det,
        matched_segments=matched_det,
        precision=precision,
    )


def record_segment_detection_sample(
    image_sample: ImageSample,
    theta_bins: np.ndarray,
    theta_bin_counts: np.ndarray,
    theta_bin_size: float,
    rho_tol: float = 2.5,
    radius_bins: int = 3,
    min_overlap_ratio: float = 0.3,
) -> None:
    _SEGMENT_DETECTION_ROWS.append(
        evaluate_segment_detection_sample(
            image_sample, theta_bins, theta_bin_counts, theta_bin_size,
            rho_tol, radius_bins, min_overlap_ratio,
        )
    )


def reset_segment_detection_evaluation() -> None:
    _SEGMENT_DETECTION_ROWS.clear()


def segment_detection_evaluation_dataframe():
    pd = _import_pandas()
    return pd.DataFrame.from_records(
        asdict(row) for row in _SEGMENT_DETECTION_ROWS
    )


def render_segment_detection_report(console: Console | None = None) -> None:
    console = console if console is not None else Console()
    if not _SEGMENT_DETECTION_ROWS:
        console.print("Segment detection: no images evaluated.")
        return

    rows = _SEGMENT_DETECTION_ROWS
    recalls = np.array(
        [r.recall for r in rows if not np.isnan(r.recall)], dtype=np.float64
    )
    precs = np.array(
        [r.precision for r in rows if not np.isnan(r.precision)], dtype=np.float64
    )

    table = Table(title="Segment Detection Recall / Precision")
    table.add_column("Metric")
    table.add_column("Value", justify="right")
    table.add_row("Images evaluated", str(len(rows)))
    table.add_row("Total GT sides", str(sum(r.gt_sides for r in rows)))
    table.add_row("Total detected segments", str(sum(r.detected_segments for r in rows)))
    table.add_row(
        "Mean recall",
        _format_float(float(np.mean(recalls))) if recalls.size else "n/a",
    )
    table.add_row(
        "Mean precision",
        _format_float(float(np.mean(precs))) if precs.size else "n/a",
    )
    console.print(table)

    if not rows:
        return
    worst = sorted(
        [r for r in rows if not np.isnan(r.recall)], key=lambda r: r.recall
    )[:5]
    wtable = Table(title="Worst Recall Images (segment step)")
    wtable.add_column("Image")
    wtable.add_column("GT sides", justify="right")
    wtable.add_column("Recalled", justify="right")
    wtable.add_column("Recall", justify="right")
    wtable.add_column("Det segs", justify="right")
    wtable.add_column("Precision", justify="right")
    for r in worst:
        wtable.add_row(
            r.image,
            str(r.gt_sides),
            str(r.recalled_sides),
            _format_float(r.recall),
            str(r.detected_segments),
            _format_float(r.precision),
        )
    console.print(wtable)


# ─────────────────────────────────────────────────────────────────────────────
# Polygon detection IoU  (step 4)
# ─────────────────────────────────────────────────────────────────────────────
#
# For each GT annotation polygon, find the detected polygon with the highest IoU.
# IoU is computed on convex quadrilaterals using cv2.intersectConvexConvex.
#
# Note: the polygon detector currently returns an empty array while under
# development, so detection_rate and precision will be 0 until it produces output.


@dataclass(frozen=True)
class PolygonIoURow:
    sequence: str
    image: str
    image_id: int | None
    annotation_id: int | None
    track_id: int | None
    category: str | None
    polygon: list[list[float]]   # GT polygon
    best_iou: float
    matched: bool                # best_iou >= iou_threshold


@dataclass(frozen=True)
class PolygonDetectionRow:
    sequence: str
    image: str
    image_id: int | None
    gt_polygons: int
    matched_gt: int          # GT polygons with best_iou >= threshold  (TP for recall)
    detection_rate: float    # recall = matched_gt / gt_polygons
    detected_polygons: int
    matched_detected: int    # detected polygons matched to any GT  (TP for precision)
    precision: float         # matched_detected / detected_polygons
    f1: float                # 2*P*R / (P+R)


_POLYGON_IOU_ROWS: list[PolygonIoURow] = []
_POLYGON_DETECTION_ROWS: list[PolygonDetectionRow] = []


def _quad_iou(poly_gt: np.ndarray, poly_det: np.ndarray) -> float:
    p1 = np.ascontiguousarray(poly_gt, dtype=np.float32).reshape(-1, 1, 2)
    p2 = np.ascontiguousarray(poly_det, dtype=np.float32).reshape(-1, 1, 2)
    _, inter_pts = cv2.intersectConvexConvex(p1, p2)
    if inter_pts is None or len(inter_pts) == 0:
        return 0.0
    inter_area = float(cv2.contourArea(inter_pts))
    area1 = float(cv2.contourArea(p1))
    area2 = float(cv2.contourArea(p2))
    union_area = area1 + area2 - inter_area
    return inter_area / union_area if union_area > 1e-9 else 0.0


def evaluate_polygon_iou_sample(
    image_sample: ImageSample,
    detected_polygons: np.ndarray,
    iou_threshold: float = 0.3,
) -> tuple[list[PolygonIoURow], PolygonDetectionRow]:
    """Match detected polygons (N, 4, 2) to GT annotations and compute IoU metrics.

    Returns ``(per_gt_rows, detection_row)`` where ``per_gt_rows`` has one entry
    per annotated polygon and ``detection_row`` summarises recall and precision.
    """
    det = np.asarray(detected_polygons, dtype=np.float32)
    has_detections = det.ndim == 3 and det.shape[0] > 0

    iou_rows: list[PolygonIoURow] = []
    for annotation in image_sample.annotations:
        polygon = _annotation_polygon(annotation)
        if polygon is None:
            continue

        gt_pts = np.asarray(polygon, dtype=np.float32)
        category = None if annotation.category is None else str(annotation.category)

        best_iou = 0.0
        if has_detections:
            for k in range(det.shape[0]):
                iou = _quad_iou(gt_pts, det[k])
                if iou > best_iou:
                    best_iou = iou

        iou_rows.append(PolygonIoURow(
            sequence=image_sample.sequence_name,
            image=image_sample.filename,
            image_id=image_sample.id,
            annotation_id=annotation.id,
            track_id=annotation.track_id,
            category=category,
            polygon=polygon.tolist() if hasattr(polygon, "tolist") else list(polygon),
            best_iou=best_iou,
            matched=best_iou >= iou_threshold,
        ))

    matched_gt = sum(1 for r in iou_rows if r.matched)
    gt_total = len(iou_rows)
    detection_rate = matched_gt / gt_total if gt_total > 0 else float("nan")

    # Precision: for each detected polygon, does it match any GT?
    n_det = det.shape[0] if has_detections else 0
    matched_det = 0
    if has_detections and iou_rows:
        gt_pts_list = [
            np.asarray(r.polygon, dtype=np.float32) for r in iou_rows
        ]
        for k in range(n_det):
            for gt_pts in gt_pts_list:
                if _quad_iou(det[k], gt_pts) >= iou_threshold:
                    matched_det += 1
                    break

    det_precision = matched_det / n_det if n_det > 0 else float("nan")
    f1 = (
        2.0 * det_precision * detection_rate / (det_precision + detection_rate)
        if (not np.isnan(det_precision) and not np.isnan(detection_rate)
            and det_precision + detection_rate > 0)
        else float("nan")
    )

    det_row = PolygonDetectionRow(
        sequence=image_sample.sequence_name,
        image=image_sample.filename,
        image_id=image_sample.id,
        gt_polygons=gt_total,
        matched_gt=matched_gt,
        detection_rate=detection_rate,
        detected_polygons=n_det,
        matched_detected=matched_det,
        precision=det_precision,
        f1=f1,
    )
    return iou_rows, det_row


def record_polygon_iou_sample(
    image_sample: ImageSample,
    detected_polygons: np.ndarray,
    iou_threshold: float = 0.3,
) -> None:
    iou_rows, det_row = evaluate_polygon_iou_sample(
        image_sample, detected_polygons, iou_threshold,
    )
    _POLYGON_IOU_ROWS.extend(iou_rows)
    _POLYGON_DETECTION_ROWS.append(det_row)


def reset_polygon_iou_evaluation() -> None:
    _POLYGON_IOU_ROWS.clear()
    _POLYGON_DETECTION_ROWS.clear()


def polygon_iou_evaluation_dataframe():
    pd = _import_pandas()
    return pd.DataFrame.from_records(asdict(row) for row in _POLYGON_IOU_ROWS)


def polygon_detection_evaluation_dataframe():
    pd = _import_pandas()
    return pd.DataFrame.from_records(asdict(row) for row in _POLYGON_DETECTION_ROWS)


def render_polygon_detection_report(
    console: Console | None = None,
    worst_case_count: int = 5,
) -> None:
    console = console if console is not None else Console()
    if not _POLYGON_IOU_ROWS:
        console.print("Polygon detection: no GT polygons evaluated.")
        return

    ious = np.array([r.best_iou for r in _POLYGON_IOU_ROWS], dtype=np.float64)
    det_rows = _POLYGON_DETECTION_ROWS
    det_rates = np.array(
        [r.detection_rate for r in det_rows if not np.isnan(r.detection_rate)],
        dtype=np.float64,
    )
    precs = np.array(
        [r.precision for r in det_rows if not np.isnan(r.precision)],
        dtype=np.float64,
    )

    # Aggregate (micro) P / R / F1 across entire dataset
    total_tp_recall = sum(r.matched_gt for r in det_rows)
    total_gt        = sum(r.gt_polygons for r in det_rows)
    total_tp_prec   = sum(r.matched_detected for r in det_rows)
    total_det       = sum(r.detected_polygons for r in det_rows)
    agg_recall    = total_tp_recall / total_gt  if total_gt  > 0 else float("nan")
    agg_precision = total_tp_prec   / total_det if total_det > 0 else float("nan")
    agg_f1 = (
        2.0 * agg_precision * agg_recall / (agg_precision + agg_recall)
        if (not np.isnan(agg_precision) and not np.isnan(agg_recall)
            and agg_precision + agg_recall > 0)
        else float("nan")
    )
    matched_ious = np.array([r.best_iou for r in _POLYGON_IOU_ROWS if r.matched], dtype=np.float64)

    def _fmt(v: float) -> str:
        return _format_float(v) if not np.isnan(v) else "n/a"

    table = Table(title="Polygon Detection — Aggregate Metrics")
    table.add_column("Metric")
    table.add_column("Value", justify="right")
    table.add_row("Images evaluated",    str(len(det_rows)))
    table.add_row("GT polygons total",   str(total_gt))
    table.add_row("Detections total",    str(total_det))
    table.add_row("TP (GT matched)",     str(total_tp_recall))
    table.add_row("FN (GT missed)",      str(total_gt - total_tp_recall))
    table.add_row("FP (spurious dets)",  str(total_det - total_tp_prec))
    table.add_row("Recall",              _fmt(agg_recall))
    table.add_row("Precision",           _fmt(agg_precision))
    table.add_row("F1",                  _fmt(agg_f1))
    table.add_row("Mean IoU (matched)",  _fmt(float(np.mean(matched_ious))) if matched_ious.size else "n/a")
    table.add_row("Mean IoU (all GT)",   _fmt(float(np.mean(ious))))
    console.print(table)

    if worst_case_count <= 0:
        return
    worst = sorted(_POLYGON_IOU_ROWS, key=lambda r: r.best_iou)[:worst_case_count]
    wtable = Table(title="Worst IoU GT Polygons")
    wtable.add_column("Image")
    wtable.add_column("Ann", justify="right")
    wtable.add_column("Track", justify="right")
    wtable.add_column("Category")
    wtable.add_column("Best IoU", justify="right")
    for r in worst:
        wtable.add_row(
            r.image,
            str(r.annotation_id),
            str(r.track_id),
            str(r.category),
            _format_float(r.best_iou),
        )
    console.print(wtable)
