import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from loguru import logger

from annotation_classes import ImageSample, InstanceAnnotation
from edge_detection.canny import non_maximum_suppression
from gradient_computation.di_zenzo import (
    _gaussian_derivative_kernels,
    _gaussian_derivatives_gray,
    di_zenzo_color_gradient_with_metric_eigenvalues,
)
from line_segment_detection import HoughSegmentDetector, HoughSegmentDetectorConfig
from polygon_detection.hough_based import PolygonDetectorConfig, createPolygonDetector


@dataclass
class DebugStages:
    """Intermediate pipeline outputs for one image, in processing (resized) coordinates."""
    preprocessed: np.ndarray     # uint8 2D, grayscale after CLAHE + bilateral filter
    magnitude: np.ndarray        # float32 2D, normalized [0,1]
    edge_mask: np.ndarray        # uint8 2D
    angles: np.ndarray           # float32 2D, gradient angle in [0, 2π)
    segments: np.ndarray         # (N, 5) float32: x1 y1 x2 y2 quality
    # (B + 1,) int64 offsets into Hough record arrays
    theta_offsets: np.ndarray
    rho_bins: np.ndarray         # (N,) int32 signed rho-bin ids
    t0_values: np.ndarray        # (N,) float32 theta-local segment starts
    t1_values: np.ndarray        # (N,) float32 theta-local segment ends
    quality_values: np.ndarray   # (N,) float32 segment quality values
    theta_bin_size: float
    rho_bin_size: float
    delta_theta: float           # from HoughSegmentDetectorConfig
    rho_epsilon: float           # from HoughSegmentDetectorConfig
    polygons: np.ndarray         # (M, 4, 2) float64
    proc_scale: float            # resized / original (≤1); 1.0 when no resize
    gradient_ms: float = 0.0
    nms_ms: float = 0.0
    hough_ms: float = 0.0
    polygon_ms: float = 0.0
    recognition_ms: float = 0.0
    recognition_results: list = field(
        default_factory=list)  # list[RecognitionResult]


CANNY_LOW_MAD_SIGMA = 1.5
CANNY_HIGH_MAD_SIGMA = 2
GRADIENT_MAGNITUDE_NORMALIZATION_PERCENTILE = 97.0
LOCAL_MAGNITUDE_NORM_WINDOW_PX = 31
LOCAL_MAGNITUDE_NORM_EPS = 1e-3
MIXED_MAGNITUDE_LOCAL_WINDOW_PX = 32
MIXED_MAGNITUDE_LOCAL_RATIO_REFERENCE = 3.0
USE_LOCAL_NORM_FLOOR = True
LOCAL_NORM_FLOOR_PERCENTILE = 75
LOCAL_NORM_FLOOR_SCALE = 1.0
USE_LOCAL_NORM_CEILING = True
LOCAL_NORM_CEILING_PERCENTILE = 100.0
LOCAL_NORM_CEILING_SCALE = 1.0
PROCESSING_MAX_SIDE_PX = 1000
PROCESSING_OUTPUT_DIR = Path("output/processing")
GAUSSIAN_DERIVATIVE_SIGMA = 1.22474487139158904909
GAUSSIAN_DERIVATIVE_TRUNCATE = 3.0

DI_ZENZO_SIGMA = 2.5
DI_ZENZO_TRUNCATE = 3.0


DI_ZENZO_COLOR_METRIC = np.diag(
    [1.5, 0.3, 1.0]).astype(np.float32)  # [B, G, R]

DI_ZENZO_LAB_METRIC = np.diag([1.5, 0.5, 0.5]).astype(np.float32)  # [L, a, b]
USE_CLAHE = False


def preprocess(image: np.ndarray, use_clahe: bool = USE_CLAHE) -> np.ndarray:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if use_clahe:
        clahe = cv2.createCLAHE(clipLimit=6.28, tileGridSize=(32, 32))
        gray = clahe.apply(gray)
    image = cv2.bilateralFilter(
        gray, d=5, sigmaColor=21.6, sigmaSpace=100.0)
    return image


def _clahe_on_lightness(lab_image: np.ndarray) -> np.ndarray:
    """Apply the same CLAHE used in preprocess() to just the L channel of an
    already-Lab image, leaving a/b (color) untouched — same clipLimit/tile
    size as the grayscale path, so "USE_CLAHE on/off" means the same
    contrast-enhancement strength everywhere it's used.
    """
    l_channel, a_channel, b_channel = cv2.split(lab_image)
    clahe = cv2.createCLAHE(clipLimit=6.28, tileGridSize=(32, 32))
    l_channel = clahe.apply(l_channel)
    return cv2.merge((l_channel, a_channel, b_channel))


def process_image(
    image_sample: ImageSample,
    output_dir: Path = PROCESSING_OUTPUT_DIR,
    expanded_canny_nms: bool = True,
    run_polygon_detection: bool = True,
    score_mode: str = "density",
    magnitude_normalization_mode: str = "local",
    gradient_mode: str = "gaussian_derivative",
    use_canny_nms: bool = False,
    use_clahe: bool = USE_CLAHE,
) -> tuple[list[InstanceAnnotation], float]:
    detections, elapsed_ms, _ = _execute_pipeline(
        image_sample, output_dir, expanded_canny_nms, run_polygon_detection,
        score_mode, magnitude_normalization_mode, gradient_mode, use_canny_nms, use_clahe,
    )
    return detections, elapsed_ms


def process_image_debug(
    image_sample: ImageSample,
    output_dir: Path = PROCESSING_OUTPUT_DIR,
    expanded_canny_nms: bool = True,
    run_polygon_detection: bool = True,
    score_mode: str = "density",
    magnitude_normalization_mode: str = "local",
    gradient_mode: str = "gaussian_derivative",
    use_canny_nms: bool = False,
    use_clahe: bool = USE_CLAHE,
) -> tuple[list[InstanceAnnotation], float, DebugStages]:

    return _execute_pipeline(
        image_sample, output_dir, expanded_canny_nms, run_polygon_detection,
        score_mode, magnitude_normalization_mode, gradient_mode, use_canny_nms, use_clahe,
    )


def _execute_pipeline(
    image_sample: ImageSample,
    output_dir: Path,
    expanded_canny_nms: bool,
    run_polygon_detection: bool = True,
    score_mode: str = "density",
    magnitude_normalization_mode: str = "local",
    gradient_mode: str = "gaussian_derivative",
    use_canny_nms: bool = False,
    use_clahe: bool = USE_CLAHE,
) -> tuple[list[InstanceAnnotation], float, DebugStages]:

    image = image_sample.image

    total_start = time.perf_counter()
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(image_sample.filename).stem
    sample_logger = logger.bind(sample_name=image_sample.filename)

    processing_image = _resize_for_processing(image)
    orig_h, orig_w = image.shape[:2]
    proc_h, proc_w = processing_image.shape[:2]
    proc_scale = proc_w / orig_w if orig_w > 0 else 1.0
    sample_logger.debug(
        f"Processing image: {stem}, size: {processing_image.shape}")

    gray = preprocess(processing_image, use_clahe=use_clahe)

    gradient_start = time.perf_counter()
    gx, gy = _compute_gradient_components(
        processing_image, gray, gradient_mode, use_clahe)
    magnitude_raw = np.ascontiguousarray(
        np.sqrt(gx * gx + gy * gy),
        dtype=np.float32,
    )
    magnitude_normalized = _normalize_gradient_magnitude(
        magnitude_raw, magnitude_normalization_mode)
    angles_rad = np.ascontiguousarray(
        np.mod(np.arctan2(gy, gx), 2.0 * np.pi),
        dtype=np.float32,
    )
    magnitude_path = output_dir / f"{stem}_magnitude.png"
    cv2.imwrite(str(magnitude_path), _float01_to_u8(magnitude_normalized))
    gradient_ms = (time.perf_counter() - gradient_start) * 1000.0
    sample_logger.debug(
        f"{gradient_ms:.4f} ms: Gradient time; saved={magnitude_path}")

    nms_start = time.perf_counter()
    edge_mask, low_threshold, high_threshold = _compute_edge_mask(
        magnitude_raw, angles_rad, use_canny_nms, expanded_canny_nms)
    sample_logger.debug(
        f"NMS threshold: low={low_threshold:.4f}; high={high_threshold:.4f}"
    )
    edge_mask_path = output_dir / f"{stem}_edge_mask.png"
    cv2.imwrite(str(edge_mask_path), edge_mask)
    nms_ms = (time.perf_counter() - nms_start) * 1000.0
    sample_logger.debug(
        f"{nms_ms:.2f} ms: NMS edge mask time; "
        f"edge_pixels={int(np.count_nonzero(edge_mask))}; saved={edge_mask_path}"
    )

    hough_start_ms = time.perf_counter()
    (detector_config, theta_offsets, rho_bins, t0_values, t1_values,
     quality_values, segments) = _detect_hough_segments(
        edge_mask, angles_rad, magnitude_normalized, score_mode)
    hough_ms = (time.perf_counter() - hough_start_ms) * 1000.0
    sample_logger.debug(
        f"{hough_ms:.4f} ms: "
        f"Hough line detection time"
    )
    lines_path = output_dir / f"{stem}_lines.png"
    cv2.imwrite(str(lines_path), _lines_image(processing_image, segments))

    polygon_start = time.perf_counter()
    polygons = _detect_polygons(
        processing_image, run_polygon_detection, detector_config,
        theta_offsets, rho_bins, t0_values, t1_values, quality_values,
    )
    polygon_ms = (time.perf_counter() - polygon_start) * 1000.0
    sample_logger.debug(
        f"{polygon_ms:.4f} ms: Polygon detection time; polygons={polygons.shape[0]}"
        + ("" if run_polygon_detection else " (skipped)")
    )

    recognition_start = time.perf_counter()
    recognition_results = _recognize_polygons_stage(
        processing_image, polygons, sample_logger)
    recognition_ms = (time.perf_counter() - recognition_start) * 1000.0
    sample_logger.debug(
        f"{recognition_ms:.4f} ms: Recognition time; "
        f"polygons={polygons.shape[0]}, recognized={len(recognition_results)}"
    )

    detections = _build_detections(recognition_results, proc_scale)

    elapsed_ms = (time.perf_counter() - total_start) * 1000.0
    sample_logger.debug(f"{elapsed_ms:.4f} ms: Total processing time")

    debug_stages = DebugStages(
        preprocessed=gray,
        magnitude=magnitude_normalized,
        edge_mask=edge_mask,
        angles=angles_rad,
        segments=segments,
        theta_offsets=theta_offsets,
        rho_bins=rho_bins,
        t0_values=t0_values,
        t1_values=t1_values,
        quality_values=quality_values,
        theta_bin_size=detector_config.theta_bin_size,
        rho_bin_size=detector_config.rho_bin_size,
        delta_theta=detector_config.delta_theta,
        rho_epsilon=detector_config.rho_epsilon,
        polygons=polygons,
        proc_scale=proc_scale,
        gradient_ms=gradient_ms,
        nms_ms=nms_ms,
        hough_ms=hough_ms,
        polygon_ms=polygon_ms,
        recognition_ms=recognition_ms,
        recognition_results=recognition_results,
    )
    return detections, elapsed_ms, debug_stages


def _compute_gradient_components(
    processing_image: np.ndarray,
    gray: np.ndarray,
    gradient_mode: str,
    use_clahe: bool,
) -> tuple[np.ndarray, np.ndarray]:

    smooth_kernel, deriv_kernel = _gaussian_derivative_kernels(
        GAUSSIAN_DERIVATIVE_SIGMA, GAUSSIAN_DERIVATIVE_TRUNCATE, normalize_derivatives=True)
    return _gaussian_derivatives_gray(
        np.ascontiguousarray(gray, dtype=np.float32), smooth_kernel, deriv_kernel)

    # if gradient_mode == "gaussian_derivative":
    #     smooth_kernel, deriv_kernel = _gaussian_derivative_kernels(
    #         GAUSSIAN_DERIVATIVE_SIGMA, GAUSSIAN_DERIVATIVE_TRUNCATE, normalize_derivatives=True)
    #     return _gaussian_derivatives_gray(
    #         np.ascontiguousarray(gray, dtype=np.float32), smooth_kernel, deriv_kernel)
    #
    # if gradient_mode == "di_zenzo_color":
    #     color_input = processing_image
    #     if use_clahe:
    #         color_input = cv2.cvtColor(
    #             _clahe_on_lightness(cv2.cvtColor(
    #                 processing_image, cv2.COLOR_BGR2LAB)),
    #             cv2.COLOR_LAB2BGR,
    #         )
    #     lambda_max, _lambda_min, qx, qy = di_zenzo_color_gradient_with_metric_eigenvalues(
    #         color_input, DI_ZENZO_COLOR_METRIC,
    #         sigma=DI_ZENZO_SIGMA, truncate=DI_ZENZO_TRUNCATE,
    #         normalize_derivatives=True,
    #     )
    #     return _tensor_eigvals_to_gxgy(lambda_max, qx, qy)
    # if gradient_mode == "di_zenzo_lab":
    #     lab_image = cv2.cvtColor(processing_image, cv2.COLOR_BGR2LAB)
    #     if use_clahe:
    #         lab_image = _clahe_on_lightness(lab_image)
    #     lambda_max, _lambda_min, qx, qy = di_zenzo_color_gradient_with_metric_eigenvalues(
    #         lab_image, DI_ZENZO_LAB_METRIC,
    #         sigma=DI_ZENZO_SIGMA, truncate=DI_ZENZO_TRUNCATE,
    #         normalize_derivatives=True,
    #     )
    #     return _tensor_eigvals_to_gxgy(lambda_max, qx, qy)


def _tensor_eigvals_to_gxgy(
    lambda_max: np.ndarray, qx: np.ndarray, qy: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    magnitude_from_tensor = np.sqrt(np.clip(lambda_max, 0.0, None))
    theta_half = 0.5 * np.arctan2(qy, qx)
    gx = (magnitude_from_tensor * np.cos(theta_half)).astype(np.float32)
    gy = (magnitude_from_tensor * np.sin(theta_half)).astype(np.float32)
    return gx, gy


def _normalize_gradient_magnitude(
    magnitude_raw: np.ndarray,
    magnitude_normalization_mode: str,
) -> np.ndarray:
    if magnitude_normalization_mode == "local":
        local_scale = cv2.boxFilter(
            magnitude_raw, -1,
            (LOCAL_MAGNITUDE_NORM_WINDOW_PX, LOCAL_MAGNITUDE_NORM_WINDOW_PX),
        )
        if USE_LOCAL_NORM_FLOOR or USE_LOCAL_NORM_CEILING:
            finite_positive = magnitude_raw[np.isfinite(
                magnitude_raw) & (magnitude_raw > 0.0)]
        if USE_LOCAL_NORM_FLOOR and finite_positive.size > 0:
            global_floor = float(np.percentile(
                finite_positive, LOCAL_NORM_FLOOR_PERCENTILE)) * LOCAL_NORM_FLOOR_SCALE
            local_scale = np.maximum(local_scale, global_floor)
        if USE_LOCAL_NORM_CEILING and finite_positive.size > 0:
            global_ceiling = float(np.percentile(
                finite_positive, LOCAL_NORM_CEILING_PERCENTILE)) * LOCAL_NORM_CEILING_SCALE
            local_scale = np.minimum(local_scale, global_ceiling)
        return np.clip(
            magnitude_raw / (local_scale + LOCAL_MAGNITUDE_NORM_EPS), 0.0, 1.0,
        ).astype(np.float32)

    values = magnitude_raw[np.isfinite(
        magnitude_raw) & (magnitude_raw > 0.0)]
    if values.size == 0:
        return np.zeros_like(magnitude_raw, dtype=np.float32)
    scale = float(np.percentile(
        values, GRADIENT_MAGNITUDE_NORMALIZATION_PERCENTILE))
    if scale <= 1e-20:
        scale = float(np.max(values))
    if scale <= 1e-20:
        return np.zeros_like(magnitude_raw, dtype=np.float32)
    return np.clip(magnitude_raw / scale, 0.0, 1.0).astype(np.float32)


def _compute_edge_mask(
    magnitude_raw: np.ndarray,
    angles_rad: np.ndarray,
    use_canny_nms: bool,
    expanded_canny_nms: bool,
) -> tuple[np.ndarray, float, float]:
    low_threshold, high_threshold = _canny_thresholds_from_mad(magnitude_raw)
    if use_canny_nms:
        edge_mask = non_maximum_suppression(
            magnitude_raw,
            np.rad2deg(angles_rad).astype(np.float32),
            low_threshold,
            expanded_nms=expanded_canny_nms,
        )
    else:
        edge_mask = np.zeros_like(magnitude_raw, dtype=np.uint8)
        edge_mask[magnitude_raw >= low_threshold] = 255
    return edge_mask, low_threshold, high_threshold


def _detect_hough_segments(
    edge_mask: np.ndarray,
    angles_rad: np.ndarray,
    magnitude_normalized: np.ndarray,
    score_mode: str,
) -> tuple[HoughSegmentDetectorConfig, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    detector_config = HoughSegmentDetectorConfig(score_mode=score_mode)
    detector = HoughSegmentDetector(detector_config)
    theta_offsets, rho_bins, t0_values, t1_values, quality_values = detector.detect(
        edge_mask,
        angles_rad,
        magnitude_normalized,
    )
    segments = detector.theta_records_to_xyxy_segments(
        theta_offsets,
        rho_bins,
        t0_values,
        t1_values,
        quality_values,
        detector_config.theta_bin_size,
        detector_config.rho_bin_size,
    )
    return (detector_config, theta_offsets, rho_bins, t0_values, t1_values,
            quality_values, segments)


def _detect_polygons(
    processing_image: np.ndarray,
    run_polygon_detection: bool,
    detector_config: HoughSegmentDetectorConfig,
    theta_offsets: np.ndarray,
    rho_bins: np.ndarray,
    t0_values: np.ndarray,
    t1_values: np.ndarray,
    quality_values: np.ndarray,
) -> np.ndarray:
    if not run_polygon_detection:
        return np.empty((0, 4, 2), dtype=np.float64)
    polygon_config = PolygonDetectorConfig()
    polygon_detector = createPolygonDetector(polygon_config)
    return polygon_detector.detect(
        processing_image,
        theta_offsets,
        rho_bins,
        t0_values,
        t1_values,
        quality_values,
        detector_config.theta_bin_size,
        detector_config.rho_bin_size,
    )


def _recognize_polygons_stage(
    processing_image: np.ndarray,
    polygons: np.ndarray,
    sample_logger,
) -> list:
    if polygons.shape[0] == 0:
        return []
    try:
        from polygon_recognition.polygon_ops import (
            recognize_polygons, load_svg_templates, get_svg_manager)
        svg_manager = get_svg_manager()
        if not svg_manager.loaded_keys():
            templates_dir = Path(
                __file__).resolve().parent.parent / "templates"
            load_svg_templates(templates_dir, svg_manager)
        return recognize_polygons(processing_image, polygons)
    except Exception as exc:
        sample_logger.debug(f"Recognition failed: {exc}")
        return []


def _build_detections(
    recognition_results: list, proc_scale: float,
) -> list[InstanceAnnotation]:
    """Rescale recognized polygons from processing (resized) coordinates back
    to original-image coordinates, matching how GT annotations are stored,
    so detections are directly comparable to them.
    """
    inv_scale = 1.0 / proc_scale if proc_scale > 0 else 1.0
    return [
        InstanceAnnotation(
            track_id=idx,
            category=result.category,
            polygon=[[x * inv_scale, y * inv_scale]
                     for x, y in result.polygon],
            category_name=result.category_name,
            attributes=result.attributes,
            score=result.score,
        )
        for idx, result in enumerate(recognition_results)
    ]


def _resize_for_processing(image: np.ndarray) -> np.ndarray:
    h, w = image.shape[:2]
    max_side = max(h, w)
    if max_side <= PROCESSING_MAX_SIDE_PX:
        return image

    scale = PROCESSING_MAX_SIDE_PX / float(max_side)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    return cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)


def _canny_thresholds_from_mad(magnitude: np.ndarray) -> tuple[float, float]:
    values = magnitude[np.isfinite(magnitude) & (magnitude > 0.0)]
    if values.size == 0:
        return 0.0, 0.0

    median = float(np.median(values))
    mad_sigma = 1.4826 * float(np.median(np.abs(values - median)))
    max_value = float(np.max(values))

    low = median + CANNY_LOW_MAD_SIGMA * mad_sigma
    high = median + CANNY_HIGH_MAD_SIGMA * mad_sigma
    if high <= 0.0:
        high = max_value
    if high >= max_value:
        high = np.nextafter(max_value, 0.0)
    if low <= 0.0 or low >= high:
        low = 0.5 * high
    return float(low), float(high)


def _float01_to_u8(image: np.ndarray) -> np.ndarray:
    return np.rint(np.clip(image, 0.0, 1.0) * 255.0).astype(np.uint8)


def _lines_image(background_image: np.ndarray, segments: np.ndarray) -> np.ndarray:
    output = background_image.copy()
    quality_min, quality_max = _quality_color_limits(segments)

    for segment in segments:
        if not np.all(np.isfinite(segment[:4])):
            continue
        quality = float(segment[4]) if segment.shape[0] >= 5 else quality_max
        cv2.line(
            output,
            (int(round(float(segment[0]))), int(round(float(segment[1])))),
            (int(round(float(segment[2]))), int(round(float(segment[3])))),
            _quality_color(quality, 0.0, quality_max),
            1,
            lineType=cv2.LINE_AA,
        )

    cv2.putText(
        output,
        f"segments: {segments.shape[0]}",
        (16, 32),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 160, 40),
        2,
        cv2.LINE_AA,
    )
    return output


def _quality_color_limits(segments: np.ndarray) -> tuple[float, float]:
    if segments.ndim != 2 or segments.shape[1] < 5:
        return 0.0, 1.0
    finite = segments[:, 4][np.isfinite(segments[:, 4])]
    if finite.size == 0:
        return 0.0, 1.0
    low = float(np.percentile(finite, 2.0))
    high = float(np.percentile(finite, 98.0))
    if high <= low:
        low = float(np.min(finite))
        high = float(np.max(finite))
    if high <= low:
        high = low + 1.0
    return low, high


def _quality_color(quality: float, quality_min: float, quality_max: float) -> tuple[int, int, int]:
    if not np.isfinite(quality):
        quality = quality_min
    ratio = (quality - quality_min) / (quality_max - quality_min)
    value = np.uint8([[int(round(np.clip(ratio, 0.0, 1.0) * 255.0))]])
    color = cv2.applyColorMap(value, cv2.COLORMAP_VIRIDIS)[0, 0]
    return int(color[0]), int(color[1]), int(color[2])
