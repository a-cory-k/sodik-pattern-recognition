from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

# Определение корня репозитория относительно папки scripts/
REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from src.edge_detection.canny import non_maximum_suppression
from src.line_segment_detection import HoughSegmentDetector, HoughSegmentDetectorConfig
from src.polygon_detection.hough_based.polygon_detection import PolygonDetectorConfig
from src.polygon_detection.hough_based.quadratic_interval_expansion_sweep import (
    compute_quadratic_area_sweep_counts,
)
from src.polygon_detection.hough_based.theta_record_folding import fold_theta_records_to_pi

# Импортируем метрики из модуля evaluation, которые видны в структуре вашего проекта
# (при необходимости замените на точные названия функций из вашего src/evaluation.py)
# from src.evaluation import your_metric_function_here

# Путь по умолчанию изменен на относительный внутри структуры проекта или переопределяется через аргументы.
# Так как исходных картинок в дереве не видно, но есть сгенерированные в output/processing/,
# по умолчанию ставим путь относительно REPO_ROOT, либо пользователь передает свой через --image.
DEFAULT_IMAGE_PATH = REPO_ROOT / "output" / "processing" / "00001_edge_mask.png"

GRADIENT_MAGNITUDE_NORMALIZATION_PERCENTILE = 98.0
PROCESSING_MAX_SIDE_PX = 1000
SOBEL_KERNEL_SIZE = 3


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

    low = median + 2.5 * mad_sigma
    high = median + 3.0 * mad_sigma
    if high <= 0.0:
        high = max_value
    if high >= max_value:
        high = np.nextafter(max_value, 0.0)
    if low <= 0.0 or low >= high:
        low = 0.5 * high
    return float(low), float(high)


def _prepare_hough_records(
        image_path: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float, dict[str, float]]:
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"could not read image: {image_path}")

    processing_image = _resize_for_processing(image)
    timings: dict[str, float] = {}

    start = time.perf_counter()
    gray = cv2.cvtColor(processing_image, cv2.COLOR_BGR2GRAY)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=SOBEL_KERNEL_SIZE)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=SOBEL_KERNEL_SIZE)
    magnitude_raw = np.ascontiguousarray(np.sqrt(gx * gx + gy * gy), dtype=np.float32)

    values = magnitude_raw[np.isfinite(magnitude_raw) & (magnitude_raw > 0.0)]
    if values.size == 0:
        magnitude_normalized = np.zeros_like(magnitude_raw, dtype=np.float32)
    else:
        scale = float(np.percentile(values, GRADIENT_MAGNITUDE_NORMALIZATION_PERCENTILE))
        if scale <= 1e-20:
            scale = float(np.max(values))
        if scale <= 1e-20:
            magnitude_normalized = np.zeros_like(magnitude_raw, dtype=np.float32)
        else:
            magnitude_normalized = np.clip(magnitude_raw / scale, 0.0, 1.0).astype(
                np.float32
            )

    angles_rad = np.ascontiguousarray(np.mod(np.arctan2(gy, gx), 2.0 * np.pi), dtype=np.float32)
    timings["gradient_ms"] = (time.perf_counter() - start) * 1000.0

    start = time.perf_counter()
    low_threshold, _ = _canny_thresholds_from_mad(magnitude_raw)
    edge_mask = non_maximum_suppression(
        magnitude_raw,
        np.rad2deg(angles_rad).astype(np.float32),
        low_threshold,
        expanded_nms=True,
    )
    timings["nms_ms"] = (time.perf_counter() - start) * 1000.0

    start = time.perf_counter()
    detector_config = HoughSegmentDetectorConfig()
    detector = HoughSegmentDetector(detector_config)
    theta_offsets, rho_bins, t0_values, t1_values, quality_values = detector.detect(
        edge_mask,
        angles_rad,
        magnitude_normalized,
    )
    timings["hough_ms"] = (time.perf_counter() - start) * 1000.0

    pi_theta_count = int(round(np.pi / float(detector_config.theta_bin_size)))
    theta_offsets, rho_bins, t0_values, t1_values, quality_values = fold_theta_records_to_pi(
        theta_offsets,
        rho_bins,
        t0_values,
        t1_values,
        quality_values,
        pi_theta_count,
    )

    return (
        theta_offsets,
        rho_bins,
        t0_values,
        t1_values,
        quality_values,
        detector_config.theta_bin_size,
        detector_config.rho_bin_size,
        timings,
    )


def _time_sweep(args: tuple, repeat: int) -> tuple[list[float], tuple[np.ndarray, ...]]:
    # Первый "прогревочный" запуск исключает время компиляции Numba
    result = compute_quadratic_area_sweep_counts(*args)

    # Если вы хотите оптимизировать/замерять именно функцию метрики из evaluation.py,
    # вызовите её здесь один раз для прогрева Numba:
    # _ = your_metric_function(result, ...)

    timings: list[float] = []
    for _ in range(repeat):
        start = time.perf_counter()

        # Основной замер алгоритма развёртки
        result = compute_quadratic_area_sweep_counts(*args)

        # Если нужно замерять время выполнения самой метрики:
        # metric_res = your_metric_function(result, ...)

        timings.append((time.perf_counter() - start) * 1000.0)
    return timings, result


def _format_stats(values: list[float]) -> str:
    arr = np.asarray(values, dtype=np.float64)
    return (
        f"min={arr.min():.3f} ms; median={np.median(arr):.3f} ms; "
        f"mean={arr.mean():.3f} ms; max={arr.max():.3f} ms"
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Time the current sorted-active hough area sweep on one image."
    )
    parser.add_argument("--image", type=Path, default=DEFAULT_IMAGE_PATH)
    parser.add_argument("--repeat", type=int, default=20)
    args = parser.parse_args()

    # Разворачиваем путь относительно переданного значения
    image_path = args.image.expanduser()
    if not image_path.is_absolute():
        image_path = REPO_ROOT / image_path

    (
        theta_offsets,
        rho_bins,
        t0_values,
        t1_values,
        quality_values,
        theta_bin_size,
        rho_bin_size,
        timings,
    ) = _prepare_hough_records(image_path)

    cfg = PolygonDetectorConfig()
    sweep_args = (
        theta_offsets,
        rho_bins,
        t0_values,
        t1_values,
        quality_values,
        theta_bin_size,
        rho_bin_size,
        cfg.support_angle_tol,
        cfg.band_half_width_px,
        cfg.min_side_length,
        cfg.max_side_length,
        cfg.min_side_fill,
        4,
        1e-6,
        1e-6,
    )

    sweep_times, result = _time_sweep(sweep_args, args.repeat)

    print(f"image: {image_path}")
    print(f"theta_bins: {theta_offsets.shape[0] - 1}")
    print(f"segments_after_fold: {rho_bins.shape[0]}")
    print(
        "prep: "
        f"gradient={timings['gradient_ms']:.3f} ms; "
        f"nms={timings['nms_ms']:.3f} ms; "
        f"hough={timings['hough_ms']:.3f} ms"
    )
    print(f"sorted-active sweep: {_format_stats(sweep_times)}")

    names = (
        "plus_theta_offsets",
        "plus_rhos",
        "plus_rho_offsets",
        "plus_offsets",
        "plus_starts",
        "plus_ends",
        "plus_values",
        "minus_theta_offsets",
        "minus_rhos",
        "minus_rho_offsets",
        "minus_offsets",
        "minus_starts",
        "minus_ends",
        "minus_values",
    )
    for name, arr in zip(names, result, strict=True):
        print(f"{name}: shape {arr.shape}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())