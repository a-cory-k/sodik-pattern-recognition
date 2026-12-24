from __future__ import annotations

from threading import Event, Lock, Thread
import traceback

import cv2
import numpy as np

from dataset import SequenceDataset
from processing import process_image, process_image_debug

from ._metrics import (
    _ViewerResult,
    _SideDebugInfo,
    _compute_side_debug,
    _compute_iou_metrics,
    _aggregate_detection_stats,
)
from ._sidebar import _sidebar_content_height
from ._rendering import _render_viewer_frame, _QUALITY_SLIDER_NAME, _MIN_SEGMENT_DISPLAY_RATIO
from ._plots import (
    _MENU_ITEMS,
    _WINDOW_NMS_AGGREGATE,
    _WINDOW_DIAGNOSTICS,
    _show_aggregate_nms_hough_plot,
    _plot_undetected_counts,
    _plot_undetected_normalized,
    _plot_garbage,
    _show_summary_table,
    _plot_side_fill,
    _draw_plots_menu,
)


def run_result_viewer(
    sequence: SequenceDataset,
    sample_indices: list[int],
    window_name: str | None = None,
    debug: bool = False,
) -> None:

    if not sample_indices:
        print("No images selected for viewer.")
        return

    title = window_name or f"sodik viewer - {sequence.sequence_name}"
    score_modes = ["density", "contrast", "combined"]
    score_mode_idx = 0
    norm_modes = ["global", "local"]
    norm_mode_idx = 1
    gradient_modes = ["gaussian_derivative"]
    # gradient_modes = ["gaussian_derivative",  "di_zenzo_color", "di_zenzo_lab"]

    gradient_mode_idx = 0
    nms_modes = [False, True]
    nms_mode_idx = 0
    clahe_modes = [True, False]
    clahe_mode_idx = 1

    mode_cache: dict[tuple[str, str, str, bool, bool],
                     dict[int, _ViewerResult]] = {}

    def _start_worker(norm_mode: str, score_mode: str, gradient_mode: str, use_nms: bool, use_clahe: bool) -> tuple[dict[int, _ViewerResult], Lock, Event, Event, Thread]:
        new_results: dict[int, _ViewerResult] = {}
        new_lock = Lock()
        new_stop_event = Event()
        new_done_event = Event()
        new_worker = Thread(
            target=_process_samples_in_background,
            args=(sequence, sample_indices, new_results, new_lock, new_stop_event, debug,
                  score_mode, new_done_event, norm_mode, gradient_mode, use_nms, use_clahe),
            daemon=True,
        )
        new_worker.start()
        return new_results, new_lock, new_stop_event, new_done_event, new_worker

    results, lock, stop_event, done_event, worker = _start_worker(
        norm_modes[norm_mode_idx], score_modes[score_mode_idx], gradient_modes[gradient_mode_idx],
        nms_modes[nms_mode_idx], clahe_modes[clahe_mode_idx])

    def _switch_to(new_norm_idx: int, new_score_idx: int, new_gradient_idx: int, new_nms_idx: int, new_clahe_idx: int) -> None:
        nonlocal results, lock, stop_event, done_event, worker, norm_mode_idx, score_mode_idx, gradient_mode_idx, nms_mode_idx, clahe_mode_idx
        current_key = (norm_modes[norm_mode_idx], score_modes[score_mode_idx],
                       gradient_modes[gradient_mode_idx], nms_modes[nms_mode_idx], clahe_modes[clahe_mode_idx])
        if done_event.is_set():
            mode_cache[current_key] = results
        else:
            stop_event.set()
            worker.join()

        norm_mode_idx, score_mode_idx, gradient_mode_idx, nms_mode_idx, clahe_mode_idx = new_norm_idx, new_score_idx, new_gradient_idx, new_nms_idx, new_clahe_idx
        new_key = (norm_modes[norm_mode_idx], score_modes[score_mode_idx],
                   gradient_modes[gradient_mode_idx], nms_modes[nms_mode_idx], clahe_modes[clahe_mode_idx])
        if new_key in mode_cache:
            print(
                f"Switching to norm_mode='{new_key[0]}' score_mode='{new_key[1]}' gradient_mode='{new_key[2]}' use_nms={new_key[3]} use_clahe={new_key[4]} (cached, no reprocessing)")
            results = mode_cache[new_key]
            lock, stop_event, done_event, worker = Lock(), Event(), Event(), None
            stop_event.set()
            done_event.set()
        else:
            print(
                f"Switching to norm_mode='{new_key[0]}' score_mode='{new_key[1]}' gradient_mode='{new_key[2]}' use_nms={new_key[3]} use_clahe={new_key[4]}, reprocessing all frames...")
            results, lock, stop_event, done_event, worker = _start_worker(
                *new_key)

    idx = 0
    stage = 0
    overlay = 0
    sidebar_scroll = 0
    menu_open = False
    menu_selection = 0
    open_plot_windows: set[str] = set()
    zoom_state: dict = {"scale": 1.0, "cx": None,
                        "cy": None, "dragging": False, "drag_last": None}
    # (w, h) last passed to cv2.resizeWindow
    last_window_size: tuple[int, int] | None = None
    # on polygon stages (4/6): keep only the best-IoU match per GT annotation
    top_match_only = False
    print(
        "Viewer controls: ←/→=frame  0-7=stage  o=overlay (cycle: off→metrics→alt)  g=plots menu (↑/↓ + Enter)  "
        "m=score_mode (density→contrast→combined)  l=norm_mode (global→local→mixed)  k=gradient_mode (gaussian_derivative only)  "
        "n=use_nms (off→on)  c=use_clahe (on→off)  t=top_match_only (polygon stages 4/6, off→on)  "
        "x=close plot windows  wheel/+-=zoom  drag=pan  z=reset zoom  ↑/↓=scroll  Esc=quit (q does nothing)\n"
        f"  [0]raw [1]original [2]magnitude [3]edges [4]segments [5]polygons [6]recognition [7]preprocessed  "
        f"(gradient_mode={gradient_modes[gradient_mode_idx]}, norm_mode={norm_modes[norm_mode_idx]}, score_mode={score_modes[score_mode_idx]}, "
        f"use_nms={nms_modes[nms_mode_idx]}, use_clahe={clahe_modes[clahe_mode_idx]})"
    )
    cv2.namedWindow(title, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(title, _make_zoom_mouse_callback(zoom_state))
    cv2.createTrackbar(
        _QUALITY_SLIDER_NAME, title,
        int(_MIN_SEGMENT_DISPLAY_RATIO * 100), 100,
        lambda _value: None,
    )

    try:
        while True:
            sample_index = sample_indices[idx]
            with lock:
                result = results.get(sample_index)

            if result is None:
                sample = sequence[sample_index]
                result = _ViewerResult(sample=sample, status="queued")
                with lock:
                    results.setdefault(sample_index, result)

            active_stage = stage if (
                debug and result.debug_stages is not None) else 0
            active_overlay = overlay == 1 and debug and result.side_debug is not None
            active_hsv = overlay == 2 and debug and result.debug_stages is not None

            # Clamp scroll to content
            if active_overlay and result.side_debug:
                max_scroll = max(0, _sidebar_content_height(
                    result.side_debug) - 600)
                sidebar_scroll = int(np.clip(sidebar_scroll, 0, max_scroll))
            else:
                sidebar_scroll = 0

            min_segment_ratio = cv2.getTrackbarPos(
                _QUALITY_SLIDER_NAME, title) / 100.0
            frame = _render_viewer_frame(
                result,
                position=idx + 1,
                total=len(sample_indices),
                stage=active_stage,
                overlay=active_overlay,
                hsv_view=active_hsv,
                sidebar_scroll=sidebar_scroll,
                min_segment_ratio=min_segment_ratio,
                score_mode=score_modes[score_mode_idx],
                norm_mode=norm_modes[norm_mode_idx],
                gradient_mode=gradient_modes[gradient_mode_idx],
                use_nms=nms_modes[nms_mode_idx],
                use_clahe=clahe_modes[clahe_mode_idx],
                top_match_only=top_match_only,
            )
            frame = _upscale_small_frame(frame)
            frame = _apply_zoom(frame, zoom_state)
            if menu_open:
                _draw_plots_menu(frame, menu_selection)
            frame_h, frame_w = frame.shape[:2]
            if (frame_w, frame_h) != last_window_size:
                cv2.resizeWindow(title, frame_w, frame_h)
                last_window_size = (frame_w, frame_h)
            cv2.imshow(title, frame)
            key = cv2.waitKeyEx(100)

            if key == -1:
                continue

            if key in (ord("z"), ord("Z")):
                zoom_state["scale"] = 1.0
                zoom_state["cx"] = None
                zoom_state["cy"] = None
                continue

            if key in (ord("+"), ord("="), 65451, 65450):  # keyboard zoom in (also numpad +)
                zoom_state["scale"] = min(
                    zoom_state["scale"] * _ZOOM_STEP, _ZOOM_MAX)
                continue
            if key in (ord("-"), ord("_"), 65453):  # keyboard zoom out (also numpad -)
                zoom_state["scale"] = max(
                    zoom_state["scale"] / _ZOOM_STEP, 1.0)
                continue

            if menu_open:
                if key in (65362, 63232):  # Up arrow
                    menu_selection = (menu_selection - 1) % len(_MENU_ITEMS)
                elif key in (65364, 63233):  # Down arrow
                    menu_selection = (menu_selection + 1) % len(_MENU_ITEMS)
                elif key in (13, 10, 65293, 3):  # Enter
                    menu_open = False
                    with lock:
                        cached = dict(results)
                    if menu_selection == 0:
                        all_sides: list[_SideDebugInfo] = []
                        for si in sample_indices:
                            if si in cached and cached[si].side_debug:
                                all_sides.extend(cached[si].side_debug)
                        if all_sides:
                            _show_aggregate_nms_hough_plot(
                                all_sides, f"{len(sample_indices)} frames")
                            open_plot_windows.add(_WINDOW_NMS_AGGREGATE)
                    elif menu_selection == 1:
                        _plot_undetected_counts(_aggregate_detection_stats(
                            cached, sample_indices), f"{len(sample_indices)} frames")
                        open_plot_windows.add(_WINDOW_DIAGNOSTICS)
                    elif menu_selection == 2:
                        _plot_undetected_normalized(_aggregate_detection_stats(
                            cached, sample_indices), f"{len(sample_indices)} frames")
                        open_plot_windows.add(_WINDOW_DIAGNOSTICS)
                    elif menu_selection == 3:
                        _plot_garbage(_aggregate_detection_stats(
                            cached, sample_indices), f"{len(sample_indices)} frames")
                        open_plot_windows.add(_WINDOW_DIAGNOSTICS)
                    elif menu_selection == 4:
                        _show_summary_table(_aggregate_detection_stats(
                            cached, sample_indices), f"{len(sample_indices)} frames")
                        open_plot_windows.add(_WINDOW_DIAGNOSTICS)
                    elif menu_selection == 5:
                        _plot_side_fill(_aggregate_detection_stats(
                            cached, sample_indices), f"{len(sample_indices)} frames")
                        open_plot_windows.add(_WINDOW_DIAGNOSTICS)
                elif key in (27, ord("g"), ord("G")):
                    menu_open = False
                # any other key: keep the menu open, ignore.
                continue

            if key == 27:
                break
            if key in (65363, 2555904, ord("d"), ord("D"), ord(" ")):
                idx = (idx + 1) % len(sample_indices)
                sidebar_scroll = 0
            elif key in (65361, 2424832, ord("a"), ord("A"), ord("p"), ord("P")):
                idx = (idx - 1) % len(sample_indices)
                sidebar_scroll = 0
            elif key in (65360, 2359296):
                idx = 0
                sidebar_scroll = 0
            elif key in (65367, 2293760):
                idx = len(sample_indices) - 1
                sidebar_scroll = 0
            elif key == ord("0"):
                stage = 5
            elif key == ord("1"):
                stage = 0
            elif key == ord("2"):
                stage = 1
            elif key == ord("3"):
                stage = 2
            elif key == ord("4"):
                stage = 3
            elif key == ord("5"):
                stage = 4
            elif key == ord("6"):
                stage = 6
            elif key == ord("7"):
                stage = 7
            elif key in (ord("g"), ord("G")):
                menu_open = True
                menu_selection = 0
            elif key in (ord("x"), ord("X")):
                for wname in open_plot_windows:
                    try:
                        cv2.destroyWindow(wname)
                    except cv2.error:
                        pass
                open_plot_windows.clear()
            elif key in (ord("o"), ord("O")):
                overlay = (overlay + 1) % 3
                sidebar_scroll = 0
            elif key in (ord("m"), ord("M")):
                _switch_to(norm_mode_idx, (score_mode_idx + 1) % len(score_modes),
                           gradient_mode_idx, nms_mode_idx, clahe_mode_idx)
            elif key in (ord("l"), ord("L")):
                _switch_to((norm_mode_idx + 1) % len(norm_modes), score_mode_idx,
                           gradient_mode_idx, nms_mode_idx, clahe_mode_idx)
            elif key in (ord("k"), ord("K")):
                _switch_to(norm_mode_idx, score_mode_idx, (gradient_mode_idx + 1) %
                           len(gradient_modes), nms_mode_idx, clahe_mode_idx)
            elif key in (ord("n"), ord("N")):
                _switch_to(norm_mode_idx, score_mode_idx, gradient_mode_idx,
                           (nms_mode_idx + 1) % len(nms_modes), clahe_mode_idx)
            elif key in (ord("c"), ord("C")):
                _switch_to(norm_mode_idx, score_mode_idx, gradient_mode_idx,
                           nms_mode_idx, (clahe_mode_idx + 1) % len(clahe_modes))
            elif key in (ord("t"), ord("T")):
                # Pure display filter (polygon stages 4/6) — no reprocessing,
                # just changes which already-detected polygons get drawn.
                top_match_only = not top_match_only
            elif key in (65362, 63232):  # Up arrow
                sidebar_scroll -= 40
            elif key in (65364, 63233):  # Down arrow
                sidebar_scroll += 40
            elif key in (65365, 63276):  # Page Up
                sidebar_scroll -= 300
            elif key in (65366, 63277):  # Page Down
                sidebar_scroll += 300
    finally:
        stop_event.set()
        if worker is not None:
            worker.join()
        for wname in open_plot_windows:
            try:
                cv2.destroyWindow(wname)
            except cv2.error:
                pass
        cv2.destroyWindow(title)
        cv2.waitKey(1)


def _process_samples_in_background(
    sequence: SequenceDataset,
    sample_indices: list[int],
    results: dict[int, _ViewerResult],
    lock: Lock,
    stop_event: Event,
    debug: bool,
    score_mode: str = "density",
    done_event: Event | None = None,
    magnitude_normalization_mode: str = "local",
    gradient_mode: str = "gaussian_derivative",
    use_canny_nms: bool = False,
    use_clahe: bool = False,
) -> None:
    for position, sample_index in enumerate(sample_indices, start=1):
        if stop_event.is_set():
            return

        sample = sequence[sample_index]
        with lock:
            results[sample_index] = _ViewerResult(
                sample=sample, status="processing")

        print(
            f"Processing viewer image {position}/{len(sample_indices)}: {sample.filename} "
            f"(score_mode={score_mode}, norm_mode={magnitude_normalization_mode}, gradient_mode={gradient_mode}, "
            f"use_nms={use_canny_nms}, use_clahe={use_clahe})"
        )
        try:
            if debug:
                detections, elapsed_ms, stages = process_image_debug(
                    sample, run_polygon_detection=True, score_mode=score_mode,
                    magnitude_normalization_mode=magnitude_normalization_mode,
                    gradient_mode=gradient_mode, use_canny_nms=use_canny_nms, use_clahe=use_clahe)
                side_debug = _compute_side_debug(sample, stages)
                iou_by_ann_id, det_precision, det_recall, det_f1 = _compute_iou_metrics(
                    sample, stages)
            else:
                detections, elapsed_ms = process_image(
                    sample, run_polygon_detection=True, score_mode=score_mode,
                    magnitude_normalization_mode=magnitude_normalization_mode,
                    gradient_mode=gradient_mode, use_canny_nms=use_canny_nms, use_clahe=use_clahe)
                stages = None
                side_debug = None
                iou_by_ann_id, det_precision, det_recall, det_f1 = None, None, None, None
        except Exception:
            with lock:
                results[sample_index] = _ViewerResult(
                    sample=sample,
                    status="error",
                    error=traceback.format_exc(),
                )
            continue

        with lock:
            results[sample_index] = _ViewerResult(
                sample=sample,
                status="done",
                detections=detections,
                elapsed_ms=elapsed_ms,
                debug_stages=stages,
                side_debug=side_debug,
                iou_by_ann_id=iou_by_ann_id,
                det_precision=det_precision,
                det_recall=det_recall,
                det_f1=det_f1,
            )

    # Only reached if the loop ran to completion without stop_event firing —
    # marks this mode's results as safe to cache and reuse without reprocessing.
    if done_event is not None:
        done_event.set()


_ZOOM_STEP = 1.2
_ZOOM_MAX = 20.0


def _make_zoom_mouse_callback(zoom_state: dict):
    """cv2 mouse callback: wheel to zoom, left-drag to pan while zoomed."""

    def _on_mouse(event: int, x: int, y: int, flags: int, _param: object) -> None:
        if event == cv2.EVENT_MOUSEWHEEL:
            delta = flags >> 16  # signed wheel amount is packed into the high bits
            old_scale = zoom_state["scale"]
            if delta > 0:
                new_scale = min(old_scale * _ZOOM_STEP, _ZOOM_MAX)
            else:
                new_scale = max(old_scale / _ZOOM_STEP, 1.0)
            zoom_state["scale"] = new_scale
        elif event == cv2.EVENT_LBUTTONDOWN:
            zoom_state["dragging"] = True
            zoom_state["drag_last"] = (x, y)
        elif event == cv2.EVENT_MOUSEMOVE:
            if zoom_state["dragging"] and zoom_state["scale"] > 1.0 and zoom_state["cx"] is not None:
                last_x, last_y = zoom_state["drag_last"]
                dx, dy = x - last_x, y - last_y
                zoom_state["cx"] -= dx / zoom_state["scale"]
                zoom_state["cy"] -= dy / zoom_state["scale"]
                zoom_state["drag_last"] = (x, y)
        elif event == cv2.EVENT_LBUTTONUP:
            zoom_state["dragging"] = False

    return _on_mouse


# small source images (e.g. a downscaled test crop) get bumped up to at least this wide
_MIN_DISPLAY_WIDTH = 900


def _upscale_small_frame(frame: np.ndarray) -> np.ndarray:
    """Integer-scale small frames up to a comfortable minimum viewing width.

    A frame rendered from a tiny source image (e.g. a manually downscaled
    test crop) is otherwise stuck at native pixel size — technically
    correct, but too small to read text/markers or interact with
    comfortably. INTER_NEAREST keeps pixel edges crisp (useful for a
    debug tool inspecting individual pixels) instead of blurring them.
    """
    h, w = frame.shape[:2]
    if w >= _MIN_DISPLAY_WIDTH:
        return frame
    factor = max(1, -(-_MIN_DISPLAY_WIDTH // w))  # ceil division
    return cv2.resize(frame, (w * factor, h * factor), interpolation=cv2.INTER_NEAREST)


def _apply_zoom(frame: np.ndarray, zoom_state: dict) -> np.ndarray:
    """Crop-and-resize `frame` around zoom_state's center to simulate zoom."""
    scale = zoom_state["scale"]
    h, w = frame.shape[:2]
    if zoom_state["cx"] is None:
        zoom_state["cx"] = w / 2.0
        zoom_state["cy"] = h / 2.0
    if scale <= 1.0:
        return frame

    crop_w = w / scale
    crop_h = h / scale
    cx = float(np.clip(zoom_state["cx"], crop_w /
               2.0, max(crop_w / 2.0, w - crop_w / 2.0)))
    cy = float(np.clip(zoom_state["cy"], crop_h /
               2.0, max(crop_h / 2.0, h - crop_h / 2.0)))
    zoom_state["cx"], zoom_state["cy"] = cx, cy

    x0 = int(round(cx - crop_w / 2.0))
    y0 = int(round(cy - crop_h / 2.0))
    x1 = int(round(x0 + crop_w))
    y1 = int(round(y0 + crop_h))
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(w, x1), min(h, y1)
    if x1 <= x0 or y1 <= y0:
        return frame

    crop = frame[y0:y1, x0:x1]
    return cv2.resize(crop, (w, h), interpolation=cv2.INTER_LINEAR)
