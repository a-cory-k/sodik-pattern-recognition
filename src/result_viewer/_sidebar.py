import cv2
import numpy as np

from ._common import _scale_for_width, _category_color
from ._metrics import _SideDebugInfo

_SIDEBAR_W = 400
_SIDEBAR_BG = (18, 18, 18)
_FONT = cv2.FONT_HERSHEY_SIMPLEX
_FONT_BOLD = cv2.FONT_HERSHEY_DUPLEX
_FS = 0.40       # main font scale
_FS_SM = 0.33    # small font scale
_LH = 18         # line height px

_COL_BADGE = 10   # side index circle center-x
_COL_LEN = 22   # side length in px
_COL_BAR = 58   # fill bar left edge  (width=44)
_COL_PCT = 106  # fill % text
_COL_GAP = 136  # gap value
_COL_EP = 178  # edge pixel count (Ep)
_COL_OSF = 210  # orient side fill
_COL_EO = 250  # edge orientation
_COL_SCORE = 288  # hough score
# combined match confidence (angle * rho * overlap * length agreement)
_COL_CONF = 328


def _fill_color(fill: float) -> tuple[int, int, int]:
    """Red→yellow→green via HSV hue 0–60 (OpenCV H range [0,180])."""
    hue = int(np.clip(fill, 0.0, 1.0) * 60)
    bgr = cv2.cvtColor(
        np.array([[[hue, 240, 220]]], dtype=np.uint8), cv2.COLOR_HSV2BGR)[0, 0]
    return int(bgr[0]), int(bgr[1]), int(bgr[2])


def _sidebar_content_height(side_debug: list[_SideDebugInfo]) -> int:
    groups: dict[int | None, list[_SideDebugInfo]] = {}
    for s in side_debug:
        groups.setdefault(s.annotation_id, []).append(s)
    y = 36
    for sides in groups.values():
        y += _LH + 2   # annotation header
        y += _LH - 2   # column headers
        y += len(sides) * (_LH + 1)
        y += 10        # divider
    return y


def _render_side_debug_sidebar(
    canvas: np.ndarray,
    side_debug: list[_SideDebugInfo],
    scroll: int = 0,
    stage: int = -1,
    iou_by_ann_id: dict[int | None, float] | None = None,
    det_precision: float | None = None,
    det_recall: float | None = None,
    det_f1: float | None = None,
) -> np.ndarray:
    """Draw index markers on canvas sides, then append a scrollable metrics sidebar."""
    _draw_side_index_markers(canvas, side_debug, stage=stage)
    sidebar = _build_metric_sidebar(
        canvas.shape[0], side_debug, scroll, stage,
        iou_by_ann_id=iou_by_ann_id,
        det_precision=det_precision,
        det_recall=det_recall,
        det_f1=det_f1,
    )
    sep = np.full((canvas.shape[0], 1, 3), 50, dtype=np.uint8)
    return np.concatenate([canvas, sep, sidebar], axis=1)


_COLOR_SEGMENT_FOUND = (60, 220, 60)    # green  — segment detected
_COLOR_SEGMENT_MISSING = (50, 50, 230)    # red    — segment not found


def _draw_side_index_markers(
    canvas: np.ndarray,
    side_debug: list[_SideDebugInfo],
    stage: int = -1,
) -> None:
    scale = _scale_for_width(canvas.shape[1])
    radius = round(9 * scale)
    font_scale = 0.32 * scale
    for info in side_debug:
        if stage == 3:
            color = _COLOR_SEGMENT_FOUND if info.best_S > 0.0 else _COLOR_SEGMENT_MISSING
        else:
            color = _fill_color(info.side_fill)
        p1 = (int(round(info.x1)), int(round(info.y1)))
        p2 = (int(round(info.x2)), int(round(info.y2)))
        cv2.line(canvas, p1, p2, (255, 255, 255),
                 max(1, round(5 * scale)), cv2.LINE_AA)
        cv2.line(canvas, p1, p2, color, max(1, round(3 * scale)), cv2.LINE_AA)

        mx = int(round((info.x1 + info.x2) * 0.5))
        my = int(round((info.y1 + info.y2) * 0.5))
        cv2.circle(canvas, (mx, my), radius, (20, 20, 20), -1)
        cv2.circle(canvas, (mx, my), radius, color, 2)
        label = str(info.side_index)
        tw = cv2.getTextSize(label, _FONT, font_scale, 1)[0][0]
        cv2.putText(canvas, label, (mx - tw // 2, my + round(4 * scale)),
                    _FONT, font_scale, (255, 255, 255), 1, cv2.LINE_AA)


def _stage_col_headers(stage: int) -> list[tuple[int, str]]:
    if stage == 0:   # original+GT
        return [(_COL_LEN, "len")]
    if stage == 1:   # magnitude
        return [(_COL_LEN, "len"), (_COL_BAR, "mean_mag")]
    if stage == 2:   # edges
        return [(_COL_LEN, "len"), (_COL_BAR, "fill"), (_COL_PCT, "%"), (_COL_GAP, "gap"), (_COL_EP, "ep")]
    if stage == 3:   # segments
        return [(_COL_LEN, "len"), (_COL_OSF, "osf"), (_COL_EO, "eo"), (_COL_SCORE, "S"), (_COL_CONF, "conf")]
    if stage == 4:   # polygons
        return [(_COL_LEN, "len"), (_COL_BAR, "fill"), (_COL_PCT, "%"), (_COL_SCORE, "score")]
    return [  # all (-1)
        (_COL_LEN, "len"), (_COL_BAR, "fill"), (_COL_PCT, "%"),
        (_COL_GAP, "gap"), (_COL_EP, "ep"), (_COL_OSF, "osf"),
        (_COL_EO, "eo"), (_COL_SCORE, "score"), (_COL_CONF, "conf"),
    ]


def _build_metric_sidebar(
    height: int,
    side_debug: list[_SideDebugInfo],
    scroll: int = 0,
    stage: int = -1,
    iou_by_ann_id: dict[int | None, float] | None = None,
    det_precision: float | None = None,
    det_recall: float | None = None,
    det_f1: float | None = None,
) -> np.ndarray:
    panel = np.full((height, _SIDEBAR_W, 3), _SIDEBAR_BG, dtype=np.uint8)

    groups: dict[int | None, list[_SideDebugInfo]] = {}
    for s in side_debug:
        groups.setdefault(s.annotation_id, []).append(s)

    content_h = _sidebar_content_height(side_debug)
    pad = 10
    sb_w = 5
    y = 36 - scroll

    col_headers = _stage_col_headers(stage)
    show_fill_bar = stage in (2, 4, -1)

    # IoU summary block at top (polygon stage only)
    if stage == 4 and (det_precision is not None or det_recall is not None):
        def _fmt(v: float | None) -> str:
            return f"{v:.2f}" if v is not None and not np.isnan(v) else "n/a"
        sy = 32
        cv2.putText(panel, "Detection metrics (IoU>=0.3)", (pad, sy),
                    _FONT, _FS_SM, (100, 100, 100), 1, cv2.LINE_AA)
        sy += _LH
        cv2.putText(panel, f"P={_fmt(det_precision)}  R={_fmt(det_recall)}  F1={_fmt(det_f1)}", (pad, sy),
                    _FONT, _FS, (180, 200, 230), 1, cv2.LINE_AA)
        sy += _LH + 4
        cv2.line(panel, (pad, sy), (_SIDEBAR_W -
                 sb_w - pad, sy), (45, 45, 45), 1)
        y = sy + 8 - scroll
    show_mean_mag = stage == 1
    show_pct = stage in (2, 4, -1)
    show_gap_ep = stage in (2, -1)
    show_osf_eo = stage in (3, -1)
    show_score = stage in (3, 4, -1)
    show_conf = stage in (3, -1)

    for ann_id, sides in groups.items():
        if y >= height:
            break

        hdr_text = sides[0].label if sides else f"id={ann_id}"
        if 0 <= y < height:
            cv2.rectangle(panel, (0, max(0, y - 14)),
                          (_SIDEBAR_W - sb_w, y + 4), (35, 35, 35), -1)
            cv2.putText(panel, hdr_text, (pad, y), _FONT_BOLD,
                        _FS, (200, 200, 200), 1, cv2.LINE_AA)
            if iou_by_ann_id is not None and ann_id in iou_by_ann_id:
                iou_val = iou_by_ann_id[ann_id]
                iou_color = _fill_color(iou_val)
                iou_str = f"IoU={iou_val:.2f}"
                tw = cv2.getTextSize(iou_str, _FONT, _FS_SM, 1)[0][0]
                cv2.putText(panel, iou_str, (_SIDEBAR_W - sb_w - tw - pad, y),
                            _FONT, _FS_SM, iou_color, 1, cv2.LINE_AA)
        y += _LH + 2

        if 0 <= y < height:
            for col_x, col_name in col_headers:
                cv2.putText(panel, col_name, (col_x, y), _FONT,
                            _FS_SM, (80, 80, 80), 1, cv2.LINE_AA)
        y += _LH - 2

        for info in sides:
            if y >= height:
                break
            if y + _LH <= 0:
                y += _LH + 1
                continue
            color = _fill_color(info.side_fill)
            cy = int(np.clip(y - 5, 7, height - 1))

            cv2.circle(panel, (_COL_BADGE + 6, cy), 7, color, -1)
            idx_lbl = str(info.side_index)
            iw = cv2.getTextSize(idx_lbl, _FONT, 0.28, 1)[0][0]
            cv2.putText(panel, idx_lbl, (_COL_BADGE + 6 - iw // 2, cy + 3),
                        _FONT, 0.28, (10, 10, 10), 1, cv2.LINE_AA)

            def _put(x: int, text: str, col: tuple = (180, 180, 180)) -> None:
                if 0 <= y < height:
                    cv2.putText(panel, text, (x, y - 1), _FONT,
                                _FS_SM, col, 1, cv2.LINE_AA)

            _put(_COL_LEN, f"{info.side_length:.0f}px", (130, 130, 130))

            if show_fill_bar:
                bar_w = 44
                bar_y0 = int(np.clip(y - 9, 0, height - 2))
                bar_y1 = int(np.clip(y - 1, bar_y0 + 1, height - 1))
                cv2.rectangle(panel, (_COL_BAR, bar_y0),
                              (_COL_BAR + bar_w, bar_y1), (45, 45, 45), -1)
                fw = int(np.clip(info.side_fill, 0.0, 1.0) * bar_w)
                if fw > 0:
                    cv2.rectangle(panel, (_COL_BAR, bar_y0),
                                  (_COL_BAR + fw, bar_y1), color, -1)
                cv2.rectangle(panel, (_COL_BAR, bar_y0),
                              (_COL_BAR + bar_w, bar_y1), (70, 70, 70), 1)

            if show_mean_mag:
                mag_color = (int(180 * info.mean_mag),
                             int(140 * info.mean_mag + 60), 200)
                _put(_COL_BAR, f"{info.mean_mag:.3f}", mag_color)

            if show_pct:
                _put(_COL_PCT, f"{info.side_fill:.0%}", color)
            if show_gap_ep:
                _put(_COL_GAP, f"{info.largest_gap:.0f}px")
                _put(_COL_EP,  f"{info.ep}")
            if show_osf_eo:
                osf_val = info.orient_side_fill
                _put(_COL_OSF, f"{osf_val:.2f}" if not np.isnan(
                    osf_val) else "n/a")
                _put(_COL_EO,  f"{info.eo:.2f}")
            if show_score:
                if stage == 3:
                    s_col = (50, 50, 230) if info.best_S == 0.0 else (
                        80, 200, 80)
                    s_txt = "none" if info.best_S == 0.0 else f"{info.best_S:.0f}"
                    _put(_COL_SCORE, s_txt, s_col)
                else:
                    _put(_COL_SCORE, f"{info.hough_score:.0f}")
            if show_conf:
                conf_txt = "-" if info.best_S == 0.0 else f"{info.match_confidence:.0%}"
                _put(_COL_CONF, conf_txt, _fill_color(info.match_confidence))

            y += _LH + 1

        y += 3
        if 0 <= y < height:
            cv2.line(panel, (pad, y), (_SIDEBAR_W -
                     sb_w - pad, y), (45, 45, 45), 1)
        y += 6

    if content_h > height:
        track_x0, track_x1 = _SIDEBAR_W - sb_w, _SIDEBAR_W - 1
        cv2.rectangle(panel, (track_x0, 0),
                      (track_x1, height), (35, 35, 35), -1)
        thumb_h = max(24, int(height * height / content_h))
        thumb_y = int(scroll * (height - thumb_h) / max(1, content_h - height))
        thumb_y = int(np.clip(thumb_y, 0, height - thumb_h))
        cv2.rectangle(panel, (track_x0, thumb_y), (track_x1,
                      thumb_y + thumb_h), (100, 100, 100), -1)

    return panel


def _build_recognition_sidebar(height: int, recognition_results: list, scroll: int = 0) -> np.ndarray:
    panel = np.full((height, _SIDEBAR_W, 3), _SIDEBAR_BG, dtype=np.uint8)
    pad = 10
    sb_w = 5

    if 0 <= 32 < height:
        count_str = f"{len(recognition_results)} sign(s) recognized"
        cv2.putText(panel, count_str, (pad, 32), _FONT,
                    _FS_SM, (90, 90, 90), 1, cv2.LINE_AA)

    if not recognition_results:
        if 0 <= 58 < height:
            cv2.putText(panel, "no polygons detected", (pad, 58),
                        _FONT, _FS, (60, 60, 60), 1, cv2.LINE_AA)
        return panel

    row_h = _LH * 3 + 10
    content_h = 50 + len(recognition_results) * row_h
    y = 50 - scroll

    for r in recognition_results:
        if y >= height:
            break
        if y + row_h <= 0:
            y += row_h
            continue

        color = _category_color(r.category_name)
        cy = int(np.clip(y + 8, 8, height - 1))

        # Badge
        cv2.circle(panel, (_COL_BADGE + 6, cy), 8, color, -1)
        lbl = str(r.polygon_index)
        lw = cv2.getTextSize(lbl, _FONT, 0.30, 1)[0][0]
        cv2.putText(panel, lbl, (_COL_BADGE + 6 - lw // 2, cy + 4),
                    _FONT, 0.30, (10, 10, 10), 1, cv2.LINE_AA)

        # Category name
        if 0 <= y + _LH < height:
            cv2.putText(panel, r.category_name, (28, y + _LH),
                        _FONT_BOLD, _FS, (210, 210, 210), 1, cv2.LINE_AA)

        # Score bar
        bar_y = y + _LH * 2
        if 0 <= bar_y < height:
            bar_w = _SIDEBAR_W - sb_w - 28 - pad - 52
            score_norm = float(np.clip((r.score + 1.0) / 2.0, 0.0, 1.0))
            bw = int(score_norm * bar_w)
            cv2.rectangle(panel, (28, bar_y - 9),
                          (28 + bar_w, bar_y - 2), (40, 40, 40), -1)
            if bw > 0:
                cv2.rectangle(panel, (28, bar_y - 9),
                              (28 + bw, bar_y - 2), color, -1)
            cv2.putText(panel, f"score {r.score:.3f}", (28 + bar_w + 4, bar_y),
                        _FONT, _FS_SM, (140, 140, 140), 1, cv2.LINE_AA)

        # Template key (small)
        key_y = y + _LH * 3 - 2
        if 0 <= key_y < height:
            cv2.putText(panel, r.template_key, (28, key_y),
                        _FONT, _FS_SM, (65, 65, 65), 1, cv2.LINE_AA)

        y += row_h
        if 0 <= y - 3 < height:
            cv2.line(panel, (pad, y - 3), (_SIDEBAR_W -
                     sb_w - pad, y - 3), (40, 40, 40), 1)

    # Scrollbar
    if content_h > height:
        track_x0, track_x1 = _SIDEBAR_W - sb_w, _SIDEBAR_W - 1
        cv2.rectangle(panel, (track_x0, 0),
                      (track_x1, height), (35, 35, 35), -1)
        thumb_h = max(24, int(height * height / content_h))
        thumb_y = int(np.clip(scroll * (height - thumb_h) /
                      max(1, content_h - height), 0, height - thumb_h))
        cv2.rectangle(panel, (track_x0, thumb_y), (track_x1,
                      thumb_y + thumb_h), (100, 100, 100), -1)

    return panel
