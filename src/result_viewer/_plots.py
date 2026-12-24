import cv2
import numpy as np

from ._metrics import _SideDebugInfo

_WINDOW_NMS_AGGREGATE = "NMS vs S (all frames)"
_WINDOW_DIAGNOSTICS = "Detection Diagnostics"

_MENU_ITEMS = [
    "NMS vs S (all frames)",
    "Undetected lines/pixels - count",
    "Undetected lines/pixels - normalized",
    "Garbage segments",
    "Summary table",
    "Side fill (all frames)",
]


def _show_aggregate_nms_hough_plot(all_sides: list[_SideDebugInfo], title: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    groups: dict[str, list[_SideDebugInfo]] = {}
    for s in all_sides:
        groups.setdefault(s.label, []).append(s)

    palette = ["#4a90d9", "#e07b39", "#5cb85c",
               "#9b59b6", "#e74c3c", "#1abc9c"]
    n = len(groups)
    cols = min(n, 3)
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(
        5 * cols, 4 * rows), squeeze=False)

    for i, (gname, gsides) in enumerate(groups.items()):
        ax = axes[i // cols][i % cols]
        color = palette[i % len(palette)]
        xs = [s.side_fill for s in gsides]
        ys = [s.best_S for s in gsides]
        found = [s.best_S > 0 for s in gsides]
        ax.scatter(
            [x for x, f in zip(xs, found) if f],
            [y for y, f in zip(ys, found) if f],
            color=color, s=30, alpha=0.6, zorder=3, label="found",
        )
        ax.scatter(
            [x for x, f in zip(xs, found) if not f],
            [y for y, f in zip(ys, found) if not f],
            color="#e74c3c", s=30, alpha=0.5, marker="x", zorder=3, label="missing",
        )
        ax.set_xlabel("NMS fill", fontsize=9)
        ax.set_ylabel("S", fontsize=9)
        ax.set_xlim(-0.05, 1.1)
        ax.set_title(gname, fontsize=10, color=color)
        ax.legend(fontsize=7)
        ax.grid(alpha=0.25)

    for j in range(n, rows * cols):
        axes[j // cols][j % cols].set_visible(False)

    fig.suptitle(f"NMS vs S — all frames ({title})", fontsize=11)
    fig.tight_layout()

    fig.canvas.draw()
    buf = np.frombuffer(fig.canvas.buffer_rgba(), dtype=np.uint8)
    buf = buf.reshape((*fig.canvas.get_width_height()[::-1], 4))
    plt.close(fig)

    bgr = cv2.cvtColor(buf, cv2.COLOR_RGBA2BGR)
    cv2.imshow(_WINDOW_NMS_AGGREGATE, bgr)
    cv2.waitKey(1)


def _show_matplotlib_figure(fig, window_name: str) -> None:
    import matplotlib.pyplot as plt

    fig.canvas.draw()
    buf = np.frombuffer(fig.canvas.buffer_rgba(), dtype=np.uint8)
    buf = buf.reshape((*fig.canvas.get_width_height()[::-1], 4))
    plt.close(fig)
    bgr = cv2.cvtColor(buf, cv2.COLOR_RGBA2BGR)
    cv2.imshow(window_name, bgr)
    cv2.waitKey(1)


def _plot_undetected_counts(stats: dict, title_suffix: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(11, 8))

    detected_undetected = [
        (axes[0][0], "GT sides (count)", "count",
         stats["detected_sides"], stats["undetected_sides"], "{:.0f}"),
        (axes[0][1], "GT side pixels (count)", "pixels",
         stats["detected_pixels"], stats["undetected_pixels"], "{:.0f}"),
    ]
    for ax, subtitle, ylabel, detected, undetected, fmt in detected_undetected:
        bars = ax.bar(["detected", "undetected"], [
                      detected, undetected], color=["#5cb85c", "#e74c3c"])
        ax.set_title(subtitle)
        ax.set_ylabel(ylabel)
        for bar, value in zip(bars, [detected, undetected]):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), fmt.format(value),
                    ha="center", va="bottom", fontsize=9)

    per_frame = stats["per_frame"]
    frame_numbers = per_frame["frame_numbers"]

    per_frame_plots = [
        (axes[1][0], "Undetected lines per frame",
         "undetected sides", per_frame["undetected_sides"]),
        (axes[1][1], "Undetected pixels per frame",
         "undetected side-pixels", per_frame["undetected_pixels"]),
    ]
    for ax, subtitle, ylabel, values in per_frame_plots:
        ax.plot(frame_numbers, values, color="#e74c3c",
                linewidth=1, marker="o", markersize=2)
        ax.set_title(subtitle)
        ax.set_xlabel("frame #")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.25)

    fig.suptitle(f"Undetected lines/pixels — {title_suffix}", fontsize=11)
    fig.tight_layout()
    _show_matplotlib_figure(fig, _WINDOW_DIAGNOSTICS)


def _plot_undetected_normalized(stats: dict, title_suffix: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    total_sides = max(1, stats["total_sides"])
    total_pixels = max(1e-9, stats["total_pixels"])
    line_frac = [stats["detected_sides"] / total_sides,
                 stats["undetected_sides"] / total_sides]
    pixel_frac = [stats["detected_pixels"] / total_pixels,
                  stats["undetected_pixels"] / total_pixels]

    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for ax, frac, name in zip(axes, [line_frac, pixel_frac], ["lines", "pixels"]):
        bars = ax.bar(["detected", "undetected"], frac,
                      color=["#5cb85c", "#e74c3c"])
        ax.set_ylim(0, 1)
        ax.set_title(f"{name} (normalized)")
        for bar, value in zip(bars, frac):
            ax.text(bar.get_x() + bar.get_width() / 2, value, f"{value:.1%}",
                    ha="center", va="bottom", fontsize=9)

    fig.suptitle(
        f"Undetected lines/pixels (normalized) — {title_suffix}", fontsize=11)
    fig.tight_layout()
    _show_matplotlib_figure(fig, _WINDOW_DIAGNOSTICS)


def _plot_garbage(stats: dict, title_suffix: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    matched = stats["matched_segments"]
    garbage = stats["garbage_segments"]
    total = max(1, matched + garbage)

    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    bars = axes[0].bar(["matched", "garbage"], [
                       matched, garbage], color=["#5cb85c", "#e07b39"])
    axes[0].set_title("Detected segments (count)")
    for bar, value in zip(bars, [matched, garbage]):
        axes[0].text(bar.get_x() + bar.get_width() / 2, bar.get_height(), str(value),
                     ha="center", va="bottom", fontsize=9)

    pie_values = [matched, garbage] if (matched + garbage) > 0 else [1, 0]
    axes[1].pie(
        pie_values,
        labels=["matched", "garbage"],
        colors=["#5cb85c", "#e07b39"],
        autopct="%1.1f%%",
    )
    axes[1].set_title("Garbage ratio")

    fig.suptitle(f"Garbage segments — {title_suffix}", fontsize=11)
    fig.tight_layout()
    _show_matplotlib_figure(fig, _WINDOW_DIAGNOSTICS)


def _show_summary_table(stats: dict, title_suffix: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = [
        ("GT sides", str(stats["detected_sides"]), str(
            stats["undetected_sides"]), str(stats["total_sides"])),
        ("GT side pixels", f'{stats["detected_pixels"]:.0f}',
         f'{stats["undetected_pixels"]:.0f}', f'{stats["total_pixels"]:.0f}'),
        ("Segments", str(stats["matched_segments"]), str(
            stats["garbage_segments"]), str(stats["total_segments"])),
    ]
    col_labels = ["", "detected / matched", "undetected / garbage", "total"]

    fig, ax = plt.subplots(figsize=(7.5, 2.4))
    ax.axis("off")
    table = ax.table(
        cellText=[[name, *vals] for name, *vals in rows],
        colLabels=col_labels,
        cellLoc="center",
        loc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 1.8)
    fig.suptitle(f"Detection summary — {title_suffix}", fontsize=11)
    fig.tight_layout()
    _show_matplotlib_figure(fig, _WINDOW_DIAGNOSTICS)


def _plot_side_fill(stats: dict, title_suffix: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fills = np.asarray(stats["side_fill_values"], dtype=np.float64)
    detected = np.asarray(stats["side_fill_detected"], dtype=bool)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))

    bins = np.linspace(0.0, 1.0, 21)
    ax = axes[0]
    if fills.size > 0:
        ax.hist([fills[detected], fills[~detected]], bins=bins, stacked=True,
                color=["#5cb85c", "#e74c3c"], label=["detected", "undetected"])
        ax.legend(fontsize=8)
    ax.set_xlim(0, 1)
    ax.set_xlabel("side fill (NMS coverage)")
    ax.set_ylabel("side count")
    ax.set_title("Side fill distribution (all sides, all frames)")
    ax.grid(alpha=0.25)

    per_frame = stats["per_frame"]
    ax = axes[1]
    ax.plot(per_frame["frame_numbers"], per_frame["mean_side_fill"],
            color="#4a90d9", linewidth=1, marker="o", markersize=2)
    ax.set_ylim(0, 1)
    ax.set_xlabel("frame #")
    ax.set_ylabel("mean side fill")
    ax.set_title("Mean side fill per frame")
    ax.grid(alpha=0.25)

    fig.suptitle(f"Side fill — {title_suffix}", fontsize=11)
    fig.tight_layout()
    _show_matplotlib_figure(fig, _WINDOW_DIAGNOSTICS)


def _draw_plots_menu(canvas: np.ndarray, selected_index: int) -> None:
    pad = 14
    line_h = 26
    w = 380
    footer_lines = 2  # hint text below the selectable items
    h = pad * 2 + line_h * (len(_MENU_ITEMS) + 1 + footer_lines)
    x0 = max(8, (canvas.shape[1] - w) // 2)
    y0 = max(8, (canvas.shape[0] - h) // 2)
    y1 = min(canvas.shape[0] - 1, y0 + h)
    x1 = min(canvas.shape[1] - 1, x0 + w)

    sub = canvas[y0:y1, x0:x1]
    cv2.addWeighted(np.full_like(sub, 15), 0.85, sub, 0.15, 0, sub)
    canvas[y0:y1, x0:x1] = sub
    cv2.rectangle(canvas, (x0, y0), (x1, y1), (90, 90, 90), 1)

    ty = y0 + pad + 16
    cv2.putText(canvas, "Plots menu", (x0 + pad, ty),
                cv2.FONT_HERSHEY_DUPLEX, 0.55, (230, 230, 230), 1, cv2.LINE_AA)
    ty += line_h

    for i, item in enumerate(_MENU_ITEMS):
        if i == selected_index:
            cv2.rectangle(canvas, (x0 + 6, ty - 17),
                          (x1 - 6, ty + 6), (70, 55, 20), -1)
            color = (110, 200, 255)
            text = f"> {item}"
            weight = cv2.FONT_HERSHEY_DUPLEX
        else:
            color = (170, 170, 170)
            text = f"  {item}"
            weight = cv2.FONT_HERSHEY_SIMPLEX
        cv2.putText(canvas, text, (x0 + pad, ty),
                    weight, 0.46, color, 1, cv2.LINE_AA)
        ty += line_h

    ty += 4
    cv2.putText(canvas, "up/down = move   Enter = select", (x0 + pad, ty),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (130, 130, 130), 1, cv2.LINE_AA)
    ty += line_h
    cv2.putText(canvas, "Esc = cancel   x (anytime) = close plot windows", (x0 + pad, ty),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (130, 130, 130), 1, cv2.LINE_AA)
