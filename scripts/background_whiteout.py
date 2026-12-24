"""Replace a real crop's background (the corner regions outside the actual
sign shape -- sky, poles, wires, grass) with the SAME background value the
matching template uses there, before scoring.

Why: real crops and clean SVG-rendered templates share the same overall
canvas shape (e.g. a square with a diamond inscribed for diamond-mounted
signs), but the *content* of the corners outside the sign shape differs
completely -- the template's corners are a flat, deliberately neutral fill
(gray 114 for rotated square templates, chosen specifically so the corner
background doesn't read as a strong edge feature -- see eval_tm_type_
classifier.py's base_rotation_deg comment), while the real crop's corners
are whatever was actually behind the sign in the photo. Every scorer used
this session treats those corner pixels as part of the comparison (ZNCC's
mean/std, HOG's cell histograms, gradient's masked points can still catch
corner edges, BBS's point cloud) -- real background noise there pollutes
statistics that should only be about the sign itself.

The background region is detected per-template via flood-fill from all 4
corners (not a fixed color/threshold), so this works regardless of whether
a given template's background is the gray 114 padding, plain white, or
something else -- whatever color is actually flood-connected to the
template's own corners is treated as background and matched in the crop.

Usage: python background_whiteout.py  (visual sanity check on one example)
"""

import sys
from pathlib import Path

import cv2
import numpy as np

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

TOLERANCE = 10  # flood-fill loDiff/upDiff


def background_mask(template_gray: np.ndarray, tolerance: int = TOLERANCE) -> np.ndarray:
    """Boolean mask, same shape as template_gray: True where a pixel is
    flood-connected to at least one of the 4 corners within `tolerance`."""
    h, w = template_gray.shape[:2]
    combined = np.zeros((h, w), dtype=bool)
    seeds = [(0, 0), (0, w - 1), (h - 1, 0), (h - 1, w - 1)]
    for sy, sx in seeds:
        flood_mask = np.zeros((h + 2, w + 2), dtype=np.uint8)
        cv2.floodFill(
            template_gray.copy(),
            flood_mask,
            (sx, sy),
            255,
            loDiff=tolerance,
            upDiff=tolerance,
            flags=8 | cv2.FLOODFILL_MASK_ONLY,
        )
        combined |= flood_mask[1:-1, 1:-1].astype(bool)
    return combined


def whiteout_background(crop_gray: np.ndarray, template_gray: np.ndarray, tolerance: int = TOLERANCE) -> np.ndarray:
    """crop_gray and template_gray must already be the same size (resize the
    template to the crop's size first, same convention as every scorer this
    session). Returns a copy of crop_gray with the template's background
    region replaced by that region's own background value."""
    mask = background_mask(template_gray, tolerance)
    if not np.any(mask):
        return crop_gray
    bg_value = int(round(float(template_gray[mask].mean())))
    result = crop_gray.copy()
    result[mask] = bg_value
    return result


def _demo() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    from eval_tm_type_classifier import build_test_set, render_all_templates
    from eval_gradient_vs_zncc import MARGIN_PX, STEP
    from polygon_recognition.polygon_ops import _score_tm_single

    sys.path.insert(0, str(Path.home() / "sodik" / "src"))

    templates_by_class = render_all_templates()
    test_by_class = build_test_set()
    crop_path = test_by_class["no_electricity"][0]
    crop_gray = np.array(Image.open(crop_path).convert("L"))
    height, width = crop_gray.shape[:2]

    best_key, best_score = None, -2.0
    for key, tg in templates_by_class["no_electricity"].items():
        s = _score_tm_single(crop_gray, tg, margin_px=MARGIN_PX, step=STEP)
        if s > best_score:
            best_score, best_key = s, key
    template_gray_full = templates_by_class["no_electricity"][best_key]
    resized_template = cv2.resize(template_gray_full, (width, height), interpolation=cv2.INTER_AREA)

    mask = background_mask(resized_template)
    cleaned = whiteout_background(crop_gray, resized_template)
    new_score = _score_tm_single(cleaned, template_gray_full, margin_px=MARGIN_PX, step=STEP)

    fig, axes = plt.subplots(1, 4, figsize=(12, 3.2))
    axes[0].imshow(crop_gray, cmap="gray")
    axes[0].set_title("1. Real crop (original)")
    axes[1].imshow(resized_template, cmap="gray")
    axes[1].set_title(f"2. Template ({best_key})")
    axes[2].imshow(mask, cmap="gray")
    axes[2].set_title("3. Detected background\n(flood-filled from corners)")
    axes[3].imshow(cleaned, cmap="gray")
    axes[3].set_title("4. Crop with background\nmatched to template")
    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(f"ZNCC score: {best_score:.3f} (original) -> {new_score:.3f} (background matched)")
    plt.tight_layout()
    out_path = SCRIPTS_DIR / "background_whiteout_demo.png"
    fig.savefig(out_path, dpi=130)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    _demo()
