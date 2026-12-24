from PIL import Image

# Letterbox-style fill color (matches the common YOLO convention) -- a
# neutral mid-gray so the padding doesn't push the per-channel mean toward
# black or white and isn't confusable with any sign's own background color.
PAD_FILL = (114, 114, 114)

# How much bigger than the detector's own bbox the expanded square crop is,
# before clamping to the source frame -- matches augment_templates.py's
# SQUARE_CANVAS_SCALE_RANGE, so train and inference see the same (small)
# amount of real background around the sign.
#
# Was 1.6 -- badly wrong for elongated signs (sign_before_stop ~4.9:1,
# prepare_for_semaphore ~0.25:1): the square side is margin * the bbox's
# LONGER dimension, so for a 4.9:1 sign the short dimension ends up
# occupying only ~1/(1.6*4.9) =~ 13% of the square's area -- almost the
# whole crop is background. Confirmed by re-scoring the pre-existing
# 98.2%-accuracy checkpoint against crops built with the old 1.6 margin: it
# dropped to 81.3%, with sign_before_stop and prepare_for_semaphore (the
# two most elongated classes) collapsing to 2.4% / 12.2% -- the model
# wasn't wrong, the crop just didn't show it enough sign anymore.
BBOX_MARGIN_SCALE = 1.1


def expand_bbox_to_square(
    bbox: tuple[int, int, int, int], width: int, height: int, margin: float = BBOX_MARGIN_SCALE
) -> tuple[int, int, int, int]:
    """Expands an (x0, y0, x1, y1) detector bbox to a square `margin` times
    its own longer side, centered on the original box, using real pixels
    from the source frame -- not a synthetic fill. Shifts the square within
    the frame bounds first (keeping it square) before clamping, so it only
    loses squareness when the frame itself is smaller than the desired
    square; pad_to_square is the fallback for that remaining edge case.
    """
    x0, y0, x1, y1 = bbox
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    side = max(x1 - x0, y1 - y0) * margin
    half = side / 2
    nx0, ny0, nx1, ny1 = cx - half, cy - half, cx + half, cy + half

    if nx0 < 0:
        nx1 -= nx0
        nx0 = 0
    if ny0 < 0:
        ny1 -= ny0
        ny0 = 0
    if nx1 > width:
        nx0 -= nx1 - width
        nx1 = width
    if ny1 > height:
        ny0 -= ny1 - height
        ny1 = height

    nx0, ny0 = max(0, nx0), max(0, ny0)
    nx1, ny1 = min(width, nx1), min(height, ny1)
    return int(round(nx0)), int(round(ny0)), int(round(nx1)), int(round(ny1))


def pad_to_square(img: Image.Image, fill: tuple[int, int, int] = PAD_FILL) -> Image.Image:
    """Pads a crop to a square with a constant-color border instead of
    letting a downstream Resize squash it to a different aspect ratio.

    Sign crops come in very different aspect ratios (a narrow rychlostnik
    speed plate vs. a near-square diamond sign), so a plain
    transforms.Resize((H, W)) distorts the sign's actual proportions --
    sometimes severely (ratios up to ~6:1 seen in our real crops). Padding
    first keeps the original aspect ratio intact; only after padding does a
    Resize scale it uniformly.

    Must be used identically at train and inference time -- a model trained
    on padded squares sees a systematically different image than one fed a
    plain squashed resize, so the two are not interchangeable.
    """
    w, h = img.size
    if w == h:
        return img
    size = max(w, h)
    canvas = Image.new(img.mode, (size, size), fill)
    canvas.paste(img, ((size - w) // 2, (size - h) // 2))
    return canvas
