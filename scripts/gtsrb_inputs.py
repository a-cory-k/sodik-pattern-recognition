"""Inputs for evaluating the template matcher on GTSRB (German road signs).

Crop  : official test image cut to its ROI (tight sign box), resized to SIDE x SIDE.
Template: StVO SVG rendered with alpha, cut to its alpha bounding box, resized to
          SIDE x SIDE. The alpha silhouette (triangle / disc / octagon ...) is the
          foreground mask, like the template-guessed mask of the railway fallback path.

Paths are arguments, nothing is hard-coded.
"""

import csv
import io
from pathlib import Path

import cairosvg
import cv2
import numpy as np
from PIL import Image

SIDE = 64


def load_templates(svg_dir: Path, side: int = SIDE):
    """-> (class ids, gray uint8 [n,side,side], rgb uint8 [n,side,side,3], mask bool [n,side,side])"""
    ids, gray, rgb, masks = [], [], [], []
    for svg in sorted(Path(svg_dir).glob("*.svg")):
        png = cairosvg.svg2png(url=str(svg), output_height=4 * side)
        rgba = np.asarray(Image.open(io.BytesIO(png)).convert("RGBA"))
        alpha = rgba[..., 3]
        ys, xs = np.nonzero(alpha > 127)
        rgba = rgba[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
        rgba = cv2.resize(rgba, (side, side), interpolation=cv2.INTER_AREA)
        a = rgba[..., 3:4].astype(np.float32) / 255
        comp = (rgba[..., :3] * a + 255 * (1 - a)).astype(np.uint8)
        ids.append(int(svg.name[:2]))
        rgb.append(comp)
        gray.append(cv2.cvtColor(comp, cv2.COLOR_RGB2GRAY))
        masks.append(rgba[..., 3] > 127)
    return ids, np.stack(gray), np.stack(rgb), np.stack(masks)


def load_test_rows(test_dir: Path, gt_csv: Path):
    """-> list of (path, class id, (x1, y1, x2, y2))"""
    rows = []
    with open(gt_csv) as f:
        for r in csv.DictReader(f, delimiter=";"):
            roi = tuple(int(r[k]) for k in ("Roi.X1", "Roi.Y1", "Roi.X2", "Roi.Y2"))
            rows.append((Path(test_dir) / r["Filename"], int(r["ClassId"]), roi))
    return rows


def load_crop(path: Path, roi, side: int = SIDE):
    """-> (gray uint8, rgb uint8) both side x side"""
    rgb = np.asarray(Image.open(path).convert("RGB"))
    x1, y1, x2, y2 = roi
    rgb = cv2.resize(rgb[y1:y2 + 1, x1:x2 + 1], (side, side), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), rgb


if __name__ == "__main__":
    import sys

    svg_dir, test_dir, gt_csv, out_png = map(Path, sys.argv[1:5])
    ids, tg, trgb, tm = load_templates(svg_dir)
    rows = load_test_rows(test_dir, gt_csv)
    by_class = {i: [r for r in rows if r[1] == i] for i in ids}
    rng = np.random.default_rng(0)
    cell = 64
    sheet = np.full((((len(ids) + 2) // 3) * (cell + 4) + 8, 3 * (cell * 6 + 12), 3), 255, np.uint8)
    for n, cid in enumerate(ids):
        gy, gx = (n // 3) * (cell + 4) + 2, (n % 3) * (cell * 6 + 12) + 2
        tile = [trgb[n], np.where(tm[n][..., None], trgb[n], 0).astype(np.uint8)]
        for p, _, roi in (by_class[cid][i] for i in rng.integers(0, len(by_class[cid]), 4)):
            tile.append(load_crop(p, roi)[1])
        for k, t in enumerate(tile):
            sheet[gy:gy + cell, gx + k * cell:gx + (k + 1) * cell] = t
    Image.fromarray(sheet).save(out_png)
    print(len(ids), "templates,", len(rows), "test crops ->", out_png)
