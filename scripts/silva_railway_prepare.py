"""Render the railway templates as RGBA PNGs for the Silva & Fernandes generator (scripts/silva_generator.py).
File names are CLASSID_K.png, class ids = order of railway_split_c16.json["classes"]. Alpha = foreground mask used by the template matcher
(diamond-mounted signs are rotated by 45 degrees exactly as in the matcher; the corners outside the diamond are transparent).
Usage: uv run python scripts/silva_railway_prepare.py OUT_DIR"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path[:0] = ["scripts", "src"]
from background_mask_exclude import foreground_mask_for_template
from color_scorer import render_all_templates_color

out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
classes = json.load(open("docs/paper_draft/resnet_results/railway_split_c16.json"))["classes"]
G = render_all_templates_color()
n = 0
for cid, cn in enumerate(classes):
    for k, (key, rgb) in enumerate(sorted(G[cn].items())):
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        fg = foreground_mask_for_template(gray).astype(np.uint8) * 255
        cv2.imwrite(str(out / f"{cid}_{k}.png"), np.dstack([cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), fg])); n += 1
    print(cid, cn, len(G[cn]), "templates")
print(n, "templates written to", out)
