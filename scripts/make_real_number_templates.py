"""Builds SVG templates only for the kilometre-post numbers that really occur in our crops.

Labels (group key -> "KKK/D") were read by eye from the largest crop of every track
(scripts/real_number_labels/stanicnik_labels.json; '?' = unreadable, trailing letters Z/P dropped).
Output: templates_real_numbers/stanicnik/stanicnik_split_<KKK>_<D>[_yellow].svg in the same layout as templates/stanicnik.
Usage: python scripts/make_real_number_templates.py
"""

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
labels = json.load(open(ROOT / "scripts/real_number_labels/stanicnik_labels.json"))
out = ROOT / "templates_real_numbers/stanicnik"
out.mkdir(parents=True, exist_ok=True)
SVG = """<svg width="300" height="350" viewBox="0 0 300 350" xmlns="http://www.w3.org/2000/svg">
<rect width="300" height="350" rx="18" fill="{fill}"/>
<rect width="300" height="350" rx="18" fill="none" stroke="black" stroke-width="4"/>
<text x="150.0" y="172.0" font-family="Helvetica Neue" font-weight="bold" font-size="140" text-anchor="middle" fill="black">{top}</text>
<text x="150.0" y="292.0" font-family="Helvetica Neue" font-weight="bold" font-size="140" text-anchor="middle" fill="black">{bottom}</text>
</svg>
"""
numbers = sorted({m.groups() for v in labels.values() if (m := re.fullmatch(r"(\d{3})/(\d)[A-Z]?", v))})
for top, bottom in numbers:
    for suffix, fill in (("", "#F7F6F2"), ("_yellow", "#F4C542")):
        (out / f"stanicnik_split_{top}_{bottom}{suffix}.svg").write_text(SVG.format(fill=fill, top=top, bottom=bottom))
print(len(numbers), "numbers,", 2 * len(numbers), "templates ->", out)
