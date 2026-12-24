"""Generate vector (SVG) templates for the `sklonovnik` sign category.

Unlike rychlostnik/stanicnik, this doesn't design new geometry from scratch --
it reuses the exact plate/triangle/digit-slot layout already hand-authored in
the existing templates/sklonovnik_{increase,decrease}_numbers.svg (a black
square plate, a white triangle pointing up for "increase" / down for
"decrease", a 4-digit slot region for first_number, and a 2-digit slot region
in RED inside the triangle for second_number), just replacing their gray/red
placeholder `<rect>` blocks with real digit strokes at the same coordinates --
lowest-risk way to add real numbers without re-deriving geometry that was
already correct.

`SklonovnikAttributes` (annotation_classes.py): first_number (rendered as 4
digits, black, outside the triangle), second_number (2 digits, red, inside
the triangle -- presumably the gradient/slope value, the sign's key info),
increasing (bool -- which base template/triangle direction to use).

Usage: python generate_sklonovnik_templates.py
Output: templates/sklonovnik/sklonovnik_<increase|decrease>_<first>_<second>.svg
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from _digit_glyphs import digit_paths, make_digit_chains

TEMPLATES_DIR = Path(__file__).resolve().parent.parent / "templates" / "sklonovnik"

# --- fixed geometry, taken verbatim from the existing hand-authored
# sklonovnik_{increase,decrease}_numbers.svg -----------------------------
PLATE = '<rect width="450" height="500" transform="matrix(-1 0 0 -1 450 500)" fill="white"/>\n' \
        '<rect width="450" height="500" transform="matrix(-1 0 0 -1 450 500)" fill="black"/>'

# first_number slot: 4 digits, each occupying a 57 x 90 box, 15 gap
FIRST_SLOT_W, FIRST_SLOT_H, FIRST_SLOT_GAP = 57.0, 90.0, 15.0
FIRST_SLOT_X0 = 88.5
FIRST_STROKE_T = 12.0

# second_number slot: 2 digits, each 56.5 x 120, in red, inside the triangle
SECOND_SLOT_W, SECOND_SLOT_H, SECOND_SLOT_GAP = 56.5, 120.0, 19.5
SECOND_SLOT_X0 = 159.0
SECOND_STROKE_T = 16.0

VARIANTS = {
    "increase": {
        "triangle": '<path d="M25 285H425L225 25L25 285Z" fill="white"/>',
        "white_bg_rect": '<rect width="400" height="190" transform="translate(25 285)" fill="white"/>',
        "first_y": 335.0,
        "second_y": 165.0,
    },
    "decrease": {
        "triangle": '<path d="M425 215L25 215L225 475L425 215Z" fill="white"/>',
        "white_bg_rect": '<rect width="400" height="190" transform="translate(25 25)" fill="white"/>',
        "first_y": 75.0,
        "second_y": 215.0,
    },
}

FIRST_CHAINS = make_digit_chains(FIRST_SLOT_W, FIRST_SLOT_H, FIRST_STROKE_T)
SECOND_CHAINS = make_digit_chains(SECOND_SLOT_W, SECOND_SLOT_H, SECOND_STROKE_T)


def build_svg(direction: str, first_number: int, second_number: int | None) -> str:
    # SklonovnikAttributes.second_number is Optional -- confirmed against a
    # real crop (a recurring "1600"-only sign, no second/red number visible
    # at all) that this isn't just a schema formality, real signs really do
    # sometimes omit it
    v = VARIANTS[direction]
    first_s = f"{first_number:04d}"

    first_paths = []
    dy_first = v["first_y"] + FIRST_SLOT_H
    for i, ch in enumerate(first_s):
        dx = FIRST_SLOT_X0 + i * (FIRST_SLOT_W + FIRST_SLOT_GAP)
        first_paths.extend(digit_paths(FIRST_CHAINS, ch, dx, dy_first))

    first_strokes = "\n".join(
        f'<path d="{d}" fill="none" stroke="black" stroke-width="{FIRST_STROKE_T:.0f}" '
        f'stroke-linecap="round" stroke-linejoin="round"/>'
        for d in first_paths
    )

    second_strokes = ""
    if second_number is not None:
        second_s = f"{second_number:02d}"
        second_paths = []
        dy_second = v["second_y"] + SECOND_SLOT_H
        for i, ch in enumerate(second_s):
            dx = SECOND_SLOT_X0 + i * (SECOND_SLOT_W + SECOND_SLOT_GAP)
            second_paths.extend(digit_paths(SECOND_CHAINS, ch, dx, dy_second))
        second_strokes = "\n".join(
            f'<path d="{d}" fill="none" stroke="#FF0000" stroke-width="{SECOND_STROKE_T:.0f}" '
            f'stroke-linecap="round" stroke-linejoin="round"/>'
            for d in second_paths
        )

    return f'''<svg width="450" height="500" viewBox="0 0 450 500" fill="none" xmlns="http://www.w3.org/2000/svg">
{PLATE}
{v["white_bg_rect"]}
{first_strokes}
{v["triangle"]}
{second_strokes}
</svg>
'''


# Position (first_number, e.g. hectometer marker) x gradient value
# (second_number, e.g. per-mille slope) -- meaning not confirmed against a
# real spec sheet, just varied digit-count-consistent examples.
COMBOS = [
    (1250, 12), (2005, 8), (3140, 25), (450, 6),
    (1875, 18), (2630, 3), (990, 15), (3305, 22),
]
# first_number-only examples -- second_number omitted entirely, confirmed
# as a real variant (see build_svg's docstring note)
SINGLE_COMBOS = [1600, 1200, 800, 2450]


def main() -> None:
    TEMPLATES_DIR.mkdir(parents=True, exist_ok=True)
    written = []
    for direction in ("increase", "decrease"):
        for first, second in COMBOS:
            key = f"sklonovnik_{direction}_{first}_{second}"
            (TEMPLATES_DIR / f"{key}.svg").write_text(build_svg(direction, first, second))
            written.append(key)
        for first in SINGLE_COMBOS:
            key = f"sklonovnik_{direction}_{first}_single"
            (TEMPLATES_DIR / f"{key}.svg").write_text(build_svg(direction, first, None))
            written.append(key)

    print(f"Wrote {len(written)} templates to {TEMPLATES_DIR}")
    for k in written:
        print(f"  {k}.svg")


if __name__ == "__main__":
    main()
