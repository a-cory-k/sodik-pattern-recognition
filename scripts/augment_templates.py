"""Synthesize photo-realistic training/eval variants from SVG sign templates.

Renders each SVG in templates/ and composites it onto real background patches
(sampled from the project's own unannotated railway footage: good_light,
dawn_fog_gloom, evening_night, rain), with a small rotation/perspective jitter
and photo-realistic degradation (brightness/contrast/color cast, blur, sensor
noise, JPEG re-compression). Purpose: templates are clean vector renders with
no real-world context, which was found to hurt CNN-embedding-based template
matching (see scripts/sign_classifier_exploration.ipynb, "domain gap" section)
— this tries to close that gap without needing any new manually-labeled data.

Four passes per template:
  1. "normal"  — VARIANTS_PER_TEMPLATE, split evenly across all 4 conditions,
     mild degradation (see photo_degrade).
  2. "hard"    — HARD_VARIANTS_PER_TEMPLATE, evening_night background only,
     amplified noise/blur/compression — for harder evaluation cases (dark,
     grainy frames), on top of (not replacing) the normal pass.
  3. "lowvis"  — LOWVIS_VARIANTS_PER_TEMPLATE, squashed aspect ratio + heavy
     low-contrast/hue-drift/blur — reproduces the specific failure modes
     found by inspecting real crops the reject classifier (sign_binary_
     classifier_v2.pt) was missing: low-contrast stripes barely visible
     against their background, extreme aspect-ratio squashing when a very
     wide/narrow real crop gets forced into the model's square input, and
     occasional off-color paint variants.
  4. "lowres"  — LOWRES_VARIANTS_PER_TEMPLATE, downscale-then-upscale to a
     size matching real small/distant crops (see simulate_low_resolution) —
     targets the type classifier's measured error correlation with crop
     size (misclassified real crops measured ~47px median width vs ~79px
     for correctly-classified ones), which blur/noise degradation on a
     full-resolution render doesn't reproduce: a small crop never had that
     detail to begin with, it isn't just a blurred version of a sharp one.
  5. "square"  — SQUARE_VARIANTS_PER_TEMPLATE, square canvas just barely
     bigger than the sign's own tight bbox (SQUARE_CANVAS_SCALE_RANGE,
     1.0-1.15x -- a sliver of real background at the corners when rotated,
     nothing more). Gives the model real square, real-background-cornered
     input without teaching it to expect a mostly-background frame.
     Replaces an earlier "margin"/"small" pair (canvas up to 3x the bbox,
     sign shrunk to a fraction of the frame) that made real retrains worse,
     not better (val_loss got worse every epoch after epoch 1) -- turns out
     a detector crop this loose essentially never happens in practice, so
     training on it just taught the model to expect background that isn't
     there at inference. Real background context belongs on the real-crop
     side (cropped_signs_square / expand_bbox_to_square in inference.py),
     not manufactured synthetically at this scale.

Usage: python augment_templates.py
Output: ~/Desktop/augmented_templates/<template_key>/variant_NN_<condition>.png
        (hard/lowvis/lowres/margin/small-pass files get a matching suffix so
        they never collide with the normal pass and can be told apart /
        excluded easily. Re-running is safe and incremental —
        generate_variants skips any variant file that already exists, so
        adding a new pass to an already-populated augmented_templates/ only
        writes the new files.)
"""

import os
import random
import sys
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

import cv2
import numpy as np

from dataset import SequenceDataset
from polygon_recognition.polygon_ops import get_svg_manager, load_svg_templates, render_svg_template

random.seed(0)
np.random.seed(0)

TEMPLATES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "templates")
OUT_ROOT = Path.home() / "Desktop" / "augmented_templates"
RENDER_SIZE = 320          # long-side render size; short side follows the
                           # template's own aspect ratio (see get_render_size)

# Real crops are cropped tight to the annotated bbox (aspect ratios ~0.8-1.0,
# confirmed by sampling actual cropped_signs/ files) — barely any margin.
# A small canvas margin (just enough to reveal corner slivers when rotated)
# matches that far better than a big scenic border around the sign.
CANVAS_SCALE = 1.12
N_BACKGROUND_FRAMES_PER_CONDITION = 20

VARIANTS_PER_TEMPLATE = 60       # normal pass, split evenly across all conditions
HARD_VARIANTS_PER_TEMPLATE = 20  # extra pass: evening_night + heavier noise
LOWVIS_VARIANTS_PER_TEMPLATE = 20  # extra pass: squashed aspect ratio + heavy
                                    # low-contrast/hue-drift/blur -- targets
                                    # the failure modes found by inspecting
                                    # real crops the reject classifier missed
                                    # (see checkpoints/*/notes.txt)
LOWRES_VARIANTS_PER_TEMPLATE = 20  # extra pass: simulated small-crop resolution
                                    # loss -- targets the type classifier's
                                    # measured error correlation with crop
                                    # size (median width ~47px for misclassified
                                    # real crops vs ~79px for correct ones,
                                    # some sources as small as ~20px median)
SQUARE_VARIANTS_PER_TEMPLATE = 40  # extra pass: square canvas, minimal real-
                                    # background margin (see module docstring)

# canvas_scale is relative to the sign's own tight rotated bbox side (not
# CANVAS_SCALE, which stays reserved for the tight normal/hard/lowvis canvas)
# -- kept deliberately close to 1.0, see module docstring for why
# tightened around classifier_preprocessing.BBOX_MARGIN_SCALE (1.1) --
# train should see the same margin distribution the real test/inference
# crops get, not just "some square with a bit of background": a mismatch
# there is what made a same-margin real crop tank an old, mismatched-
# trained checkpoint's accuracy on elongated classes (sign_before_stop,
# prepare_for_semaphore) even after the margin itself was cut from 1.6 to
# 1.1 -- the model had never seen that framing during training at all.
SQUARE_CANVAS_SCALE_RANGE = (1.05, 1.15)
MAX_MARGIN_CANVAS_SIDE = 420  # hard cap in pixels, see generate_variants

# Templates that are the *only* SVG for their class (no sibling variants to
# pool with, unlike e.g. no_electricity's 4 templates or prepare_semaphore's
# 12) end up with far less effective visual diversity per class even at the
# same VARIANTS_PER_TEMPLATE — confirmed as the two weakest real-crop classes
# after fine-tuning (begin_elevated_electricity, turn_on_electricity). Not a
# generic aspect-ratio-driven rule like base_rotation_deg because this is
# about which templates happen to be their class's only representative, not
# a geometric property — so it's an explicit, documented list, revisit if
# more templates are added for these classes.
WEAK_TEMPLATE_MULTIPLIER: dict[str, float] = {
    "begin_elevated_electricity": 3.0,
    "turm_on_electricity": 3.0,  # sic — typo in the actual filename
    # 2026-08-20: no_electricity has 4 template variants (base/forward/left/
    # right), so its class gets 4x the synthetic volume (640) that a
    # single-template class like these two gets (160) -- prepare_low_
    # electricity and way_prohibited both confuse with no_electricity in
    # the live model (23 real crops false-positived into no_electricity,
    # 12+11 respectively), so bumping them to the same per-class volume as
    # no_electricity is the direct, obvious lever, given both templates
    # were already confirmed correct (genuinely plain designs, not a
    # missing-pictogram bug like rychlostnik/radiovnik).
    "prepare_low_electricity": 4.0,
    "way_prohibited": 4.0,
    # put_down_pantograf added alongside the two above -- same single-
    # template/160-image starting point, and improved when it rode along
    # with the initial broader 8-class bump (+7.0pp on the full identical
    # real-crop comparison), so it's kept.
    "put_down_pantograf": 4.0,
    # 2026-08-20: the same 4x bump was tried on the remaining single-template
    # 160-image classes too (end_of_platform, lift_pantograf, prepare_turn_
    # off_electricity, sign_before_stop, turn_off_electricity), on the theory
    # that the volume/coverage imbalance argument should generalize to any
    # under-represented class, not just the ones already caught confusing
    # with no_electricity. Reverted: on an identical-image-set comparison
    # against the pre-bump checkpoint, end_of_platform alone regressed
    # sharply (-17.0pp, likely a high-variance class rather than one that
    # responds to volume), which outweighed the gains elsewhere and made the
    # net change slightly negative overall. The other four had no diagnosed
    # problem and no real crops available to confirm any benefit either way
    # (prepare_turn_off_electricity has zero real test crops at all), so
    # there was no evidence-backed reason to keep them boosted. Scope
    # narrowed back to just the three classes with confirmed, measured
    # improvement.
}

# (sequence name, needs annotation filtering). Sequences other than
# good_light have zero annotations at all, so every frame is safe to use
# as-is; good_light does have annotations, so it's filtered to only the
# unannotated frames (no risk of a real sign leaking into a "background").
BACKGROUND_CONDITIONS = [
    ("good_light", True),
    ("dawn_fog_gloom", False),
    ("evening_night", False),
    ("rain", False),
]


def get_render_size(ratio: float) -> tuple[int, int]:
    """(width, height) for rendering a template with aspect ratio `ratio`
    (width/height), with the longer side fixed at RENDER_SIZE. Templates
    are far from square (e.g. sign_before_stop is ~4.9:1, prepare_semaphore_*
    is 1:4) — rendering everything to a fixed square stretched them badly.
    """
    if ratio >= 1:
        return RENDER_SIZE, round(RENDER_SIZE / ratio)
    return round(RENDER_SIZE * ratio), RENDER_SIZE


def base_rotation_deg(ratio: float) -> float:
    """In-plane rotation (degrees) the physical sign is mounted at, before
    per-variant jitter. Exactly-square pictogram templates (aspect ratio
    1.0, e.g. begin_elevated_electricity, no_electricity, way_prohibited,
    put_down_pantograf) are physically mounted "diamond"-style, rotated 45deg
    — confirmed by comparing every square-template class against its real
    photographed crops (all show diamond mounting, none axis-aligned).
    Elongated board signs (sign_before_stop, prepare_semaphore_*) are always
    mounted level, and so is the near-square-but-deliberately-not sklonovnik_*
    pentagon (ratio 0.9, confirmed level in real crops too) — hence a tight
    tolerance around 1.0 rather than "roughly square". Driven by aspect ratio
    (not a class name list) so it generalizes to any template, present or
    future.
    """
    return 45.0 if 0.98 <= ratio <= 1.02 else 0.0


def rotated_bbox_size(w: float, h: float, angle_deg: float) -> tuple[float, float]:
    """Axis-aligned bounding box of a w x h rectangle rotated by angle_deg."""
    angle = np.deg2rad(angle_deg)
    cos_a, sin_a = abs(np.cos(angle)), abs(np.sin(angle))
    return w * cos_a + h * sin_a, w * sin_a + h * cos_a


def load_background_pools() -> dict[str, list[np.ndarray]]:
    """One real-photo pool per weather/lighting condition."""
    pools: dict[str, list[np.ndarray]] = {}
    for seq_name, needs_filter in BACKGROUND_CONDITIONS:
        ds = SequenceDataset(os.path.join(os.environ["SODIK_DATA_ROOT"], "FoxCom", seq_name))
        if needs_filter:
            candidates = [i for i, s in enumerate(ds.samples) if not s.annotations]
        else:
            candidates = list(range(len(ds)))
        random.shuffle(candidates)
        images = []
        for idx in candidates[:N_BACKGROUND_FRAMES_PER_CONDITION]:
            sample = ds[idx]
            if sample.image is not None:
                images.append(sample.image)
        pools[seq_name] = images
        print(f"  [{seq_name}] {len(images)} background frames loaded")
    return pools


def random_background_patch(images: list[np.ndarray], w: int, h: int) -> np.ndarray:
    bg = random.choice(images)
    bh, bw = bg.shape[:2]
    if bw < w or bh < h:
        scale = max(w / bw, h / bh) * 1.05
        bg = cv2.resize(bg, (int(bw * scale) + 1, int(bh * scale) + 1))
        bh, bw = bg.shape[:2]
    x0 = random.randint(0, bw - w)
    y0 = random.randint(0, bh - h)
    return bg[y0:y0 + h, x0:x0 + w].copy()


def warp_sign_onto_background(
    sign_bgr: np.ndarray,
    background: np.ndarray,
    base_angle_deg: float = 0.0,
    oblique_prob: float = 0.0,
    oblique_strength_range: tuple[float, float] = (0.15, 0.4),
) -> np.ndarray:
    """Place `sign_bgr` (fills its own frame entirely — no transparency) at
    `base_angle_deg` (the sign's real-world mounting angle, e.g. 45 for a
    diamond-mounted pictogram) plus a random small rotation/perspective
    jitter inside `background`, revealing real background at the corners
    where the rotated sign no longer covers the canvas.

    With probability `oblique_prob`, instead of the normal mild independent
    per-corner jitter, simulates a genuine raking viewing angle: one whole
    edge of the sign is pushed toward its opposite edge (like a card tilted
    away from the camera), rather than 4 independently-jittered corners.
    Added after the reject-threshold classifier's worst false rejections
    turned out to all be real signs photographed at a steep oblique angle
    (near edge-on) — well outside what the +-5% independent corner jitter
    can produce, since that gives random keystoning, not a coherent tilt.
    """
    sh, sw = sign_bgr.shape[:2]
    ch, cw = background.shape[:2]

    margin_x = (cw - sw) / 2.0
    margin_y = (ch - sh) / 2.0
    src = np.float32([[0, 0], [sw, 0], [sw, sh], [0, sh]])  # TL, TR, BR, BL

    max_rot_deg = 14.0
    max_persp = 0.05
    # Negated: in image coords (y grows downward) this rotation formula is
    # visually clockwise for positive angle, opposite of the counterclockwise
    # convention real-world "diamond mounting" (base_angle_deg=45) needs —
    # confirmed by comparing rendered rotations directly against real crops
    # (e.g. turn_on_electricity's "U" bracket only lands upright, matching
    # photos, at -angle; the un-negated version put it sideways).
    angle = np.deg2rad(-(base_angle_deg + random.uniform(-max_rot_deg, max_rot_deg)))
    cos_a, sin_a = np.cos(angle), np.sin(angle)
    cx, cy = sw / 2.0, sh / 2.0

    # Guarded behind oblique_prob > 0 so that oblique_prob=0.0 consumes
    # exactly zero extra random() calls — otherwise every subsequent draw
    # (background choice, jitter, degradation) silently shifts out of sync
    # with a fixed random.seed(0), even though this feature is "disabled".
    # That RNG-offset bug (not retraining noise) is what made the oblique
    # rollback fail to reproduce the original pre-oblique dataset/results.
    apply_oblique = oblique_prob > 0 and random.random() < oblique_prob
    if apply_oblique:
        axis = random.choice(["horizontal", "vertical"])  # which edge pair compresses
        strength = random.uniform(*oblique_strength_range)
        squeeze_first_pair = random.random() < 0.5

    dst = []
    for i, (x, y) in enumerate(src):
        # rotate around center
        rx = cx + (x - cx) * cos_a - (y - cy) * sin_a
        ry = cy + (x - cx) * sin_a + (y - cy) * cos_a

        if apply_oblique:
            if axis == "horizontal":
                # compress the top edge (0,1) or bottom edge (2,3) toward
                # the vertical centerline -- simulates looking up/down at
                # an angle at a rectangular board.
                in_far_pair = i in (0, 1) if squeeze_first_pair else i in (2, 3)
                if in_far_pair:
                    rx = cx + (rx - cx) * (1 - strength)
            else:
                # compress the left edge (0,3) or right edge (1,2) toward
                # the horizontal centerline -- simulates a steep sideways
                # (near edge-on) viewing angle.
                in_far_pair = i in (0, 3) if squeeze_first_pair else i in (1, 2)
                if in_far_pair:
                    ry = cy + (ry - cy) * (1 - strength)
        else:
            # perspective jitter per corner
            rx += random.uniform(-max_persp, max_persp) * sw
            ry += random.uniform(-max_persp, max_persp) * sh

        # place within the bigger canvas (centered, with margin)
        dst.append([rx + margin_x, ry + margin_y])
    dst = np.float32(dst)

    M = cv2.getPerspectiveTransform(src, dst)
    warped_sign = cv2.warpPerspective(sign_bgr, M, (cw, ch))
    mask = cv2.warpPerspective(
        np.full((sh, sw), 255, dtype=np.uint8), M, (cw, ch))
    # feather the mask edge slightly so the composite seam isn't razor-sharp
    mask = cv2.GaussianBlur(mask, (5, 5), 0)

    mask_f = (mask.astype(np.float32) / 255.0)[:, :, None]
    composite = background.astype(np.float32) * \
        (1 - mask_f) + warped_sign.astype(np.float32) * mask_f
    return np.clip(composite, 0, 255).astype(np.uint8)


def fade_sign(
    sign_bgr: np.ndarray,
    prob: float = 0.35,
    desaturate_range: tuple[float, float] = (0.3, 0.75),
    lighten_range: tuple[float, float] = (0, 25),
) -> np.ndarray:
    """Randomly simulate sun/weather-bleached paint on the sign plate itself
    (applied before compositing onto the background, so it reads as material
    weathering, not a lighting/scene effect). Desaturating in HSV naturally
    affects colored fills (orange/blue) far more than the white/black icon
    strokes and border, which already have near-zero saturation — matching
    how real faded signs still read clearly while their color washes out.
    """
    if random.random() >= prob:
        return sign_bgr
    hsv = cv2.cvtColor(sign_bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[:, :, 1] *= (1 - random.uniform(*desaturate_range))
    hsv[:, :, 2] = np.clip(hsv[:, :, 2] + random.uniform(*lighten_range), 0, 255)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)


def add_directional_shading(
    sign_bgr: np.ndarray,
    prob: float = 0.45,
    strength_range: tuple[float, float] = (0.06, 0.22),
) -> np.ndarray:
    """Randomly simulate directional sunlight raking across the sign plate,
    brightening one edge and darkening the opposite. Real crops consistently
    show this — e.g. turn_on_electricity's border is visibly lit on one edge
    and shadowed on the other, and sign_before_stop shows a similar brightness
    gradient across its stripes — from angled sun on the reflective/embossed
    plate, not just a uniform per-photo brightness shift (which photo_degrade
    already covers separately). Applied to the sign only, before compositing,
    as a linear gradient along a random direction.
    """
    if random.random() >= prob:
        return sign_bgr
    h, w = sign_bgr.shape[:2]
    angle = random.uniform(0, 2 * np.pi)
    yy, xx = np.mgrid[0:h, 0:w]
    direction = (xx / w - 0.5) * np.cos(angle) + (yy / h - 0.5) * np.sin(angle)
    direction /= np.abs(direction).max() + 1e-6
    gradient = 1.0 + direction * random.uniform(*strength_range)
    out = sign_bgr.astype(np.float32) * gradient[:, :, None]
    return np.clip(out, 0, 255).astype(np.uint8)


def photo_degrade(
    img: np.ndarray,
    noise_sigma_range: tuple[float, float] = (2, 14),
    blur_prob: float = 0.92,
    blur_sigma_frac_range: tuple[float, float] = (0.005, 0.02),
    jpeg_quality_range: tuple[int, int] = (35, 90),
    contrast_range: tuple[float, float] = (0.75, 1.25),
    hue_shift_range: tuple[float, float] = (0.0, 0.0),
) -> np.ndarray:
    """Photo-realistic degradation. Params are tunable per call so a "hard"
    pass can just widen the ranges / lower jpeg_quality_range instead of
    duplicating this whole function.

    Blur sigma is a fraction of the image's longer side rather than a fixed
    pixel kernel, so it scales automatically with RENDER_SIZE/CANVAS_SCALE.
    Range calibrated against real cropped_signs/ sharpness (Laplacian
    variance at a common 128x128 scale): the previous fixed kernel=3-5 blur
    left synthetic images 20-40x sharper than real crops of small distant
    pictograms (e.g. begin_elevated_electricity: real ~190 vs synthetic
    ~8000) — real photos from a moving train are far blurrier than that.

    contrast_range / hue_shift_range default to the original fixed values
    (contrast was previously hardcoded to uniform(0.75, 1.25); hue shift
    didn't exist) so existing callers are unaffected. A "lowvis" pass widens
    contrast_range toward heavily washed-out and sets a nonzero
    hue_shift_range, to match low-contrast/off-color real crops the reject
    classifier was found to miss (see checkpoints/*/notes.txt).
    """
    out = img.astype(np.float32)

    # brightness / contrast jitter
    brightness = random.uniform(-25, 25)
    contrast = random.uniform(*contrast_range)
    out = (out - 127.5) * contrast + 127.5 + brightness

    # mild color cast (simulates lighting / white balance variation)
    for c in range(3):
        out[:, :, c] *= random.uniform(0.92, 1.08)

    out = np.clip(out, 0, 255).astype(np.uint8)

    # optional hue rotation (odd off-color paint/lighting variants)
    if hue_shift_range != (0.0, 0.0):
        hsv = cv2.cvtColor(out, cv2.COLOR_BGR2HSV).astype(np.int16)
        hsv[:, :, 0] = (hsv[:, :, 0] + int(random.uniform(*hue_shift_range))) % 180
        out = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

    # blur (focus softness / slight motion blur), sigma relative to image
    # size — geometric mean of h/w, not max, so very elongated boards
    # (e.g. sign_before_stop at ~4.9:1) don't get over-blurred relative to
    # their short dimension just because their long dimension is big.
    if random.random() < blur_prob:
        scale = (out.shape[0] * out.shape[1]) ** 0.5
        sigma = random.uniform(*blur_sigma_frac_range) * scale
        k = max(3, int(sigma * 3) | 1)  # odd kernel, ~3 sigma radius
        out = cv2.GaussianBlur(out, (k, k), sigma)

    # gaussian noise (sensor noise)
    noise_sigma = random.uniform(*noise_sigma_range)
    noise = np.random.normal(0, noise_sigma, out.shape).astype(np.float32)
    out = np.clip(out.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    # JPEG re-encode artifact
    quality = random.randint(*jpeg_quality_range)
    ok, encoded = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if ok:
        out = cv2.imdecode(encoded, cv2.IMREAD_COLOR)

    return out


def squash_aspect_ratio(img: np.ndarray, ratio_range: tuple[float, float] = (0.28, 3.6)) -> np.ndarray:
    """Stretches the image to a random new aspect ratio (area roughly
    preserved) and back to its original size. Reproduces the same squash
    distortion a real narrow/wide sign crop (e.g. sign_before_stop at
    185x47) suffers when forced through the classifier's fixed 224x224
    input -- inspected real rejected crops showed exactly this distortion,
    which the normal/hard passes (square-ish canvases only) never produce.
    """
    h, w = img.shape[:2]
    target_ratio = random.uniform(*ratio_range)
    area = w * h
    new_w = max(4, int((area * target_ratio) ** 0.5))
    new_h = max(4, int((area / target_ratio) ** 0.5))
    stretched = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    return cv2.resize(stretched, (w, h), interpolation=cv2.INTER_LINEAR)


def simulate_low_resolution(
    img: np.ndarray,
    min_size_range: tuple[int, int] = (8, 90),
) -> np.ndarray:
    """Downscale to a size matching real small/distant crops, then back up
    to the canvas size with bilinear interpolation. The normal/hard/lowvis
    passes all degrade a full-resolution render with blur/noise/jpeg, but a
    genuinely small real crop isn't just a blurred full-resolution photo --
    it never had those pixels to begin with. `min_size_range` is calibrated
    against real cropped_signs/ widths: correctly-classified real crops
    measured a median width of ~79px, misclassified ones ~47px, and the
    single worst source (SZ_250416_145744, 25% error rate) had a median of
    only ~54.5px. Bilinear (not Lanczos) on the way back up matches the
    classifier's own inference-time resize -- Lanczos/EDSR upscaling was
    tried at eval time and didn't help (see eval_sign_type_after_filter.py),
    since the model is trained on and expects bilinear-degraded detail.
    """
    h, w = img.shape[:2]
    target_long = random.randint(*min_size_range)
    scale = target_long / max(h, w)
    small_w, small_h = max(1, round(w * scale)), max(1, round(h * scale))
    small = cv2.resize(img, (small_w, small_h), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def generate_variants(
    rendered,
    out_dir: Path,
    count: int,
    condition_pools: dict[str, list[np.ndarray]],
    condition_names: list[str],
    canvas_w: int,
    canvas_h: int,
    base_angle_deg: float = 0.0,
    fade_prob: float = 0.35,
    shading_prob: float = 0.0,
    oblique_prob: float = 0.0,
    filename_suffix: str = "",
    aspect_squash_range: tuple[float, float] | None = None,
    lowres_size_range: tuple[int, int] | None = None,
    canvas_scale_range: tuple[float, float] | None = None,
    base_square_side: float | None = None,
    sign_scale_range: tuple[float, float] | None = None,
    skip_existing: bool = True,
    **degrade_kwargs,
) -> int:
    """Generate `count` variants split as evenly as possible across
    `condition_names`, writing to out_dir. Returns number of files actually
    written (skip_existing=True skips any variant whose output file is
    already on disk, so re-running to add a new pass doesn't waste time
    regenerating earlier passes).

    `rendered` is normally a fixed BGR array (every variant is the same base
    render, just degraded/warped differently). It may also be a zero-arg
    callable, invoked fresh for *each* variant -- used for the numeric sign
    categories (rychlostnik/stanicnik/sklonovnik/radiovnik), where the point
    isn't to enumerate every possible number as its own template file (that's
    a combinatorial explosion of files for no benefit) but to have each
    augmented variant show a different random number.
    """
    assignments = [condition_names[i % len(condition_names)] for i in range(count)]
    random.shuffle(assignments)

    written = 0
    for v, condition in enumerate(assignments):
        suffix = f"_{filename_suffix}" if filename_suffix else ""
        out_path = out_dir / f"variant_{v:02d}_{condition}{suffix}.png"
        if skip_existing and out_path.exists():
            continue

        variant_canvas_w, variant_canvas_h = canvas_w, canvas_h
        if canvas_scale_range is not None:
            # square canvas, sized off the sign's own tight bbox side (not
            # canvas_w/canvas_h, which already carry the small CANVAS_SCALE
            # margin from the normal/hard/lowvis passes) -- randomized per
            # variant for margin diversity, not a single fixed amount.
            # Capped at MAX_MARGIN_CANVAS_SIDE: training resizes everything
            # down to 224x224 regardless, so anything past a few multiples
            # of that is wasted decode/resize cost -- an uncapped 3.0x
            # scale on some templates' own large RENDER_SIZE-based bbox hit
            # ~965px squares, making every epoch's file I/O dramatically
            # slower for zero quality benefit (confirmed: this is what made
            # the first retrain attempt with these passes crawl).
            side = min(round(base_square_side * random.uniform(*canvas_scale_range)), MAX_MARGIN_CANVAS_SIDE)
            variant_canvas_w = variant_canvas_h = side

        background = random_background_patch(condition_pools[condition], variant_canvas_w, variant_canvas_h)
        frame = rendered() if callable(rendered) else rendered
        if sign_scale_range is not None:
            # shrink the sign itself before compositing -- reveals more real
            # background around a physically smaller-looking sign, instead
            # of just blurring/downsampling a full-frame one (see lowres)
            shrink = random.uniform(*sign_scale_range)
            fh, fw = frame.shape[:2]
            frame = cv2.resize(
                frame, (max(1, round(fw * shrink)), max(1, round(fh * shrink))),
                interpolation=cv2.INTER_AREA,
            )
        sign = fade_sign(frame, prob=fade_prob)
        sign = add_directional_shading(sign, prob=shading_prob)
        composed = warp_sign_onto_background(
            sign, background, base_angle_deg=base_angle_deg, oblique_prob=oblique_prob,
        )
        final = photo_degrade(composed, **degrade_kwargs)
        if aspect_squash_range is not None:
            final = squash_aspect_ratio(final, aspect_squash_range)
        if lowres_size_range is not None:
            final = simulate_low_resolution(final, lowres_size_range)
        cv2.imwrite(str(out_path), final)
        written += 1
    return written


def main() -> None:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)

    manager = get_svg_manager()
    load_svg_templates(TEMPLATES_DIR, manager)
    # recursive: templates may sit in a per-sign-type subfolder (e.g.
    # templates/rychlostnik/*.svg) as well as flat under templates/
    template_keys = sorted(p.stem for p in Path(TEMPLATES_DIR).glob("**/*.svg"))
    print(f"{len(template_keys)} templates found")

    print("Loading background source frames (one pool per condition)...")
    pools = load_background_pools()
    all_conditions = list(pools.keys())

    total = 0
    for key in template_keys:
        ratio = manager.get_ratio(key)
        render_w, render_h = get_render_size(ratio)
        rendered = render_svg_template(manager, key, render_w, render_h)  # BGR

        base_angle = base_rotation_deg(ratio)
        bbox_w, bbox_h = rotated_bbox_size(render_w, render_h, base_angle)
        # square canvas for every pass, not just "square" -- CANVAS_SCALE
        # (1.12) already sits inside SQUARE_CANVAS_SCALE_RANGE, so this is
        # the same margin as the real crops, just applied uniformly instead
        # of leaving normal/hard/lowvis/lowres non-square (only letterboxed
        # to square later, at train time, by pad_to_square). Train and test
        # need to agree on this from the same file, not converge on it
        # through two different mechanisms -- the elongated-class collapse
        # traced back to exactly this kind of mismatch once already.
        canvas_side = int(max(bbox_w, bbox_h) * CANVAS_SCALE)
        canvas_w = canvas_h = canvas_side

        out_dir = OUT_ROOT / key
        out_dir.mkdir(parents=True, exist_ok=True)

        multiplier = WEAK_TEMPLATE_MULTIPLIER.get(key, 1.0)
        variants_n = round(VARIANTS_PER_TEMPLATE * multiplier)
        hard_variants_n = round(HARD_VARIANTS_PER_TEMPLATE * multiplier)
        lowvis_variants_n = round(LOWVIS_VARIANTS_PER_TEMPLATE * multiplier)
        lowres_variants_n = round(LOWRES_VARIANTS_PER_TEMPLATE * multiplier)
        square_variants_n = round(SQUARE_VARIANTS_PER_TEMPLATE * multiplier)

        # oblique_prob=0.0 -- tried 0.15 (extreme raking-angle variants,
        # aimed at real crops the reject classifier rejected for being
        # photographed near edge-on) but a full retrain came out net worse
        # end-to-end (0.941 vs 0.958) and didn't even fix the specific
        # crops it targeted -- left in the code, disabled, rather than
        # deleted, in case it's worth another look with a different
        # strength range or applied more narrowly.
        n_normal = generate_variants(
            rendered, out_dir, variants_n, pools, all_conditions, canvas_w, canvas_h,
            base_angle_deg=base_angle, oblique_prob=0.0,
        )

        # Hard pass: evening_night only + amplified noise/blur/compression —
        # additive on top of the normal pass (different filename suffix, so
        # nothing gets overwritten and both passes coexist).
        n_hard = generate_variants(
            rendered, out_dir, hard_variants_n, pools, ["evening_night"], canvas_w, canvas_h,
            base_angle_deg=base_angle,
            filename_suffix="hard",
            noise_sigma_range=(15, 40),
            blur_prob=0.98,
            blur_sigma_frac_range=(0.02, 0.05),
            jpeg_quality_range=(20, 55),
        )

        # Low-visibility pass: squashed aspect ratio + heavily reduced
        # contrast + off-color hue drift + strong blur — additive on top of
        # the normal/hard passes (own filename suffix, own failure profile).
        n_lowvis = generate_variants(
            rendered, out_dir, lowvis_variants_n, pools, all_conditions, canvas_w, canvas_h,
            base_angle_deg=base_angle,
            filename_suffix="lowvis",
            aspect_squash_range=(0.28, 3.6),
            contrast_range=(0.35, 0.75),
            hue_shift_range=(-12, 12),
            noise_sigma_range=(10, 30),
            blur_prob=0.95,
            blur_sigma_frac_range=(0.015, 0.04),
            jpeg_quality_range=(25, 65),
        )

        # Low-resolution pass: simulates a genuinely small real crop (see
        # simulate_low_resolution) -- own failure profile from the other
        # three passes, which all assume a full-resolution source image.
        n_lowres = generate_variants(
            rendered, out_dir, lowres_variants_n, pools, all_conditions, canvas_w, canvas_h,
            base_angle_deg=base_angle,
            filename_suffix="lowres",
            # floor raised from 8 to 28 -- below ~25px a downscale/upscale
            # round-trip isn't "a small crop" anymore, it's an unrecognizable
            # smear (confirmed by inspection: sub-15px samples were pure
            # mush, not a plausible distant-sign photo)
            lowres_size_range=(28, 90),
        )

        # tight rotated-bbox side, decoupled from CANVAS_SCALE -- the base
        # unit the square pass's own canvas scale multiplies
        base_side = max(bbox_w, bbox_h)

        # Square pass: square canvas just barely bigger than the sign's own
        # bbox -- see module docstring for why this replaced the old
        # margin/small pair instead of just tuning their ranges down.
        n_square = generate_variants(
            rendered, out_dir, square_variants_n, pools, all_conditions, canvas_w, canvas_h,
            base_angle_deg=base_angle,
            filename_suffix="square",
            canvas_scale_range=SQUARE_CANVAS_SCALE_RANGE,
            base_square_side=base_side,
        )

        total += n_normal + n_hard + n_lowvis + n_lowres + n_square
        angle_note = f", base_angle={base_angle:.0f}deg" if base_angle else ""
        weak_note = f", {multiplier:.0f}x (weak class)" if multiplier != 1.0 else ""
        print(f"[{key}] {n_normal} normal + {n_hard} hard + {n_lowvis} lowvis + {n_lowres} lowres + "
              f"{n_square} square variants written{angle_note}{weak_note}")

    print(f"\nDone. Total augmented images: {total}")
    print(f"Output root: {OUT_ROOT}")


if __name__ == "__main__":
    main()
