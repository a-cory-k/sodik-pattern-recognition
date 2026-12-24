"""Wraps the existing classical-CV polygon detector plus our fine-tuned
ResNet18 checkpoints (sign-type classifier + sign/garbage binary reject
classifier) behind a single `predict_image` call.

Class list and preprocessing here must exactly match
scripts/sign_reject_classifier.ipynb, since that notebook produced the
checkpoints we load.

Multiple checkpoint "safe points" accumulated on disk over the course of
training (~/Desktop/checkpoints/<name>/) alongside the current live pair on
~/Desktop directly. Older safe points were saved back when the classifier
only covered 10 classes (before lift_pantograf/radiovnik/turn_off_electricity/
prepare_turn_off_electricity were added), so the class list is inferred per
checkpoint from its fc layer's output size rather than assumed fixed.
"""

import sys
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

from app.config import CHECKPOINT_DIR, DATA_DIR, REPO_ROOT

from annotation_classes import ImageSample
from classifier_preprocessing import expand_bbox_to_square, pad_to_square
from processing import process_image_debug

SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))
# Classical (non-neural) ZNCC+HOG fusion predictor -- see scripts/
# classical_predictor.py's module docstring for what it can and can't do
# (template-guessed mask only, no real annotation available for unlabeled
# images; no kilometrovnik/station_name/rychlostnik coverage; validated
# ceiling is 92.5%, not the real-mask-dependent 97.6% headline result).
from classical_predictor import CLASSICAL_CLASS_NAMES, classify_crop_classical  # noqa: E402

PIPELINE_DEBUG_DIR = DATA_DIR / "pipeline_debug"

# Must match TEMPLATE_TO_CLASS in scripts/sign_reject_classifier.ipynb
TEMPLATE_TO_CLASS = {
    "begin_elevated_electricity": "begin_elevated_electricity",
    "end_of_platform": "end_of_platform",
    "no_electricity": "no_electricity",
    "no_electricity_forward": "no_electricity",
    "no_electricity_left": "no_electricity",
    "no_electricity_right": "no_electricity",
    "prepare_low_electricity": "prepare_low_electricity",
    "prepare_semaphore_1_line": "prepare_for_semaphore",
    "prepare_semaphore_1_tilted_line": "prepare_for_semaphore",
    "prepare_semaphore_1_triangle": "prepare_for_semaphore",
    "prepare_semaphore_2_line": "prepare_for_semaphore",
    "prepare_semaphore_2_tilted_line": "prepare_for_semaphore",
    "prepare_semaphore_2_triangle": "prepare_for_semaphore",
    "prepare_semaphore_3_line": "prepare_for_semaphore",
    "prepare_semaphore_3_tilted_line": "prepare_for_semaphore",
    "prepare_semaphore_3_triangle": "prepare_for_semaphore",
    "prepare_semaphore_4_line": "prepare_for_semaphore",
    "prepare_semaphore_4_tilted_line": "prepare_for_semaphore",
    "put_down_pantograf": "put_down_pantograf",
    "sign_before_stop": "sign_before_stop",
    "lift_pantograf": "lift_pantograf",
    # kept as an exact entry (unlike the retrain notebook's version of this
    # dict) because CLASS_NAMES here is just the static output-class list for
    # the checkpoint's fc layer, not a directory-name resolver -- removing it
    # would silently drop radiovnik from the predictable classes entirely.
    # A stale bare templates/radiovnik/radiovnik.svg (handset + fake gray
    # bars, no digits -- unlike the real 23 numbered radiovnik_<nn>.svg
    # templates, which do render real digits) was deleted 2026-08-18; see
    # the equivalent comment in retrain_type_classifier_real_val_split.ipynb.
    "radiovnik": "radiovnik",
    "turn_off_electricity": "turn_off_electricity",
    "prepare_turn_off_electricity": "prepare_turn_off_electricity",
    "sklonovnik_decrease": "sklonovnik",
    "sklonovnik_increase": "sklonovnik",
    "sklonovnik": "sklonovnik",
    "turm_on_electricity": "turn_on_electricity",
    "way_prohibited": "way_prohibited",
    # rychlostnik RE-ADDED 2026-08-17 -- removed 2026-08-04 after it dragged
    # turn_on_electricity down to 11.9% val accuracy and got confused with
    # stanicnik itself. Root cause found: templates/rychlostnik/*.svg drew
    # digits as seven-segment-style stroke chains (a plain rectangle outline
    # for "0", straight-line segments for the rest) via the old
    # _digit_glyphs.py generator -- nothing like the real sans-serif print
    # numerals on the actual signs (confirmed across 5 independent real-crop
    # sources). The classifier learned a digit shape that doesn't exist in
    # the real world; the closest real thing to it turned out to be
    # stanicnik's real-font digits, hence the confusion. Regenerated
    # scripts/generate_rychlostnik_templates.py to render real text
    # (Helvetica Neue Bold, matching stanicnik's already-proven approach)
    # instead -- retrained result: rychlostnik 97.4% (was 38.7%),
    # turn_on_electricity still 100%, TOTAL 97.5% (was 99.0% without
    # rychlostnik at all). See checkpoints/v11_rychlostnik_realfont/.
    "rychlostnik": "rychlostnik",
    # stanicnik rebuilt 2026-08-03 from real reference crops + the ZT-53
    # "Kilometrická poloha" sheet (rounded card, terracotta accent stripes,
    # bold sans numeral -- split "264"/"6" or single-line comma "2,6" form)
    # after the first version (guessed from abstract mockups, no photo
    # reference) turned out totally wrong and got every real stanicnik crop
    # confused with radiovnik
    "stanicnik_split": "stanicnik",
    "stanicnik_comma": "stanicnik",
    # kilometrovnik + station_name ADDED 2026-09-08 -- both real-photo-only
    # classes (no synthetic SVG template at all, unlike every other class
    # here): kilometrovnik is a physical stone/concrete distance marker
    # (confirmed by direct visual inspection of real crops from
    # HorpynychMark/sign_patches/kilometrovnik/ on the FoxCom server --
    # irregular natural texture/weathering, not representable as a clean
    # vector plate the way the other classes are), station_name is a
    # printed station-name plate (e.g. "Praha - Libeň") extracted from real
    # annotated frames. Trained together with the existing 16 classes in
    # scripts/retrain_type_classifier_18class.py: 98.3% overall test
    # accuracy, both new classes individually 100% on their held-out test
    # split (kilometrovnik n=37 fully independent instances; station_name
    # n=15, drawn from only 12 distinct physical signs total across all
    # currently annotated real footage -- a real, honest data-scarcity
    # limit worth knowing about if this class's accuracy ever looks
    # surprisingly brittle on new real-world footage). The reject/binary
    # classifier was retrained alongside it in scripts/
    # retrain_reject_filter_18class.py for the same reason -- see
    # REJECT_THRESHOLD's own comment below.
    "kilometrovnik": "kilometrovnik",
    "station_name": "station_name",
}
CLASS_NAMES = sorted(set(TEMPLATE_TO_CLASS.values()))

# classes added after the 10-class safe points in ~/Desktop/checkpoints/ were saved
_CLASSES_ADDED_AFTER_SAFE_POINTS = {
    "lift_pantograf", "radiovnik", "turn_off_electricity", "prepare_turn_off_electricity",
    "rychlostnik", "stanicnik",
}
_LEGACY_10_CLASS_NAMES = sorted(set(CLASS_NAMES) - _CLASSES_ADDED_AFTER_SAFE_POINTS - {"kilometrovnik", "station_name"})
# every safe point saved before 2026-09-08 (kilometrovnik/station_name's
# addition) has this 16-class fc layer -- without this tier,
# _class_names_for_fc_size would fall through to the generic "class_0,
# class_1, ..." placeholder for every one of them the moment CLASS_NAMES
# grew to 18, silently breaking the model-switcher UI's labels for every
# older backup checkpoint even though they still load and run fine.
_LEGACY_16_CLASS_NAMES = sorted(set(CLASS_NAMES) - {"kilometrovnik", "station_name"})

SIGN, NOT_SIGN = 1, 0

# Youden's J optimal threshold on the SIGN-class softmax score, calibrated on
# the real-crop validation split in scripts/retrain_reject_filter_real_val_split.ipynb
# for sign_binary_classifier_v3_real_val.pt.
# Plain argmax (0.5) under-counts real signs: training pushes logits to
# extremes, so even real signs often score under 0.5 despite the model still
# ranking signs above junk correctly.
# Re-calibrated 2026-09-08 after retraining with kilometrovnik + station_name
# folded in as SIGN-positive examples (scripts/retrain_reject_filter_18class.py)
# -- the untouched v3_real_val checkpoint had never seen either class during
# training, so real crops of them were out-of-distribution: measured directly,
# it lost 11.7% of real kilometrovnik crops and 32.0% of real station_name
# crops (station_name's median reject_score was only 0.0195, barely above the
# old 0.0086 threshold -- most of its crops sat right on the decision
# boundary rather than being confidently scored either way). New checkpoint,
# same Youden's J procedure (val TPR=0.996, val FPR=0.007), threshold moved
# from 0.0086 to 0.0108 -- both new classes now 0.0% lost on held-out test.
# Held-out test @ this threshold: REAL SIGNS TOTAL lost 1.6% (4541 crops,
# 18 classes), JUNK LEAKED 4.3% (979 crops). Previous checkpoint backed up to
# ~/Desktop/checkpoints/v15_pre_kilometrovnik_stationname/ before promotion.
REJECT_THRESHOLD = 0.0108

# Minimum square-crop side (post expand_bbox_to_square, in original-image
# pixels) below which a candidate is auto-rejected without running either
# model at all. Originally set to 40 from a real-crop accuracy analysis
# (type_classifier_analysis_package/predictions_dataset.csv) that showed a
# sharp drop in the [32,40)px bucket -- but that analysis ran on
# cropped_signs/ (tight bbox crops, gray-padded to square by pad_to_square
# at eval time), NOT the square-canvas convention both models are actually
# trained and validated against (cropped_signs_square/, real-background
# margin crop for merici_jizda sources). Re-run on the correct dataset,
# merici_jizda sources only, min_side>=32px: type-classifier 97.86%
# accuracy, reject-classifier 99.77% recall on real signs -- no meaningful
# drop specific to the [32,40)px range once evaluated the right way.
# Matches polygon_ops.py's own min_side=32 default for the classical ZNCC
# path, so the two recognition pipelines now agree on this floor.
MIN_CROP_SIZE_PX = 32

DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

_preprocess = transforms.Compose([
    transforms.Lambda(pad_to_square),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


@dataclass
class ModelEntry:
    id: str
    label: str
    backbone_path: Path
    binary_path: Path
    notes: str = ""
    class_names: list[str] = field(default_factory=lambda: CLASS_NAMES)
    # True for the classical ZNCC+HOG fusion predictor -- no torch
    # checkpoint files, backbone_path/binary_path are unused placeholders
    # for this entry (dispatch happens before either is ever touched).
    is_classical: bool = False


def _class_names_for_fc_size(num_classes: int, checkpoint_id: str) -> list[str]:
    if num_classes == len(CLASS_NAMES):
        return CLASS_NAMES
    if num_classes == len(_LEGACY_16_CLASS_NAMES):
        return _LEGACY_16_CLASS_NAMES
    if num_classes == len(_LEGACY_10_CLASS_NAMES):
        return _LEGACY_10_CLASS_NAMES
    # unknown/future checkpoint shape: fall back to generic placeholder names
    # rather than crashing, so a stray checkpoint doesn't break the registry
    return [f"class_{i}" for i in range(num_classes)]


def _discover_models() -> dict[str, ModelEntry]:
    registry: dict[str, ModelEntry] = {}

    current_backbone = CHECKPOINT_DIR / "finetuned_resnet18.pt"
    current_binary = CHECKPOINT_DIR / "sign_binary_classifier_v3_real_val.pt"
    if current_backbone.exists() and current_binary.exists():
        registry["current"] = ModelEntry(
            id="current",
            label="current (live)",
            backbone_path=current_backbone,
            binary_path=current_binary,
            notes="Latest live checkpoint, retrained after each data fix.",
            class_names=CLASS_NAMES,
        )

    safe_points_dir = CHECKPOINT_DIR / "checkpoints"
    if safe_points_dir.is_dir():
        for sub in sorted(safe_points_dir.iterdir()):
            backbone_path = sub / "finetuned_resnet18.pt"
            binary_path = sub / "sign_binary_classifier_v2.pt"
            if not (backbone_path.exists() and binary_path.exists()):
                continue
            notes_path = sub / "notes.txt"
            notes = notes_path.read_text().strip() if notes_path.exists() else ""
            try:
                state = torch.load(backbone_path, map_location="cpu")
                num_classes = int(state["fc.weight"].shape[0])
            except Exception:
                num_classes = len(CLASS_NAMES)
            registry[sub.name] = ModelEntry(
                id=sub.name,
                label=sub.name,
                backbone_path=backbone_path,
                binary_path=binary_path,
                notes=notes,
                class_names=_class_names_for_fc_size(num_classes, sub.name),
            )

    return registry


MODEL_REGISTRY: dict[str, ModelEntry] = _discover_models()

# Classical ZNCC+HOG fusion, no training required -- always available (no
# checkpoint files to find), so registered unconditionally rather than
# gated on a file-existence check like the torch entries above.
MODEL_REGISTRY["classical_fusion"] = ModelEntry(
    id="classical_fusion",
    label="Classical CV (ZNCC+HOG, no ML)",
    backbone_path=Path(),
    binary_path=Path(),
    notes=(
        "Masked ZNCC+HOG template matching, calibrated per-class shape filter. "
        "No training, no reject filter (is_garbage always False). "
        "Validated ceiling 92.5% (template-guessed mask only -- unlabeled images "
        "have no ground truth to build a real annotation mask from). "
        "Does not predict kilometrovnik / station_name / rychlostnik (no template)."
    ),
    class_names=CLASSICAL_CLASS_NAMES,
    is_classical=True,
)

DEFAULT_MODEL_ID = "current" if "current" in MODEL_REGISTRY else next(iter(MODEL_REGISTRY), "current")


def _build_resnet18_head(num_classes: int) -> nn.Module:
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model.to(DEVICE)


class _LoadedModel:
    __slots__ = ("backbone", "binary", "class_names", "_last_embedding")

    def __init__(self, backbone: nn.Module, binary: nn.Module, class_names: list[str]):
        self.backbone = backbone
        self.binary = binary
        self.class_names = class_names
        self._last_embedding: torch.Tensor | None = None
        # Captures the backbone's pooled 512-dim feature (its input to the
        # final fc layer) on every forward pass, at zero extra inference
        # cost -- used by _VideoTracker's visual-similarity fallback for
        # cross-frame track_id linking (see main.py), not by classification
        # itself. Harmless if never read (include_embedding=False callers).
        self.backbone.avgpool.register_forward_hook(self._capture_embedding)

    def _capture_embedding(self, module: nn.Module, inputs: tuple, output: torch.Tensor) -> None:
        self._last_embedding = output.flatten(1)[0].detach()

    def get_last_embedding(self) -> torch.Tensor | None:
        return self._last_embedding


_loaded_cache: dict[str, _LoadedModel] = {}


def _get_loaded_model(model_id: str) -> _LoadedModel:
    if model_id not in MODEL_REGISTRY:
        raise KeyError(f"Unknown model_id: {model_id!r}")
    if model_id not in _loaded_cache:
        entry = MODEL_REGISTRY[model_id]

        backbone = _build_resnet18_head(len(entry.class_names))
        backbone.load_state_dict(torch.load(entry.backbone_path, map_location=DEVICE))
        backbone.eval()

        binary = _build_resnet18_head(2)
        binary.load_state_dict(torch.load(entry.binary_path, map_location=DEVICE))
        binary.eval()

        _loaded_cache[model_id] = _LoadedModel(backbone, binary, entry.class_names)
    return _loaded_cache[model_id]


def _quad_to_bbox(quad: np.ndarray, w: int, h: int) -> tuple[int, int, int, int] | None:
    x0, y0 = quad[:, 0].min(), quad[:, 1].min()
    x1, y1 = quad[:, 0].max(), quad[:, 1].max()
    x0, y0 = max(0, int(np.floor(x0))), max(0, int(np.floor(y0)))
    x1, y1 = min(w, int(np.ceil(x1))), min(h, int(np.ceil(y1)))
    if x1 <= x0 or y1 <= y0:
        return None
    return x0, y0, x1, y1


def _classify_tensor(loaded: _LoadedModel, tensor: torch.Tensor, include_embedding: bool = False) -> dict:
    reject_probs = torch.softmax(loaded.binary(tensor), dim=1)[0]
    reject_score = float(reject_probs[SIGN])
    is_garbage = reject_score < REJECT_THRESHOLD

    class_probs = torch.softmax(loaded.backbone(tensor), dim=1)[0]
    best_idx = int(class_probs.argmax())
    category_name = loaded.class_names[best_idx]
    score = float(class_probs[best_idx])

    result = {
        "category_name": category_name,
        "score": score,
        "is_garbage": is_garbage,
        "reject_score": reject_score,
        "all_scores": {
            name: round(float(p), 4) for name, p in zip(loaded.class_names, class_probs.tolist())
        },
    }
    if include_embedding:
        embedding = loaded.get_last_embedding()
        result["embedding"] = embedding.tolist() if embedding is not None else None
    return result


@torch.no_grad()
def classify_crop(
    image_bgr: np.ndarray,
    polygon: list[list[float]],
    model_id: str = DEFAULT_MODEL_ID,
    reject_threshold: float | None = None,
) -> dict:
    """Classify a single, arbitrary (e.g. manually drawn) region -- crops its
    bounding box and runs the same binary+multiclass models used per-candidate
    in predict_image, without running the polygon detector at all.

    reject_threshold: classical-path only -- None uses the calibrated
    per-bucket cutoffs (96.4% validated); a 0-1 value overrides all of
    them uniformly, for live experimentation. See classical_predictor.
    classify_crop_classical's docstring for why 0.5 is not automatically
    "better." Ignored for neural model_ids.
    """
    h, w = image_bgr.shape[:2]
    pts = np.asarray(polygon, dtype=np.float64)
    bbox = _quad_to_bbox(pts, w, h)
    if bbox is None:
        return {"category_name": None, "score": 0.0, "is_garbage": True, "reject_score": 0.0, "all_scores": {}}

    entry = MODEL_REGISTRY[model_id]
    if entry.is_classical:
        # tight bbox, NOT square-expanded -- the calibrated shape filter
        # needs the crop's own natural aspect ratio to work at all; a
        # squared crop would make every candidate look ratio~1 and defeat
        # it entirely for every non-square class
        x0, y0, x1, y1 = bbox
        if min(x1 - x0, y1 - y0) < MIN_CROP_SIZE_PX:
            return {"category_name": None, "score": 0.0, "is_garbage": True, "reject_score": 0.0, "all_scores": {}}
        crop_bgr = image_bgr[y0:y1, x0:x1]
        # pass the polygon through so classify_crop_classical can rasterize
        # a real per-pixel mask instead of guessing one from template shape
        return classify_crop_classical(crop_bgr, polygon=pts, bbox=bbox, reject_threshold=reject_threshold)

    x0, y0, x1, y1 = expand_bbox_to_square(bbox, w, h)
    if min(x1 - x0, y1 - y0) < MIN_CROP_SIZE_PX:
        return {"category_name": None, "score": 0.0, "is_garbage": True, "reject_score": 0.0, "all_scores": {}}

    crop_bgr = image_bgr[y0:y1, x0:x1]
    crop_rgb = crop_bgr[:, :, ::-1]
    crop_pil = Image.fromarray(np.ascontiguousarray(crop_rgb))
    tensor = _preprocess(crop_pil).unsqueeze(0).to(DEVICE)

    loaded = _get_loaded_model(model_id)
    return _classify_tensor(loaded, tensor)


DETECTOR_IDS = ["classical", "yolo"]
DEFAULT_DETECTOR_ID = "classical"

# Single-class ("sign") detector trained in scripts/prepare_yolo_dataset.py +
# yolo detect train -- see that session's history for the recipe (yolov8n,
# batch=8 to fit this machine's 8GB RAM, 32 epochs). Type classification is
# NOT this model's job; predict_image() still runs the same reject-filter +
# type-classifier pair over whatever candidates this returns, same as the
# classical detector's candidates.
YOLO_CHECKPOINT = CHECKPOINT_DIR / "yolo_runs" / "sign_detector_b8" / "weights" / "best.pt"
# 0.25 let through frequent multi-frame false triggers on station-building
# features (dark horizontal bands resembling the wide sign_before_stop
# template). Full-dataset sweep on merici_jizda_1_1000 (2473 frames):
# 0.25 -> 179 FP/96.9% recall, 0.5 -> 69 FP/95.4% recall -- 0.5 cuts FP 61%
# for ~1.5pp recall.
YOLO_CONF_THRESHOLD = 0.5

_yolo_model = None


def _get_yolo_model():
    global _yolo_model
    if _yolo_model is None:
        from ultralytics import YOLO
        _yolo_model = YOLO(str(YOLO_CHECKPOINT))
    return _yolo_model


def detect_candidates_yolo(image_bgr: np.ndarray, conf: float = YOLO_CONF_THRESHOLD) -> list[np.ndarray]:
    model = _get_yolo_model()
    result = model.predict(image_bgr, conf=conf, device=str(DEVICE), verbose=False)[0]

    quads = []
    for box in result.boxes.xyxy.cpu().numpy():
        x0, y0, x1, y1 = (float(v) for v in box)
        quads.append(np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float64))
    return quads


# Geometric sanity thresholds for _quad_shape_plausible -- hand-picked, not
# swept/calibrated against a labeled shape dataset (unlike everything else
# in classical_predictor.py). Loosen/tighten based on what's actually
# observed live: real signs wrongly dropped -> loosen; wire/gantry-tracing
# artifacts still getting through -> tighten.
MIN_CONVEXITY_RATIO = 0.85   # polygon area / its own convex-hull area
MIN_FILL_RATIO = 0.35        # polygon area / its own bounding-box area
MAX_SIDE_LENGTH_RATIO = 6.0  # longest edge / shortest edge
MAX_BBOX_ASPECT_RATIO = 4.0  # longer bbox side / shorter bbox side
# Checked directly against 5024 real ground-truth sign boxes from
# merici_jizda_1 (bbox width/height as a fraction of the FULL image's
# width/height): mean 3-5%, p99 16-17%, max ever observed 33.2%/33.8%.
# 0.35 sits just above that true observed max, so it costs ~nothing on
# real signs while catching the specific failure mode a live screenshot
# showed: the Hough detector chaining catenary-gantry wire edges into
# sprawling candidate polygons spanning ~40-46% of the frame width --
# something no real trackside sign, even a very close one, ever does.
# NOTE: the earlier convexity/fill/side-ratio checks below were tested
# against real large candidates (prepare_for_semaphore, sklonovnik) and
# found NOT to separate real signs from wire artifacts -- every candidate
# the Hough detector proposes is already a near-perfectly convex quad by
# construction (conv=1.00 always measured), and legitimate elongated
# classes land in the same fill/aspect-ratio range as junk. Kept anyway
# since they're harmless (verified: reject nothing in the real-sign
# samples checked) and might catch other cases, but the size-vs-frame
# check above is the one doing the actual work for THIS failure mode.
MAX_BBOX_IMAGE_FRACTION = 0.35
# Ratio between OPPOSITE sides of a quad (side0:side2, side1:side3) --
# more targeted than MAX_SIDE_LENGTH_RATIO above (which compares the
# single longest side to the single shortest, regardless of which sides
# those are). A real sign's quad is close to a parallelogram; a skewed
# trapezoid tracing coincidental texture edges isn't. Calibrated
# (calibrate_opposite_side_ratio.py) against 10,002 opposite-side ratios
# from 5024 real merici_jizda_1 GT quads (mean=1.02, p99=1.23, max EVER
# observed=2.49) vs. the exact residual-junk quads from shape_filter_
# results.md's "geometrically normal but scores against clutter" case
# (frame002874.jpg candidates, several at 3.5-4.8). T=2.0 -> 99.9% real
# recall (loses ~5/5024 known real quads) while rejecting 53.8% of that
# specific residual junk -- the best trade point in the sweep (junk
# rejection plateaus from T=1.4 to T=2.0, so 2.0 maximizes real recall
# for free within that plateau). Only applied to 4-vertex candidates
# (99.5% of real GT signs are quads; "opposite side" isn't well-defined
# for other vertex counts, so those skip this specific check).
MAX_OPPOSITE_SIDE_RATIO = 2.0


def _quad_shape_plausible(polygon: np.ndarray, image_shape: tuple[int, int]) -> bool:
    """Cheap geometric sanity check on a raw detector-proposed candidate
    polygon, independent of any class -- catches degenerate/spurious shapes
    (e.g. the classical Hough detector chaining catenary-wire edges into a
    sprawling polygon spanning a huge fraction of the frame) before they
    ever reach the classifier.

    Deliberately NOT a shape-vs-template check (that's shape_ok_calibrated,
    downstream in classical_predictor.py, and needs a specific class to
    compare against) -- this only asks "could ANY compact sign look like
    this," before classification even starts.

    image_shape: (height, width) of the FULL image the polygon was
    detected in (original-image pixel space, same as polygon's own
    coordinates) -- needed for the size-vs-frame check.
    """
    pts = np.asarray(polygon, dtype=np.float64)
    if pts.shape[0] < 3:
        return False

    poly_area = abs(cv2.contourArea(pts.astype(np.float32)))
    hull = cv2.convexHull(pts.astype(np.float32))
    hull_area = cv2.contourArea(hull)
    if hull_area < 1e-6 or poly_area / hull_area < MIN_CONVEXITY_RATIO:
        return False

    x0, y0 = pts[:, 0].min(), pts[:, 1].min()
    x1, y1 = pts[:, 0].max(), pts[:, 1].max()
    w, h = x1 - x0, y1 - y0
    if min(w, h) < 1e-6:
        return False
    if poly_area / (w * h) < MIN_FILL_RATIO:
        return False
    if max(w, h) / min(w, h) > MAX_BBOX_ASPECT_RATIO:
        return False

    img_h, img_w = image_shape
    if img_w > 0 and w / img_w > MAX_BBOX_IMAGE_FRACTION:
        return False
    if img_h > 0 and h / img_h > MAX_BBOX_IMAGE_FRACTION:
        return False

    n = len(pts)
    side_lengths = [float(np.linalg.norm(pts[i] - pts[(i + 1) % n])) for i in range(n)]
    if min(side_lengths) < 1e-6:
        return False
    if max(side_lengths) / min(side_lengths) > MAX_SIDE_LENGTH_RATIO:
        return False

    if n == 4:
        s0, s1, s2, s3 = side_lengths
        if min(s0, s2) > 1e-6 and max(s0, s2) / min(s0, s2) > MAX_OPPOSITE_SIDE_RATIO:
            return False
        if min(s1, s3) > 1e-6 and max(s1, s3) / min(s1, s3) > MAX_OPPOSITE_SIDE_RATIO:
            return False

    return True


def _detect_candidates(image_bgr: np.ndarray, filename: str, detector_id: str) -> list[np.ndarray]:
    """Returns candidate polygons (Nx2 arrays) in original-image pixel space,
    regardless of which detector backend produced them. Filtered through
    _quad_shape_plausible so obviously non-sign-shaped candidates never
    reach the classifier at all.
    """
    if detector_id == "classical":
        sample = ImageSample(
            image_path=filename,
            sequence_name="annotation_tool",
            filename=filename,
            image=image_bgr,
        )
        _detections, _elapsed_ms, debug = process_image_debug(
            sample, output_dir=PIPELINE_DEBUG_DIR,
        )
        quads = [np.asarray(q, dtype=np.float64) / debug.proc_scale for q in debug.polygons]
        img_shape = image_bgr.shape[:2]
        return [q for q in quads if _quad_shape_plausible(q, img_shape)]

    if detector_id == "yolo":
        # always axis-aligned rectangles from a bbox -- trivially passes
        # every _quad_shape_plausible check, no need to run it
        return detect_candidates_yolo(image_bgr)

    raise ValueError(f"unknown detector_id: {detector_id!r}")


@torch.no_grad()
def predict_image(
    image_bgr: np.ndarray,
    filename: str,
    apply_filter: bool = True,
    model_id: str = DEFAULT_MODEL_ID,
    detector_id: str = DEFAULT_DETECTOR_ID,
    include_embeddings: bool = False,
    reject_threshold: float | None = None,
) -> list[dict]:
    """Run a candidate-region detector (classical CV, or a text-promptable
    alternative) + our ML classifiers on one BGR image.

    Returns a list of prediction dicts with polygon coordinates in the
    original image's pixel space:
        {"polygon": [[x, y], ...], "category_name": str, "score": float,
         "is_garbage": bool, "reject_score": float}

    include_embeddings=True additionally includes the type-classifier's
    pooled 512-dim feature as "embedding" on each result -- used by
    predict_all's cross-frame track_id linking (main.py's _VideoTracker),
    left off by default so every other caller's response shape (the
    single-image /predict endpoint, classify_crop) is unchanged.

    reject_threshold: classical-path only, see classify_crop's matching
    docstring note -- None keeps the validated 96.4% calibrated cutoffs,
    a 0-1 value overrides them all uniformly. Ignored for neural model_ids.
    """
    h, w = image_bgr.shape[:2]
    candidates = _detect_candidates(image_bgr, filename, detector_id)

    entry = MODEL_REGISTRY[model_id]
    # _get_loaded_model would try to torch.load the classical entry's
    # placeholder backbone_path/binary_path (Path()) and crash -- only
    # load a torch model when we're actually going to use one.
    loaded = None if entry.is_classical else _get_loaded_model(model_id)

    results: list[dict] = []
    for quad in candidates:
        quad = np.asarray(quad, dtype=np.float64)
        bbox = _quad_to_bbox(quad, w, h)
        if bbox is None:
            continue

        if entry.is_classical:
            # tight bbox, NOT square-expanded -- see classify_crop's
            # matching comment for why
            x0, y0, x1, y1 = bbox
            if min(x1 - x0, y1 - y0) < MIN_CROP_SIZE_PX:
                classification = {
                    "category_name": None, "score": 0.0, "is_garbage": True,
                    "reject_score": 0.0, "all_scores": {},
                }
                if include_embeddings:
                    classification["embedding"] = None
            else:
                crop_bgr = image_bgr[y0:y1, x0:x1]
                # pass the detected polygon through so classify_crop_classical
                # can rasterize a real per-pixel mask instead of guessing one
                classification = classify_crop_classical(
                    crop_bgr, polygon=quad, bbox=bbox, reject_threshold=reject_threshold
                )
                if include_embeddings:
                    classification["embedding"] = None
        else:
            x0, y0, x1, y1 = expand_bbox_to_square(bbox, w, h)
            if min(x1 - x0, y1 - y0) < MIN_CROP_SIZE_PX:
                classification = {
                    "category_name": None, "score": 0.0, "is_garbage": True,
                    "reject_score": 0.0, "all_scores": {},
                }
                if include_embeddings:
                    classification["embedding"] = None
            else:
                crop_bgr = image_bgr[y0:y1, x0:x1]
                crop_rgb = crop_bgr[:, :, ::-1]
                crop_pil = Image.fromarray(np.ascontiguousarray(crop_rgb))
                tensor = _preprocess(crop_pil).unsqueeze(0).to(DEVICE)
                classification = _classify_tensor(loaded, tensor, include_embedding=include_embeddings)

        if apply_filter and classification["is_garbage"]:
            continue

        results.append({"polygon": quad.tolist(), **classification})

    return results
