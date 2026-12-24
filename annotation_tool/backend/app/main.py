import json
import threading
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from fastapi import Depends, FastAPI, HTTPException
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from PIL import Image
from pydantic import BaseModel
from sqlalchemy import func
from sqlalchemy.exc import IntegrityError
from sqlmodel import Session, select

from app.auth import get_current_user, hash_password, issue_token, require_reviewer, verify_password
from app.coco_import import parse_coco_file
from app.config import DISPLAY_CACHE_DIR, DISPLAY_CACHE_MAX_WIDTH, IMAGES_DIR
from app.db import engine, get_session, init_db
from app.inference import CLASS_NAMES, DETECTOR_IDS, MODEL_REGISTRY, classify_crop, predict_image
from app.models import (
    AnnotationRecord,
    AnnotationSource,
    ImageRecord,
    ImageStatus,
    User,
    UserRole,
)
from app.video_import import import_video

from annotation_classes import InstanceAnnotation
from dataset import SequenceDataset

app = FastAPI(title="sodik annotation tool")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp")

# The detection pipeline's Numba kernels run parallel=True under the
# "workqueue" threading layer (this platform has no tbb wheel), which is not
# safe under concurrent calls from multiple threads -- FastAPI runs sync
# endpoints in a threadpool, so two overlapping predict requests can crash
# the whole process. Serialize all pipeline entry points on one lock.
_prediction_lock = threading.Lock()

# Polled by the frontend while a /api/predict_all run is in flight to show
# live progress -- the request itself blocks until the whole batch is done,
# so this is the only way to report "how far through" from another request.
# stop_requested is set by /api/predict_all/stop and checked once per image
# by the running loop, so a run can be cancelled between frames (whatever
# was already written stays committed -- there's no partial-frame state to
# roll back).
_predict_all_progress = {"running": False, "done": 0, "total": 0, "stop_requested": False}


# ---------- cross-frame track linking (predict_all) ----------
#
# A new prediction reconnects to an existing track only if it's a plausible
# continuation of the same physical sign: decent bbox overlap AND seen
# recently enough (within TRACK_MAX_FRAME_GAP frames) in that same video --
# otherwise a coincidentally-similar-looking sign much later would wrongly
# inherit an old track_id.
TRACK_IOU_THRESHOLD = 0.15
TRACK_MAX_FRAME_GAP = 3

# Visual-similarity fallback: only tried for a prediction that IoU couldn't
# place anywhere (a detection whose box jumped -- partial occlusion, a
# frame where the sign is only half in view, a brief camera shake -- but is
# still visually the same physical sign as a still-live track). Cosine
# similarity is computed on the type-classifier's own pooled 512-dim
# feature (see inference.py's _LoadedModel embedding hook), and a match is
# only ever accepted within the SAME predicted category -- visual
# similarity is never trusted to link two different sign classes together.
TRACK_EMBED_SIM_THRESHOLD = 0.75


def _polygon_bbox(polygon: list[list[float]]) -> tuple[float, float, float, float]:
    xs = [p[0] for p in polygon]
    ys = [p[1] for p in polygon]
    return min(xs), min(ys), max(xs), max(ys)


def _bbox_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    iw, ih = max(0.0, ix1 - ix0), max(0.0, iy1 - iy0)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = (ax1 - ax0) * (ay1 - ay0)
    area_b = (bx1 - bx0) * (by1 - by0)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def _cosine_sim(a: list[float] | None, b: list[float] | None) -> float:
    if a is None or b is None:
        return 0.0
    va, vb = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    na, nb = float(np.linalg.norm(va)), float(np.linalg.norm(vb))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(va, vb) / (na * nb))


class _VideoTracker:
    """Assigns track_ids to fresh predictions within one video's frames,
    processed in increasing frame_index order.

    Two-pass matching per frame:
      1. Geometric (bbox IoU) against every still-live track -- the
         primary, most reliable signal when the detector's box tracks the
         physical sign smoothly frame to frame.
      2. Visual-similarity fallback (cosine similarity on the type-
         classifier's pooled embedding, same predicted category only) --
         tried only for predictions the IoU pass left unmatched, to catch
         cases where geometry alone doesn't clear TRACK_IOU_THRESHOLD (the
         box jumped, the sign was briefly half-occluded, camera shake) but
         the crop is still clearly the same physical sign by appearance.

    Falls back to a brand new track_id when neither pass finds a match --
    this remains a best-effort heuristic (greedy, not a real multi-object
    tracker), good enough to replace predict_all's old track_id=i-per-image
    scheme (which was never linked across frames at all) without a huge
    implementation.
    """

    def __init__(self, next_id_seed: int):
        self._next_id = next_id_seed
        self._live: list[dict] = []  # [{"track_id", "bbox", "frame_index", "category_name", "embedding"}]

    def assign(self, frame_index: int, predictions: list[dict]) -> list[int]:
        self._live = [t for t in self._live if frame_index - t["frame_index"] <= TRACK_MAX_FRAME_GAP]
        used: set[int] = set()
        assigned: list[int | None] = [None] * len(predictions)
        pending: list[int] = []

        # Pass 1: geometric match (bbox IoU).
        for idx, p in enumerate(predictions):
            bbox = _polygon_bbox(p["polygon"])
            best_iou, best_j = 0.0, -1
            for j, t in enumerate(self._live):
                if j in used:
                    continue
                iou = _bbox_iou(bbox, t["bbox"])
                if iou > best_iou:
                    best_iou, best_j = iou, j
            if best_j >= 0 and best_iou >= TRACK_IOU_THRESHOLD:
                used.add(best_j)
                track = self._live[best_j]
                track["bbox"] = bbox
                track["frame_index"] = frame_index
                track["category_name"] = p.get("category_name")
                track["embedding"] = p.get("embedding")
                assigned[idx] = track["track_id"]
            else:
                pending.append(idx)

        # Pass 2: visual-similarity fallback, only for predictions pass 1
        # couldn't place, only against still-unused live tracks, only
        # within the same predicted category.
        for idx in pending:
            p = predictions[idx]
            bbox = _polygon_bbox(p["polygon"])
            embedding = p.get("embedding")
            category_name = p.get("category_name")
            best_sim, best_j = 0.0, -1
            for j, t in enumerate(self._live):
                if j in used or t.get("category_name") != category_name:
                    continue
                sim = _cosine_sim(embedding, t.get("embedding"))
                if sim > best_sim:
                    best_sim, best_j = sim, j
            if best_j >= 0 and best_sim >= TRACK_EMBED_SIM_THRESHOLD:
                used.add(best_j)
                track = self._live[best_j]
                track["bbox"] = bbox
                track["frame_index"] = frame_index
                track["category_name"] = category_name
                track["embedding"] = embedding
                assigned[idx] = track["track_id"]
            else:
                self._next_id += 1
                self._live.append({
                    "track_id": self._next_id, "bbox": bbox, "frame_index": frame_index,
                    "category_name": category_name, "embedding": embedding,
                })
                assigned[idx] = self._next_id

        return assigned  # type: ignore[return-value]


def _track_id_seed(session: Session, video_name: str) -> int:
    """Highest track_id already used anywhere in this video (human-set via
    track interpolation, or left over from a previous predict_all run) --
    new auto-linked tracks start above it so they never collide.
    """
    result = session.exec(
        select(func.max(AnnotationRecord.track_id))
        .join(ImageRecord, AnnotationRecord.image_id == ImageRecord.id)
        .where(ImageRecord.video_name == video_name)
    ).first()
    return result or 0


def _annotate_track_conflicts(session: Session, img: ImageRecord, rows: list[AnnotationRecord]) -> list[dict]:
    """Per annotation, flags whether its track_id is linked (elsewhere in
    the same video) to more than one distinct non-junk category_name --
    the auto-tracker linked frames it disagrees with itself about, which
    the human annotator should resolve.
    """
    dumped = [row.model_dump() for row in rows]
    if img.video_name is None:
        for d in dumped:
            d["track_conflict"] = False
        return dumped

    track_ids = {row.track_id for row in rows}
    if not track_ids:
        return dumped

    others = session.exec(
        select(AnnotationRecord.track_id, AnnotationRecord.category_name)
        .join(ImageRecord, AnnotationRecord.image_id == ImageRecord.id)
        .where(ImageRecord.video_name == img.video_name)
        .where(AnnotationRecord.track_id.in_(track_ids))
        .where(AnnotationRecord.is_garbage.is_(False))
    ).all()
    categories_by_track: dict[int, set[str]] = {}
    for tid, cat in others:
        categories_by_track.setdefault(tid, set()).add(cat)

    for d in dumped:
        d["track_conflict"] = len(categories_by_track.get(d["track_id"], set())) > 1
    return dumped


def _commit_with_retry(session: Session, attempts: int = 5, delay: float = 0.3) -> None:
    """SQLite's busy_timeout covers a single statement's wait for a lock, but
    a bulk import doing one commit per row can still occasionally lose a race
    against a concurrent writer (e.g. the frontend's 20s poll) right as it
    commits. Retrying the commit itself (not just the statement) absorbs that
    without making single-row imports (video/folder import) fail outright on
    a transient collision."""
    from sqlalchemy.exc import OperationalError
    import time

    for attempt in range(attempts):
        try:
            session.commit()
            return
        except OperationalError as e:
            session.rollback()
            if "database is locked" not in str(e).lower() or attempt == attempts - 1:
                raise
            time.sleep(delay)


@app.on_event("startup")
def on_startup() -> None:
    init_db()
    _sync_images_from_disk()


def _sync_images_from_disk() -> None:
    """Scans IMAGES_DIR for files not yet in the db and registers them.

    Commits one row at a time and swallows unique-constraint conflicts,
    because a concurrently-running import script (e.g. a long video
    extraction) can insert the same filename between this function's initial
    existence check and its own commit -- a single collision must not abort
    the whole startup scan.
    """
    if not IMAGES_DIR.is_dir():
        return
    with Session(engine) as session:
        existing = {img.filename for img in session.exec(select(ImageRecord)).all()}
        for path in sorted(IMAGES_DIR.iterdir()):
            if path.suffix.lower() not in IMAGE_EXTENSIONS or path.name in existing:
                continue
            try:
                with Image.open(path) as im:
                    width, height = im.size
                session.add(ImageRecord(filename=path.name, width=width, height=height))
                session.commit()
            except IntegrityError:
                session.rollback()
            except Exception:
                session.rollback()


# ---------- schemas ----------

class AnnotationIn(BaseModel):
    track_id: int
    category_name: str
    polygon: list[list[float]]
    is_garbage: bool = False
    score: Optional[float] = None
    all_scores: Optional[dict] = None
    source: AnnotationSource = AnnotationSource.HUMAN


class AnnotationsSaveRequest(BaseModel):
    annotations: list[AnnotationIn]


class RegisterRequest(BaseModel):
    username: str
    password: str
    role: UserRole = UserRole.ANNOTATOR


class LoginRequest(BaseModel):
    username: str
    password: str


class AssignRequest(BaseModel):
    username: Optional[str] = None


class ClassifyRegionRequest(BaseModel):
    polygon: list[list[float]]
    model_id: Optional[str] = None
    # classical-path only, 0-100 scale (percent, matching the UI's other
    # threshold input) -- None keeps the validated per-bucket calibration.
    # See classify_crop_classical's docstring for why 50 is not a "safe"
    # default -- it's stricter than every calibrated cutoff.
    reject_threshold_pct: Optional[float] = None


class InterpolateTrackRequest(BaseModel):
    track_id: int
    category_name: str
    is_garbage: bool = False
    start_image_id: int
    start_polygon: list[list[float]]
    end_image_id: int
    end_polygon: list[list[float]]


class PredictAllRequest(BaseModel):
    model_id: Optional[str] = None
    detector_id: Optional[str] = None
    apply_filter: bool = True
    # if False (default), images that already have any annotations or are
    # already annotated/in_review are left untouched -- never clobbers work
    # a human already did
    overwrite: bool = False
    # None => every image; "" => only images with no folder tag (video_name
    # is null); anything else => only images tagged with this video_name
    folder: Optional[str] = None


class TriageByConfidenceRequest(BaseModel):
    # None => every image; "" => only images with no folder tag; anything
    # else => only images tagged with this video_name (same convention as
    # PredictAllRequest.folder)
    folder: Optional[str] = None
    garbage_below: float = 0.70
    confident_at_or_above: float = 0.90
    # top1-vs-top2 softmax gap required to trust a high score at face value.
    # Cross-entropy training pushes softmax toward extreme, overconfident
    # outputs even on ambiguous/out-of-distribution input (there's no "none
    # of the above" option -- it's always a forced competition among the
    # known classes), so a lone score like "88%" can still mean the network
    # was genuinely torn between two classes and softmax just amplified
    # whichever nudged ahead. A wide top1/top2 gap is a much more honest
    # confidence signal than the raw top1 number alone.
    min_margin: float = 0.30


class VideoImportRequest(BaseModel):
    path: str
    every_nth_frame: int = 25
    max_frames: Optional[int] = None
    # overrides the video's own filename stem as the folder (video_name) new
    # frames are tagged with, so a second import can land in an existing
    # folder instead of always creating a new one
    folder: Optional[str] = None


class FolderRenameRequest(BaseModel):
    old_name: Optional[str] = None
    new_name: str


class FolderClearAnnotationsRequest(BaseModel):
    # None => images with no folder tag (video_name is null); anything else
    # => only images tagged with this video_name. Same convention as
    # FolderRenameRequest.old_name.
    folder: Optional[str] = None


class FolderImportRequest(BaseModel):
    path: str
    folder: Optional[str] = None


class CocoImportRequest(BaseModel):
    path: str
    overwrite: bool = False


class DistributeRequest(BaseModel):
    usernames: list[str]
    only_unassigned: bool = True


# ---------- auth ----------

@app.post("/api/auth/register")
def register(payload: RegisterRequest, session: Session = Depends(get_session)):
    existing = session.exec(select(User).where(User.username == payload.username)).first()
    if existing is not None:
        raise HTTPException(400, "username already taken")
    user = User(
        username=payload.username,
        password_hash=hash_password(payload.password),
        role=payload.role,
    )
    session.add(user)
    session.commit()
    session.refresh(user)
    token = issue_token(user.id)
    return {
        "token": token,
        "username": user.username,
        "role": user.role,
        "has_completed_tutorial": user.has_completed_tutorial,
    }


@app.post("/api/auth/login")
def login(payload: LoginRequest, session: Session = Depends(get_session)):
    user = session.exec(select(User).where(User.username == payload.username)).first()
    if user is None or not verify_password(payload.password, user.password_hash):
        raise HTTPException(401, "invalid username or password")
    token = issue_token(user.id)
    return {
        "token": token,
        "username": user.username,
        "role": user.role,
        "has_completed_tutorial": user.has_completed_tutorial,
    }


@app.get("/api/auth/me")
def me(user: User = Depends(get_current_user)):
    return {
        "username": user.username,
        "role": user.role,
        "has_completed_tutorial": user.has_completed_tutorial,
    }


@app.post("/api/auth/complete_tutorial")
def complete_tutorial(user: User = Depends(get_current_user), session: Session = Depends(get_session)):
    user.has_completed_tutorial = True
    session.add(user)
    session.commit()
    return {"ok": True}


# ---------- models & categories ----------

@app.get("/api/models")
def list_models(_user: User = Depends(get_current_user)):
    return [
        {
            "id": entry.id,
            "label": entry.label,
            "num_classes": len(entry.class_names),
            "notes": entry.notes,
        }
        for entry in MODEL_REGISTRY.values()
    ]


@app.get("/api/detectors")
def list_detectors(_user: User = Depends(get_current_user)):
    labels = {
        "classical": "Classical CV (Hough polygon detector)",
        "yolo": "YOLOv8 (sign detector)",
    }
    return [{"id": d, "label": labels.get(d, d)} for d in DETECTOR_IDS]


@app.get("/api/categories")
def list_categories(_user: User = Depends(get_current_user)):
    return CLASS_NAMES


# ---------- images ----------

@app.get("/api/images")
def list_images(
    assigned_to: Optional[str] = None,
    _user: User = Depends(get_current_user),
    session: Session = Depends(get_session),
):
    query = select(ImageRecord)
    if assigned_to:
        query = query.where(ImageRecord.assigned_to == assigned_to)
    images = session.exec(query).all()

    # one grouped query for every image's track_ids instead of one query per
    # image -- the list view can have thousands of rows
    track_ids_by_image: dict[int, list[int]] = defaultdict(list)
    for image_id, track_id in session.exec(
        select(AnnotationRecord.image_id, AnnotationRecord.track_id)
    ).all():
        track_ids_by_image[image_id].append(track_id)

    return [
        {
            "id": img.id,
            "filename": img.filename,
            "width": img.width,
            "height": img.height,
            "status": img.status,
            "annotated_by": img.annotated_by,
            "annotated_at": img.annotated_at,
            "assigned_to": img.assigned_to,
            "video_name": img.video_name,
            "frame_index": img.frame_index,
            "track_ids": sorted(set(track_ids_by_image.get(img.id, []))),
        }
        for img in images
    ]


@app.get("/api/images/{image_id}")
def get_image(image_id: int, _user: User = Depends(get_current_user), session: Session = Depends(get_session)):
    img = session.get(ImageRecord, image_id)
    if img is None:
        raise HTTPException(404, "image not found")
    return img


@app.delete("/api/images/{image_id}")
def delete_image(
    image_id: int, _user: User = Depends(require_reviewer), session: Session = Depends(get_session)
):
    """Removes an image and every annotation on it (cascade, see AnnotationRecord's
    relationship) -- for genuinely bad frames (corrupt, wrong content, duplicate
    import), not a substitute for marking something junk. Reviewer-only since
    it's irreversible, same gate as assign_image.
    """
    img = session.get(ImageRecord, image_id)
    if img is None:
        raise HTTPException(404, "image not found")

    file_path = IMAGES_DIR / img.filename
    file_path.unlink(missing_ok=True)
    cache_path = DISPLAY_CACHE_DIR / f"{Path(img.filename).stem}.jpg"
    cache_path.unlink(missing_ok=True)

    session.delete(img)
    session.commit()
    return {"ok": True}


@app.get("/api/images/{image_id}/file")
def get_image_file(
    image_id: int, _user: User = Depends(get_current_user), session: Session = Depends(get_session)
):
    """Serves a resized, locally-cached copy for on-screen display -- the
    original (possibly on a slow remote mount) is only read once per image to
    build the cache. Predict/classify_region always read the original
    directly via cv2.imread, so this never affects model input.
    """
    img = session.get(ImageRecord, image_id)
    if img is None:
        raise HTTPException(404, "image not found")

    # keyed by filename, not image_id: ids are DB auto-increment values that
    # get reused across a DB wipe/resync (a fresh dataset can reassign id 1
    # to a totally different file) -- a cache keyed by id would then serve
    # the previous dataset's picture under the new one's url. Filenames carry
    # a unique constraint and are never reassigned, so this class of staleness
    # is structurally impossible instead of papered over with no-store.
    DISPLAY_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    source_path = IMAGES_DIR / img.filename
    cache_path = DISPLAY_CACHE_DIR / f"{Path(img.filename).stem}.jpg"
    if not cache_path.exists() or cache_path.stat().st_mtime < source_path.stat().st_mtime:
        with Image.open(source_path) as im:
            im = im.convert("RGB")
            if im.width > DISPLAY_CACHE_MAX_WIDTH:
                ratio = DISPLAY_CACHE_MAX_WIDTH / im.width
                im = im.resize((DISPLAY_CACHE_MAX_WIDTH, round(im.height * ratio)), Image.LANCZOS)
            im.save(cache_path, "JPEG", quality=85)

    # no-cache (not no-store): FileResponse sets ETag/Last-Modified from the
    # cache file's stat, so the browser still revalidates cheaply (304s)
    # instead of re-downloading every time, but can never silently reuse a
    # stale body the way a plain max-age cache would
    return FileResponse(cache_path, headers={"Cache-Control": "no-cache"})


@app.post("/api/images/{image_id}/assign")
def assign_image(
    image_id: int,
    payload: AssignRequest,
    _user: User = Depends(require_reviewer),
    session: Session = Depends(get_session),
):
    img = session.get(ImageRecord, image_id)
    if img is None:
        raise HTTPException(404, "image not found")
    img.assigned_to = payload.username
    session.add(img)
    session.commit()
    return {"ok": True}


@app.post("/api/images/{image_id}/predict")
def predict(
    image_id: int,
    apply_filter: bool = True,
    model_id: Optional[str] = None,
    detector_id: Optional[str] = None,
    reject_threshold_pct: Optional[float] = None,
    _user: User = Depends(get_current_user),
    session: Session = Depends(get_session),
):
    img = session.get(ImageRecord, image_id)
    if img is None:
        raise HTTPException(404, "image not found")
    image_bgr = cv2.imread(str(IMAGES_DIR / img.filename))
    if image_bgr is None:
        raise HTTPException(500, f"failed to read image {img.filename}")

    kwargs = {"apply_filter": apply_filter}
    if model_id:
        if model_id not in MODEL_REGISTRY:
            raise HTTPException(400, f"unknown model_id: {model_id}")
        kwargs["model_id"] = model_id
    if detector_id:
        if detector_id not in DETECTOR_IDS:
            raise HTTPException(400, f"unknown detector_id: {detector_id}")
        kwargs["detector_id"] = detector_id
    # None (default) keeps the validated 96.4% per-bucket calibration --
    # see classify_crop_classical's docstring. Only override when the
    # caller explicitly sent a value.
    if reject_threshold_pct is not None:
        kwargs["reject_threshold"] = reject_threshold_pct / 100.0

    with _prediction_lock:
        predictions = predict_image(image_bgr, img.filename, **kwargs)

    if img.status == ImageStatus.UNANNOTATED:
        img.status = ImageStatus.IN_PROGRESS
        session.add(img)
        session.commit()

    return predictions


@app.post("/api/predict_all")
def predict_all(
    payload: PredictAllRequest,
    _user: User = Depends(get_current_user),
    session: Session = Depends(get_session),
):
    """Run the detector+classifiers across every image in one go and save the
    results as source=model drafts, so a reviewer doesn't have to click
    Predict one image at a time. Skips anything already worked on unless
    overwrite=True.
    """
    if payload.model_id and payload.model_id not in MODEL_REGISTRY:
        raise HTTPException(400, f"unknown model_id: {payload.model_id}")
    if payload.detector_id and payload.detector_id not in DETECTOR_IDS:
        raise HTTPException(400, f"unknown detector_id: {payload.detector_id}")
    # _predict_all_progress is a single shared slot -- two overlapping runs
    # would stomp each other's done/total (and double up on writes to the
    # same rows), so only one predict_all may be in flight at a time
    if _predict_all_progress["running"]:
        raise HTTPException(409, "a predict_all run is already in progress")

    # include_embeddings=True only here, not on the single-image /predict
    # endpoint or classify_crop -- this is the only call site that feeds
    # _VideoTracker.assign(), which is the only consumer of the embedding
    # field; every other caller's JSON response stays exactly as before.
    kwargs: dict = {"apply_filter": payload.apply_filter, "include_embeddings": True}
    if payload.model_id:
        kwargs["model_id"] = payload.model_id
    if payload.detector_id:
        kwargs["detector_id"] = payload.detector_id

    query = select(ImageRecord)
    if payload.folder is not None:
        if payload.folder == "":
            query = query.where(ImageRecord.video_name.is_(None))
        else:
            query = query.where(ImageRecord.video_name == payload.folder)
    images = session.exec(query).all()
    # process each video's frames in frame order so the tracker below sees
    # a real temporal sequence; images with no frame_index (plain folder
    # imports, not extracted from a video) have no meaningful adjacency, so
    # their relative order doesn't matter and they never get linked anyway
    images = sorted(
        images,
        key=lambda img: (img.video_name or "", img.frame_index if img.frame_index is not None else -1),
    )
    processed = 0
    predicted_images = 0
    skipped = 0
    total_predictions = 0

    trackers: dict[str, _VideoTracker] = {}

    stopped = False
    _predict_all_progress.update(running=True, done=0, total=len(images), stop_requested=False)
    try:
        for img in images:
            if _predict_all_progress["stop_requested"]:
                stopped = True
                break

            if not payload.overwrite:
                has_existing = session.exec(
                    select(AnnotationRecord).where(AnnotationRecord.image_id == img.id)
                ).first()
                if has_existing is not None or img.status in (ImageStatus.ANNOTATED, ImageStatus.IN_REVIEW):
                    skipped += 1
                    _predict_all_progress["done"] += 1
                    continue

            image_bgr = cv2.imread(str(IMAGES_DIR / img.filename))
            if image_bgr is None:
                skipped += 1
                _predict_all_progress["done"] += 1
                continue

            with _prediction_lock:
                predictions = predict_image(image_bgr, img.filename, **kwargs)
            processed += 1
            _predict_all_progress["done"] += 1

            if payload.overwrite:
                for row in session.exec(
                    select(AnnotationRecord).where(AnnotationRecord.image_id == img.id)
                ).all():
                    session.delete(row)

            if img.video_name and img.frame_index is not None:
                tracker = trackers.get(img.video_name)
                if tracker is None:
                    tracker = _VideoTracker(_track_id_seed(session, img.video_name))
                    trackers[img.video_name] = tracker
                track_ids = tracker.assign(img.frame_index, predictions)
            else:
                track_ids = list(range(1, len(predictions) + 1))

            for p, track_id in zip(predictions, track_ids):
                session.add(AnnotationRecord(
                    image_id=img.id,
                    track_id=track_id,
                    category_name=p["category_name"],
                    polygon=p["polygon"],
                    is_garbage=p["is_garbage"],
                    score=p["score"],
                    all_scores=p.get("all_scores"),
                    source=AnnotationSource.MODEL,
                ))

            if predictions:
                total_predictions += len(predictions)
                predicted_images += 1
            if img.status == ImageStatus.UNANNOTATED:
                img.status = ImageStatus.IN_PROGRESS
                session.add(img)
    finally:
        _predict_all_progress["running"] = False
        _predict_all_progress["stop_requested"] = False

    session.commit()
    return {
        "processed": processed,
        "predicted_images": predicted_images,
        "skipped": skipped,
        "total_predictions": total_predictions,
        "stopped": stopped,
    }


@app.post("/api/predict_all/stop")
def stop_predict_all(_user: User = Depends(get_current_user)):
    """Signals a running /api/predict_all loop to stop after its current
    image instead of working through the rest of the batch -- everything
    written before the signal is seen stays committed, nothing is rolled
    back."""
    if not _predict_all_progress["running"]:
        raise HTTPException(409, "no predict_all run is in progress")
    _predict_all_progress["stop_requested"] = True
    return {"ok": True}


@app.get("/api/predict_all/progress")
def predict_all_progress(_user: User = Depends(get_current_user)):
    return dict(_predict_all_progress)


@app.post("/api/predict_all/triage_by_confidence")
def triage_by_confidence(
    payload: TriageByConfidenceRequest,
    _user: User = Depends(get_current_user),
    session: Session = Depends(get_session),
):
    """Sorts already-scored (source=model) annotations into three buckets by
    confidence, so a reviewer doesn't have to eyeball every prediction:
      - score < garbage_below (default 0.70): flagged is_garbage (never
        un-flagged the other way -- a low type-classifier score doesn't
        override an existing is_garbage=True from the separate reject
        classifier, it can only add to it).
      - score >= confident_at_or_above (default 0.90) AND the gap to the
        runner-up class is at least min_margin (default 0.30): the image's
        status becomes ANNOTATED -- "confident enough to skip review". The
        margin check exists because a lone high score isn't trustworthy on
        its own (see min_margin's docstring on the request model); a box
        that only clears the score bar because of a narrow win over the
        second-place class still goes to review, not straight to annotated.
      - everything else: the image's status becomes IN_REVIEW.
    Per-image status is decided by the image's *worst* non-garbage scored
    annotation -- one shaky box on an otherwise-confident image still sends
    the whole image to review, not just that box.
    """
    query = select(ImageRecord)
    if payload.folder is not None:
        if payload.folder == "":
            query = query.where(ImageRecord.video_name.is_(None))
        else:
            query = query.where(ImageRecord.video_name == payload.folder)
    images = session.exec(query).all()

    def margin(all_scores: dict | None) -> float | None:
        # gap between the two highest per-class probabilities, regardless
        # of which class ended up on top -- doesn't need category_name at
        # all, just "how close was the runner-up"
        if not all_scores or len(all_scores) < 2:
            return None
        top1, top2 = sorted(all_scores.values(), reverse=True)[:2]
        return top1 - top2

    n_garbage = n_review = n_confident = n_images_touched = 0
    for img in images:
        rows = session.exec(
            select(AnnotationRecord)
            .where(AnnotationRecord.image_id == img.id)
            .where(AnnotationRecord.source == AnnotationSource.MODEL)
            .where(AnnotationRecord.score.is_not(None))
        ).all()
        if not rows:
            continue

        image_confident = True  # stays True only if every kept box clears both bars
        worst_kept_score = None
        for row in rows:
            if row.score < payload.garbage_below:
                if not row.is_garbage:
                    row.is_garbage = True
                    session.add(row)
                    n_garbage += 1
                continue
            if row.is_garbage:
                continue
            if worst_kept_score is None or row.score < worst_kept_score:
                worst_kept_score = row.score
            m = margin(row.all_scores)
            if row.score < payload.confident_at_or_above or (m is not None and m < payload.min_margin):
                image_confident = False

        if worst_kept_score is None:
            continue  # every scored annotation on this image was garbage
        new_status = ImageStatus.ANNOTATED if image_confident else ImageStatus.IN_REVIEW
        if img.status != new_status:
            img.status = new_status
            session.add(img)
        if new_status == ImageStatus.ANNOTATED:
            n_confident += 1
        else:
            n_review += 1
        n_images_touched += 1

    session.commit()
    return {
        "images_touched": n_images_touched,
        "annotations_marked_garbage": n_garbage,
        "images_marked_review": n_review,
        "images_marked_confident": n_confident,
    }


@app.post("/api/images/{image_id}/classify_region")
def classify_region(
    image_id: int,
    payload: ClassifyRegionRequest,
    _user: User = Depends(get_current_user),
    session: Session = Depends(get_session),
):
    """Classify one arbitrary region (e.g. a manually drawn Add-box) without
    running the polygon detector -- just crop payload.polygon's bbox and run
    the classifiers on it.
    """
    img = session.get(ImageRecord, image_id)
    if img is None:
        raise HTTPException(404, "image not found")
    image_bgr = cv2.imread(str(IMAGES_DIR / img.filename))
    if image_bgr is None:
        raise HTTPException(500, f"failed to read image {img.filename}")

    kwargs = {}
    if payload.model_id:
        if payload.model_id not in MODEL_REGISTRY:
            raise HTTPException(400, f"unknown model_id: {payload.model_id}")
        kwargs["model_id"] = payload.model_id
    if payload.reject_threshold_pct is not None:
        kwargs["reject_threshold"] = payload.reject_threshold_pct / 100.0

    with _prediction_lock:
        return classify_crop(image_bgr, payload.polygon, **kwargs)


@app.get("/api/images/{image_id}/annotations")
def get_annotations(
    image_id: int, _user: User = Depends(get_current_user), session: Session = Depends(get_session)
):
    img = session.get(ImageRecord, image_id)
    if img is None:
        raise HTTPException(404, "image not found")
    rows = session.exec(
        select(AnnotationRecord).where(AnnotationRecord.image_id == image_id)
    ).all()
    return _annotate_track_conflicts(session, img, rows)


@app.put("/api/images/{image_id}/annotations")
def save_annotations(
    image_id: int,
    payload: AnnotationsSaveRequest,
    user: User = Depends(get_current_user),
    session: Session = Depends(get_session),
):
    img = session.get(ImageRecord, image_id)
    if img is None:
        raise HTTPException(404, "image not found")

    existing = session.exec(
        select(AnnotationRecord).where(AnnotationRecord.image_id == image_id)
    ).all()
    for row in existing:
        session.delete(row)

    for ann in payload.annotations:
        session.add(
            AnnotationRecord(
                image_id=image_id,
                track_id=ann.track_id,
                category_name=ann.category_name,
                polygon=ann.polygon,
                is_garbage=ann.is_garbage,
                score=ann.score,
                all_scores=ann.all_scores,
                source=ann.source,
            )
        )

    img.status = ImageStatus.ANNOTATED
    img.annotated_by = user.username
    img.annotated_at = datetime.now(timezone.utc)
    session.add(img)
    session.commit()
    return {"ok": True, "saved": len(payload.annotations)}


# ---------- tracks ----------

@app.post("/api/tracks/interpolate")
def interpolate_track(
    payload: InterpolateTrackRequest,
    _user: User = Depends(get_current_user),
    session: Session = Depends(get_session),
):
    """Given the same sign boxed on a start frame and an end frame of the
    same imported video, linearly interpolate its polygon across every frame
    in between and upsert an AnnotationRecord with the shared track_id on
    each -- so you only have to place the box on the first and last frame
    the sign is visible in.
    """
    start_img = session.get(ImageRecord, payload.start_image_id)
    end_img = session.get(ImageRecord, payload.end_image_id)
    if start_img is None or end_img is None:
        raise HTTPException(404, "start or end image not found")
    if start_img.video_name is None or end_img.video_name is None:
        raise HTTPException(400, "both frames must come from an imported video (missing frame ordering)")
    if start_img.video_name != end_img.video_name:
        raise HTTPException(400, "start and end frames must be from the same video")
    if len(payload.start_polygon) != len(payload.end_polygon):
        raise HTTPException(400, "start and end polygons must have the same number of points")

    lo_idx, hi_idx = start_img.frame_index, end_img.frame_index
    lo_polygon, hi_polygon = payload.start_polygon, payload.end_polygon
    if lo_idx > hi_idx:
        lo_idx, hi_idx = hi_idx, lo_idx
        lo_polygon, hi_polygon = hi_polygon, lo_polygon

    frames = session.exec(
        select(ImageRecord)
        .where(ImageRecord.video_name == start_img.video_name)
        .where(ImageRecord.frame_index >= lo_idx)
        .where(ImageRecord.frame_index <= hi_idx)
        .order_by(ImageRecord.frame_index)
    ).all()

    span = hi_idx - lo_idx
    updated_ids: list[int] = []
    for frame in frames:
        t = 0.0 if span == 0 else (frame.frame_index - lo_idx) / span
        polygon = [
            [
                lo_polygon[i][0] + t * (hi_polygon[i][0] - lo_polygon[i][0]),
                lo_polygon[i][1] + t * (hi_polygon[i][1] - lo_polygon[i][1]),
            ]
            for i in range(len(lo_polygon))
        ]

        existing = session.exec(
            select(AnnotationRecord)
            .where(AnnotationRecord.image_id == frame.id)
            .where(AnnotationRecord.track_id == payload.track_id)
        ).first()
        if existing is not None:
            existing.category_name = payload.category_name
            existing.polygon = polygon
            existing.is_garbage = payload.is_garbage
            existing.source = AnnotationSource.HUMAN
            existing.updated_at = datetime.now(timezone.utc)
            session.add(existing)
        else:
            session.add(AnnotationRecord(
                image_id=frame.id,
                track_id=payload.track_id,
                category_name=payload.category_name,
                polygon=polygon,
                is_garbage=payload.is_garbage,
                source=AnnotationSource.HUMAN,
            ))

        if frame.status == ImageStatus.UNANNOTATED:
            frame.status = ImageStatus.IN_PROGRESS
            session.add(frame)
        updated_ids.append(frame.id)

    session.commit()
    return {"updated_images": updated_ids, "count": len(updated_ids)}


# ---------- video ingestion ----------

@app.post("/api/videos/import")
async def video_import_endpoint(
    payload: VideoImportRequest,
    _user: User = Depends(get_current_user),
    session: Session = Depends(get_session),
):
    video_path = Path(payload.path).expanduser()
    if not video_path.is_file():
        raise HTTPException(400, f"file not found: {video_path}")

    frames = await run_in_threadpool(
        import_video, video_path, payload.every_nth_frame, payload.max_frames
    )

    folder_override = payload.folder.strip() if payload.folder and payload.folder.strip() else None

    existing = {img.filename for img in session.exec(select(ImageRecord)).all()}
    inserted = 0
    for frame in frames:
        if frame["filename"] in existing:
            continue
        # commit per-row and swallow unique-constraint races: another import
        # (e.g. a concurrently-running background extraction) may insert the
        # same filename between our existence check and this insert
        try:
            session.add(ImageRecord(
                filename=frame["filename"],
                width=frame["width"],
                height=frame["height"],
                video_name=folder_override or frame.get("video_name"),
                frame_index=frame.get("frame_index"),
            ))
            _commit_with_retry(session)
            inserted += 1
        except IntegrityError:
            session.rollback()

    return {"extracted": len(frames), "inserted": inserted}


@app.post("/api/folders/import")
def import_folder_endpoint(
    payload: FolderImportRequest,
    _user: User = Depends(get_current_user),
    session: Session = Depends(get_session),
):
    """Registers every image already in an arbitrary folder (e.g. frames
    extracted elsewhere) without re-extracting anything -- symlinks each file
    into IMAGES_DIR so the existing file-serving endpoint keeps working
    unchanged, and tags them all with one folder (video_name)."""
    src_dir = Path(payload.path).expanduser()
    if not src_dir.is_dir():
        raise HTTPException(400, f"not a directory: {src_dir}")

    folder_name = (payload.folder.strip() if payload.folder and payload.folder.strip() else src_dir.name)

    existing = {img.filename for img in session.exec(select(ImageRecord)).all()}
    inserted = 0
    skipped_existing = 0
    skipped_name_collision = 0

    for path in sorted(src_dir.iterdir()):
        if path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        if path.name in existing:
            skipped_existing += 1
            continue

        dest = IMAGES_DIR / path.name
        if dest.exists() or dest.is_symlink():
            # a different file already claims this filename in IMAGES_DIR --
            # filenames must be globally unique (unique constraint), so this
            # one can't be imported without renaming; surface it as a count
            # rather than silently overwriting or erroring the whole import
            skipped_name_collision += 1
            continue

        try:
            with Image.open(path) as im:
                width, height = im.size
        except Exception:
            continue

        dest.symlink_to(path.resolve())
        try:
            session.add(ImageRecord(
                filename=path.name,
                width=width,
                height=height,
                video_name=folder_name,
            ))
            _commit_with_retry(session)
            inserted += 1
        except IntegrityError:
            session.rollback()
            dest.unlink(missing_ok=True)

    return {
        "inserted": inserted,
        "skipped_existing": skipped_existing,
        "skipped_name_collision": skipped_name_collision,
        "folder": folder_name,
    }


@app.post("/api/folders/rename")
def rename_folder(
    payload: FolderRenameRequest,
    _user: User = Depends(get_current_user),
    session: Session = Depends(get_session),
):
    """Bulk-renames the video_name (folder) tag across every image that has
    it, so a source can be organized/relabeled without re-importing."""
    new_name = payload.new_name.strip()
    if not new_name:
        raise HTTPException(400, "new_name must not be empty")

    query = select(ImageRecord)
    if payload.old_name is None:
        query = query.where(ImageRecord.video_name.is_(None))
    else:
        query = query.where(ImageRecord.video_name == payload.old_name)

    images = session.exec(query).all()
    for img in images:
        img.video_name = new_name
        session.add(img)
    session.commit()

    return {"renamed": len(images)}


@app.post("/api/folders/clear_annotations")
def clear_folder_annotations(
    payload: FolderClearAnnotationsRequest,
    _user: User = Depends(require_reviewer),
    session: Session = Depends(get_session),
):
    """Deletes every annotation on every image tagged with this folder
    (video_name) and resets those images back to unannotated -- for wiping
    a bad batch (e.g. a bogus predict_all run) without re-importing the
    images themselves. Reviewer-only since it's irreversible, same gate as
    delete_image."""
    query = select(ImageRecord)
    if payload.folder is None:
        query = query.where(ImageRecord.video_name.is_(None))
    else:
        query = query.where(ImageRecord.video_name == payload.folder)
    images = session.exec(query).all()

    deleted = 0
    for img in images:
        rows = session.exec(
            select(AnnotationRecord).where(AnnotationRecord.image_id == img.id)
        ).all()
        for row in rows:
            session.delete(row)
            deleted += 1
        img.status = ImageStatus.UNANNOTATED
        img.annotated_by = None
        img.annotated_at = None
        session.add(img)

    session.commit()
    return {"images_affected": len(images), "annotations_deleted": deleted}


# ---------- ground-truth COCO import ----------

@app.post("/api/import/coco")
def import_coco_endpoint(
    payload: CocoImportRequest,
    _user: User = Depends(require_reviewer),
    session: Session = Depends(get_session),
):
    """Bring in a pre-existing COCO annotations file (e.g. ground truth
    manually annotated elsewhere for a specific video) by matching each COCO
    image entry to an already-imported ImageRecord by filename, instead of
    re-annotating those frames from scratch in this tool.
    """
    json_path = Path(payload.path).expanduser()
    if not json_path.is_file():
        raise HTTPException(400, f"file not found: {json_path}")

    try:
        parsed = parse_coco_file(json_path, set(CLASS_NAMES))
    except (json.JSONDecodeError, KeyError) as e:
        raise HTTPException(400, f"could not parse COCO file: {e}")

    filename_to_image = {img.filename: img for img in session.exec(select(ImageRecord)).all()}

    matched_images = 0
    unmatched_images = 0
    skipped_existing = 0
    imported_annotations = 0

    for coco_image_id, filename in parsed["images"].items():
        img = filename_to_image.get(filename)
        if img is None:
            unmatched_images += 1
            continue

        anns = parsed["annotations_by_image"].get(coco_image_id, [])
        if not anns:
            continue

        if not payload.overwrite:
            has_existing = session.exec(
                select(AnnotationRecord).where(AnnotationRecord.image_id == img.id)
            ).first()
            if has_existing is not None:
                skipped_existing += 1
                continue
        else:
            for row in session.exec(
                select(AnnotationRecord).where(AnnotationRecord.image_id == img.id)
            ).all():
                session.delete(row)

        for ann in anns:
            session.add(AnnotationRecord(
                image_id=img.id,
                track_id=ann["track_id"],
                category_name=ann["category_name"],
                polygon=ann["polygon"],
                is_garbage=False,
                score=None,
                source=AnnotationSource.HUMAN,
            ))
            imported_annotations += 1

        img.status = ImageStatus.ANNOTATED
        img.annotated_by = f"coco_import:{Path(payload.path).name}"
        img.annotated_at = datetime.now(timezone.utc)
        session.add(img)
        matched_images += 1

    session.commit()

    known = set(CLASS_NAMES)
    unmatched_categories = sorted(
        name for name in parsed["raw_category_names"]
        if name.strip().lower().replace(" ", "_").replace("-", "_") not in known
    )

    return {
        "matched_images": matched_images,
        "unmatched_images": unmatched_images,
        "skipped_existing": skipped_existing,
        "imported_annotations": imported_annotations,
        "skipped_no_polygon": parsed["skipped_no_polygon"],
        "unmatched_categories": unmatched_categories,
    }


# ---------- team: distribution & stats ----------

@app.post("/api/distribute")
def distribute(
    payload: DistributeRequest,
    _user: User = Depends(require_reviewer),
    session: Session = Depends(get_session),
):
    if not payload.usernames:
        raise HTTPException(400, "usernames list is empty")

    query = select(ImageRecord)
    if payload.only_unassigned:
        query = query.where(ImageRecord.assigned_to.is_(None))
    images = session.exec(query).all()

    for i, img in enumerate(images):
        img.assigned_to = payload.usernames[i % len(payload.usernames)]
        session.add(img)
    session.commit()
    return {"distributed": len(images)}



@app.get("/api/stats")
def stats(_user: User = Depends(get_current_user), session: Session = Depends(get_session)):
    images = session.exec(select(ImageRecord)).all()
    by_status = Counter(img.status for img in images)

    completed_by_annotator: dict[str, Counter] = {}
    for img in images:
        key = img.annotated_by or "(not yet annotated)"
        completed_by_annotator.setdefault(key, Counter())[img.status] += 1

    queue_by_assignee: dict[str, Counter] = {}
    for img in images:
        key = img.assigned_to or "(unassigned)"
        queue_by_assignee.setdefault(key, Counter())[img.status] += 1

    return {
        "total_images": len(images),
        "by_status": by_status,
        "completed_by_annotator": {
            username: dict(counter) for username, counter in completed_by_annotator.items()
        },
        "queue_by_assignee": {
            username: dict(counter) for username, counter in queue_by_assignee.items()
        },
    }


# ---------- export ----------

@app.get("/api/export/coco")
def export_coco(_user: User = Depends(get_current_user), session: Session = Depends(get_session)):
    images = session.exec(select(ImageRecord)).all()
    rows = session.exec(select(AnnotationRecord)).all()
    filename_by_image_id = {img.id: img.filename for img in images}

    records: list[InstanceAnnotation] = []
    for row in rows:
        if row.is_garbage:
            continue
        filename = filename_by_image_id.get(row.image_id)
        if filename is None:
            continue
        records.append(
            InstanceAnnotation(
                track_id=row.track_id,
                # our classifier's class names are underscore_case; the
                # sodik Category enum values use spaces (e.g. "sign before stop")
                category=row.category_name.replace("_", " "),
                polygon=row.polygon,
                filename=filename,
                score=row.score,
            )
        )

    dataset = SequenceDataset(IMAGES_DIR.parent, load_annotations=False)
    return dataset.to_coco_annotations(records)
