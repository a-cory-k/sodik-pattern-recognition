import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

BACKEND_DIR = REPO_ROOT / "annotation_tool" / "backend"
DATA_DIR = BACKEND_DIR / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

DB_PATH = Path(
    os.environ.get("SODIK_ANNOTATION_DB_PATH", DATA_DIR / "annotations.db")
).expanduser()
DATABASE_URL = f"sqlite:///{DB_PATH}"

# Folder to annotate. Must contain an `images/` subdirectory (same convention
# as SequenceDataset), so COCO export can reuse SequenceDataset unchanged.
IMAGE_ROOT = Path(
    os.environ.get(
        "SODIK_ANNOTATION_IMAGE_ROOT",
        REPO_ROOT / "annotation_tool" / "sample_data",
    )
).expanduser()
IMAGES_DIR = IMAGE_ROOT / "images"

CHECKPOINT_DIR = Path(os.environ.get("SODIK_CHECKPOINT_DIR", Path.home() / "Desktop"))

# Local cache of resized/recompressed copies for on-screen display, so
# switching between images stored on a slow remote mount doesn't require
# re-transferring the full-resolution original every time. Predict/classify
# always read the original file directly, never this cache.
#
# Scoped under IMAGE_ROOT (not a fixed DATA_DIR path) because cache entries
# are keyed by numeric image id, and different SODIK_ANNOTATION_IMAGE_ROOT /
# SODIK_ANNOTATION_DB_PATH runs reassign the same ids to different files --
# a shared cache dir served stale images from a prior unrelated dataset
# under a coincidentally-matching id.
DISPLAY_CACHE_DIR = IMAGE_ROOT / ".display_cache"
DISPLAY_CACHE_MAX_WIDTH = 1600
