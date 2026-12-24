"""Template folder with the kilometre posts that occur on the line ADDED to the standard ones (same file name: real one wins)."""

import shutil
import tempfile
from pathlib import Path

import augment_templates as AT
import eval_tm_type_classifier as E

ROOT = Path(__file__).resolve().parent.parent


def add_real_numbers() -> int:
    """Point every template loader at the combined folder; returns the number of stanicnik templates."""
    tmp = Path(tempfile.mkdtemp(prefix="tpl_add_")) / "t"
    shutil.copytree(E.TEMPLATES_DIR, tmp)
    shutil.copytree(ROOT / "templates_real_numbers" / "stanicnik", tmp / "stanicnik", dirs_exist_ok=True)
    E.TEMPLATES_DIR = tmp
    AT.TEMPLATES_DIR = str(tmp)
    return len(list((tmp / "stanicnik").glob("*.svg")))
