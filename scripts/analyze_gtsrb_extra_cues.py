"""Does an extra classical cue (chamfer, Gabor) help the three-HOG z-sum on GTSRB?
Usage: uv run python scripts/analyze_gtsrb_extra_cues.py dev            (selection on the training frames only)
       uv run python scripts/analyze_gtsrb_extra_cues.py test SET       (once; SET = the combination chosen on dev, e.g. base+cham_max)
Rule fixed before looking at the numbers: adopt an extra cue only if dev accuracy AND dev macro-class accuracy both rise by >= 0.5 pp."""

import itertools
import sys
from pathlib import Path

import numpy as np

HOME = Path.home() / "sodik_cache_local"
NAMES = ["hog_ss8", "hog_g4", "hog_s1", "cham_mean", "cham_max", "gab_mean", "gab_max"]


def z(c):
    return (c - c.mean(-1, keepdims=True)) / (c.std(-1, keepdims=True) + 1e-9)


def load(split):
    a = np.load(HOME / f"gx_{split}.npz")
    return np.concatenate([a["cues"], a["extra"]], 1), a["labels"], a["ids"]


def score(C, y, ids, use):
    s = z(C[:, [NAMES.index(u) for u in use]]).sum(1)
    p = ids[s.argmax(1)]
    return 100 * (p == y).mean(), 100 * np.mean([(p[y == c] == c).mean() for c in np.unique(y)]), p


if __name__ == "__main__":
    split = sys.argv[1]
    C, y, ids = load(split)
    base = NAMES[:3]
    sets = {"base (3 HOG)": base}
    for extra in (["cham_mean"], ["cham_max"], ["gab_mean"], ["gab_max"], ["cham_max", "gab_mean"], ["cham_mean", "gab_mean"], ["cham_max", "gab_max"]):
        sets["base + " + "+".join(extra)] = base + extra
    for e in NAMES[3:]:
        sets[e + " alone"] = [e]
    if split == "test":
        sets = {k: v for k, v in sets.items() if k in ("base (3 HOG)", sys.argv[2])}
    print(f"{split}: {len(y)} crops")
    for k, v in sets.items():
        a, m, _ = score(C, y, ids, v)
        print(f"{k:32s} acc {a:5.2f}  macro {m:5.2f}")
