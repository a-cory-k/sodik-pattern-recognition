"""Do colour-gradient HOG, ring colour, ink topology, profiles, stroke and Hu moments help on GTSRB, on top of 3 HOG + chamfer max?
Usage: uv run python scripts/analyze_gtsrb_more_cues.py dev        (selection on the training frames only)
       uv run python scripts/analyze_gtsrb_more_cues.py test      (once; the cues that passed on dev, all together)
Rule fixed before looking at numbers: adopt a cue only if dev accuracy AND dev macro-class accuracy both rise by >= 0.5 pp over base (3 HOG + cham_max);
colour-gradient HOG is also tried as a replacement of the three grey HOG cues. The test run uses base + every adopted cue."""

import sys
from pathlib import Path

import numpy as np

HOME = Path.home() / "sodik_cache_local"
BASE = ["hog_ss8", "hog_g4", "hog_s1", "cham_max"]
MORE = ["cg_ss8", "cg_g4", "cg_s1", "ring", "topo", "prof_mean", "prof_max", "stroke", "hu"]
ALL = ["hog_ss8", "hog_g4", "hog_s1", "cham_mean", "cham_max", "gab_mean", "gab_max"] + MORE


def z(c):
    return (c - c.mean(-1, keepdims=True)) / (c.std(-1, keepdims=True) + 1e-9)


def load(split):
    a = np.load(HOME / f"gx_{split}.npz"); b = np.load(HOME / f"gm_{split}.npz")
    assert (a["labels"] == b["labels"]).all()
    return np.concatenate([a["cues"], a["extra"], b["more"]], 1), a["labels"], a["ids"]


def score(C, y, ids, use):
    s = z(C[:, [ALL.index(u) for u in use]]).sum(1)
    p = ids[s.argmax(1)]
    return 100 * (p == y).mean(), 100 * np.mean([(p[y == c] == c).mean() for c in np.unique(y)])


if __name__ == "__main__":
    split = sys.argv[1]
    C, y, ids = load(split)
    print(f"{split}: {len(y)} crops")
    ba, bm = score(C, y, ids, BASE)
    print(f"{'base (3 HOG + cham_max)':36s} acc {ba:5.2f} macro {bm:5.2f}")
    if split == "dev":
        passed = []
        for m in MORE:
            a, mm = score(C, y, ids, BASE + [m])
            ok = a - ba >= 0.5 and mm - bm >= 0.5
            print(f"{'base + ' + m:36s} acc {a:5.2f} macro {mm:5.2f}  {'PASS' if ok else ''}")
            passed += [m] if ok else []
        a, mm = score(C, y, ids, ["cg_ss8", "cg_g4", "cg_s1", "cham_max"])
        print(f"{'colour HOG instead of grey HOG':36s} acc {a:5.2f} macro {mm:5.2f}")
        a, mm = score(C, y, ids, BASE + MORE[:3])
        print(f"{'base + all three colour HOG':36s} acc {a:5.2f} macro {mm:5.2f}")
        if passed:
            a, mm = score(C, y, ids, BASE + passed)
            print(f"{'base + all passed ' + str(passed):36s} acc {a:5.2f} macro {mm:5.2f}")
    else:
        passed = sys.argv[2].split(",")
        a, mm = score(C, y, ids, BASE + passed)
        print(f"{'base + ' + '+'.join(passed):36s} acc {a:5.2f} macro {mm:5.2f}")
