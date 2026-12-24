"""Fusions on ALL crops with the template-guessed mask. Usage: analyze_railway_all_templatemask.py rail_all.pkl [rail_all_real.pkl]"""
import pickle
import sys
from collections import defaultdict

import numpy as np

z = lambda v: (v - v.mean()) / (v.std() + 1e-9)


def load(path):
    d = pickle.load(open(path, "rb")); return d["cues"], d["res"]


def predict(rows, ix, weights, mode):
    cn = [r[0] for r in rows]; V = np.stack([r[2] for r in rows])
    f = (lambda c: V[:, ix[c]]) if mode == "lin" else (lambda c: z(V[:, ix[c]]))
    s = sum(w * f(c) for c, w in weights.items())
    best = defaultdict(lambda: -1e9)
    for c, x in zip(cn, s):
        best[c] = max(best[c], x)
    return max(best, key=best.get)


def report(path, variants, title):
    cues, res = load(path); ix = {n: i for i, n in enumerate(cues)}
    res = [r for r in res if r[4]]
    print(f"\n== {title}: {len(res)} crops ==")
    src = np.array([("merici_jizda_1" if "merici_jizda_1" in r[0] else "other") for r in res])
    cls = np.array([r[1] for r in res]); grp = np.array([r[2] for r in res]); ugrp = sorted(set(grp))
    gi = {g: np.where(grp == g)[0] for g in ugrp}; rng = np.random.default_rng(0); out = {}
    for name, (w, mode) in variants.items():
        if any(c not in ix for c in w):
            continue
        ok = np.array([predict(r[4], ix, w, mode) == r[1] for r in res]); out[name] = ok
        bs = [ok[np.concatenate([gi[g] for g in rng.choice(ugrp, len(ugrp))])].mean() for _ in range(100)]
        print(f"{name:46s} {100*ok.mean():5.1f}%  CI [{100*np.percentile(bs,2.5):.1f},{100*np.percentile(bs,97.5):.1f}]  "
              f"merici {100*ok[src=='merici_jizda_1'].mean():5.1f}  other {100*ok[src=='other'].mean():5.1f}  macro-class {100*np.mean([ok[cls==c].mean() for c in sorted(set(cls))]):5.1f}")
    return res, out


E_ = lambda *n: {k: 1.0 for k in n}
V = {
    "A deployed fallback: .6 zncc + .4 sobel-HOG": ({"zncc": .6, "hog_sobel": .4}, "lin"),
    "B .2 zncc/.6 Gauss-HOG/.2 colour (polygon weights)": ({"zncc": .2, "hog_gauss": .6, "color": .2}, "lin"),
    "C like B, HOG = 4x4 over 17 warps": ({"zncc": .2, "g4_17": .6, "color": .2}, "lin"),
    "D 3 HOG cues x 17 warps, equal z-sum": (E_("g4_17", "ss8_17", "s1_17"), "z"),
    "E D + colour": (E_("g4_17", "ss8_17", "s1_17", "color"), "z"),
    "F D + colour + zncc": (E_("g4_17", "ss8_17", "s1_17", "color", "zncc"), "z"),
    "G zncc+hog_gauss+colour, equal z-sum": (E_("zncc", "hog_gauss", "color"), "z"),
}
if __name__ == "__main__":
    res, out = report(sys.argv[1], V, "current templates (42 stanicnik variants)")
    cls = np.array([r[1] for r in res])
    for name in ("B .2 zncc/.6 Gauss-HOG/.2 colour (polygon weights)", "E D + colour"):
        if name in out:
            print(f"per class, {name}:", {c: f"{100*out[name][cls==c].mean():.1f}% (n={int((cls==c).sum())})" for c in sorted(set(cls))})
    if len(sys.argv) > 2:
        cheap = {k: v for k, v in V.items() if k[0] in "AB"}
        report(sys.argv[1], cheap, "old gallery, cheap cues only (reference)")
        report(sys.argv[2], cheap, "REAL-NUMBERS stanicnik gallery (163 numbers x 2 colours), cheap cues")
