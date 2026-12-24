"""GTSRB: three HOG cues (+ colour), z-sum over the 43 templates. Usage: uv run python scripts/analyze_gtsrb_color.py dev|test"""
import os
import sys
import numpy as np

C = os.environ.get("SODIK_CACHE", os.path.expanduser("~/sodik_cache_local")) + "/"
sp = sys.argv[1]
g, c = np.load(C + f"gx_{sp}.npz"), np.load(C + f"gc_{sp}.npz")
assert (g["labels"] == c["labels"]).all()
H, L, ids = g["cues"], g["labels"], g["ids"]          # H: ss8, g4, s1
col0, col17 = c["cues"][:, 0:1], c["cues"][:, 1:2]
z = lambda X: (X - X.mean(2, keepdims=True)) / (X.std(2, keepdims=True) + 1e-9)


def rep(name, X):
    s = z(X).sum(1); ok = ids[s.argmax(1)] == L
    macro = np.mean([ok[L == k].mean() for k in np.unique(L)])
    print(f"{name:34s} acc {100*ok.mean():6.2f}  macro {100*macro:6.2f}")


rep("3 HOG", H); rep("colour (identity) only", col0); rep("colour (17 warps) only", col17)
rep("3 HOG + colour (identity)", np.concatenate([H, col0], 1)); rep("3 HOG + colour (17-warp mean)", np.concatenate([H, col17], 1))
