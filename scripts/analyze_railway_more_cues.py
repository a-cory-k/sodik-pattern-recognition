"""Extra cues on the railway crops (output of eval_railway_more_cues.py). Usage: uv run python scripts/analyze_railway_more_cues.py dev|test [cue,cue,...]
Calibrated shape filter as in the paper (bands from non-test crops, new class removed to reproduce the old split). Rule: adopt a cue only if dev accuracy AND mean-per-class both rise >= 0.5 pp."""
import json, pickle, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
import eval_tm_type_classifier as E
from eval_shape_filter_calibrated import calibrate_bands, shape_ok_calibrated
from eval_tm_type_classifier import build_test_set, render_all_templates
from PIL import Image

RR = Path("docs/paper_draft/resnet_results")
split = sys.argv[1]
d = pickle.load(open(RR / f"railway_tm_more_{split}.pkl", "rb")); ix = {n: i for i, n in enumerate(d["cues"])}
test = {str(Path(q).resolve()) for q in json.load(open(RR / "railway_split_c16.json"))["test_paths"]}
NEW = "prepare_turn_off_electricity"
g = render_all_templates(); E.TYPE_CLASS_NAMES.remove(NEW)
cal = calibrate_bands({c: [q for q in v if str(q.resolve()) not in test] for c, v in build_test_set().items()})
tr = {(c, k): v.shape[1] / v.shape[0] for c, m in g.items() for k, v in m.items()}
z = lambda v: (v - v.mean()) / (v.std() + 1e-9)
size = {r[0]: Image.open(r[0]).size for r in d["res"]}
FULL = ["g4_17", "ss8_17", "s1_17", "color"]
def run(cues):
    ok, cls = [], []
    for r in d["res"]:
        w, h = size[r[0]]; rows = [x for x in r[4] if shape_ok_calibrated(w / h, x[0], tr[x[0], x[1]], cal)]
        cls.append(r[1])
        if not rows: ok.append(False); continue
        V = np.stack([x[2] for x in rows]); s = sum(z(V[:, ix[c]]) for c in cues)
        best = defaultdict(lambda: -1e9)
        for x, v in zip(rows, s): best[x[0]] = max(best[x[0]], v)
        ok.append(max(best, key=best.get) == r[1])
    ok, cls = np.array(ok), np.array(cls)
    return 100 * ok.mean(), 100 * np.mean([ok[cls == c].mean() for c in sorted(set(cls))])
print(split, len(d["res"]), "crops")
ba, bm = run(FULL); print(f"{'base (3 HOG + colour)':34s} acc {ba:5.2f} macro {bm:5.2f}")
if split == "dev":
    passed = []
    for m in ["cham_mean", "cham_max", "gab_mean", "gab_max", "cg_ss8", "cg_g4", "cg_s1", "ring", "topo", "prof_mean", "prof_max", "stroke", "hu"]:
        a, mm = run(FULL + [m]); ok = a - ba >= 0.5 and mm - bm >= 0.5
        print(f"{'base + ' + m:34s} acc {a:5.2f} macro {mm:5.2f} {'PASS' if ok else ''}"); passed += [m] if ok else []
    print("passed:", passed)
else:
    use = sys.argv[2].split(","); a, mm = run(FULL + use); print(f"{'base + ' + '+'.join(use):34s} acc {a:5.2f} macro {mm:5.2f}")
