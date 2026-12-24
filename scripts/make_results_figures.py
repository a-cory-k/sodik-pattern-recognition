"""Figures and numbers for the railway part of the experiments section (16 classes; 2176 old test crops + 22 crops of prepare_turn_off_electricity).
Usage: uv run python scripts/make_results_figures.py
Reads docs/paper_draft/resnet_results: railway_tm_test_c16.pkl, railway_tm_newclass_c16.pkl, railway_split_c16.json, railway_synthetic_s0_c16x.json (falls back to
the 2176-crop file), railway_real_*_c16x.json, railway_baselines_c16.json + railway_baselines_c16_extra.json. Writes fig_results_*.png and results_summary.json."""
import json, pickle, sys
from collections import defaultdict
from pathlib import Path
import cv2, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path[:0] = ["scripts", "src"]
import eval_tm_type_classifier as E
from eval_shape_filter_calibrated import calibrate_bands, shape_ok_calibrated
from eval_tm_type_classifier import build_test_set, render_all_templates
from PIL import Image

R = Path("docs/paper_draft/resnet_results"); NEW = "prepare_turn_off_electricity"
split = json.load(open(R / "railway_split_c16.json")); classes = split["classes"]; ci = {c: i for i, c in enumerate(classes)}
extra_paths = json.load(open(R / "railway_split_c16_extra.json"))["test_paths"]
paths = split["test_paths"] + extra_paths
cls_of = lambda p: Path(p).relative_to(Path.home() / "Desktop/cropped_signs").parts[0]
y = np.array([ci[cls_of(p)] for p in paths]); side = np.array([min(Image.open(p).size) for p in paths])
pred = {}
# --- template matching (calibrated filter, 3 HOG + colour, equal z-sum)
d = pickle.load(open(R / "railway_tm_test_c16.pkl", "rb")); d["res"] += pickle.load(open(R / "railway_tm_newclass_c16.pkl", "rb"))["res"]; ix = {n: i for i, n in enumerate(d["cues"])}
test = {str(Path(q).resolve()) for q in split["test_paths"]}
g = render_all_templates(); E.TYPE_CLASS_NAMES.remove(NEW)
cal = calibrate_bands({c: [q for q in v if str(q.resolve()) not in test] for c, v in build_test_set().items()})
tr = {(c, k): v.shape[1] / v.shape[0] for c, m in g.items() for k, v in m.items()}
z = lambda v: (v - v.mean()) / (v.std() + 1e-9); by = {r[0]: r for r in d["res"]}; tm = []
for p in paths:
    r = by[p]; w, h = Image.open(p).size; rows = [x for x in r[4] if shape_ok_calibrated(w / h, x[0], tr[x[0], x[1]], cal)]
    if not rows: tm.append(-1); continue
    V = np.stack([x[2] for x in rows]); s = sum(z(V[:, ix[c]]) for c in ("g4_17", "ss8_17", "s1_17", "color")); b = defaultdict(lambda: -1e9)
    for x, v in zip(rows, s): b[x[0]] = max(b[x[0]], v)
    tm.append(ci[max(b, key=b.get)])
pred["Template matching (ours)"] = np.array(tm)
# --- ResNet-18
def load_rn(name):
    f = R / f"{name}_c16x.json"; j = json.load(open(f)) if f.exists() else None
    if j is None: return None
    assert j["test_paths"] == split["test_paths"]; return np.array(j["pred"] + j["extra_pred"])
rs = load_rn("railway_synthetic_s0"); rr = load_rn("railway_real_1_s0")
if rs is not None: pred["ResNet-18, synthetic"] = rs
if rr is not None: pred["ResNet-18, real (all train crops)"] = rr
# --- baselines
b1 = json.load(open(R / "railway_baselines_c16.json")); b2 = json.load(open(R / "railway_baselines_c16_extra.json"))
for key, name in (("resnet50_layer3", "ImageNet ResNet-50 features"), ("chamfer", "Chamfer matching")):
    pred[name] = np.array(b1[key]["pred"] + b2[key]["pred"])
summ = {}
def metrics(p, yy):
    cs = np.unique(yy); return 100 * (p == yy).mean(), 100 * np.mean([(p[yy == c] == c).mean() for c in cs])
for n, p in pred.items():
    a, m = metrics(p, y); summ[n] = dict(acc=a, macro=m, errors=int((p != y).sum()), n=len(y)); print(f"{n:36s} n={len(y)} acc {a:5.2f} macro {m:5.2f} errors {(p != y).sum()}")
json.dump(summ, open(R / "results_summary.json", "w"), indent=1)
col = {"Template matching (ours)": "#1f4e9c", "ResNet-18, synthetic": "#b5342a", "ResNet-18, real (all train crops)": "#2a8a4a", "ImageNet ResNet-50 features": "#d89a1a", "Chamfer matching": "#777777"}
# --- (a) per-class accuracy
fig, ax = plt.subplots(figsize=(9, 5.6)); present = [c for c in range(len(classes)) if (y == c).any()]
order = sorted(present, key=lambda c: (pred["Template matching (ours)"][y == c] == c).mean())
for n, p in pred.items():
    ax.plot([100 * (p[y == c] == c).mean() for c in order], range(len(order)), "o", color=col[n], label=n, ms=6, alpha=.9)
ax.set_yticks(range(len(order))); ax.set_yticklabels([f"{classes[c]} ({(y == c).sum()})" for c in order], fontsize=8); ax.set_xlabel("accuracy on the test crops of the class [%]"); ax.grid(axis="x", alpha=.3)
ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3, frameon=False); ax.set_title("Per-class accuracy (number of test crops in brackets)"); ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig(R / "fig_results_per_class.png", dpi=170); plt.close(fig)
# --- (b) accuracy against crop size
bins = [0, 30, 45, 70, 120, 10000]; lab = ["<30", "30–45", "45–70", "70–120", "≥120"]; fig, ax = plt.subplots(figsize=(7.2, 4.4)); cnt = [((side >= a) & (side < b)).sum() for a, b in zip(bins[:-1], bins[1:])]
for n, p in pred.items():
    ax.plot(range(5), [100 * (p[(side >= a) & (side < b)] == y[(side >= a) & (side < b)]).mean() for a, b in zip(bins[:-1], bins[1:])], "o-", color=col[n], label=n, ms=5)
ax.set_xticks(range(5)); ax.set_xticklabels([f"{l}\n(n={c})" for l, c in zip(lab, cnt)], fontsize=8); ax.set_xlabel("shorter side of the crop [px]"); ax.set_ylabel("accuracy [%]"); ax.grid(alpha=.3)
ax.legend(fontsize=7.5, loc="lower right"); ax.spines[["top", "right"]].set_visible(False); fig.tight_layout(); fig.savefig(R / "fig_results_by_size.png", dpi=170); plt.close(fig)
# --- (c) amount of real training data
fr = [0.01, 0.05, 0.1]; ntr = {}; fig, ax = plt.subplots(figsize=(6.6, 4.4)); xs, ym, ya = [], [], []
for f in fr + [1.0]:
    vals = []
    for s in (0, 1, 2):
        pth = R / f"railway_real_{f:g}_s{s}_c16x.json"
        if pth.exists():
            j = json.load(open(pth)); p = np.array(j["pred"] + j["extra_pred"]); vals.append(metrics(p, y)); ntr[f] = j["n_train"]
    if vals: xs.append(f); ya.append([v[0] for v in vals]); ym.append([v[1] for v in vals])
if xs:
    for lst, st, nm in ((ya, "o-", "accuracy"), (ym, "s--", "mean per class")):
        ax.errorbar([ntr[f] for f in xs], [np.mean(v) for v in lst], yerr=[[np.mean(v) - min(v) for v in lst], [max(v) - np.mean(v) for v in lst]], fmt=st, color="#2a8a4a", label=f"ResNet-18 trained on real crops: {nm}", capsize=3)
    for k, ls in (("Template matching (ours)", "-"),):
        a, m = metrics(pred[k], y); ax.axhline(a, color=col[k], ls="-", lw=1.2, label="template matching: accuracy"); ax.axhline(m, color=col[k], ls="--", lw=1.2, label="template matching: mean per class")
    ax.set_xscale("log"); ax.set_xlabel("real training crops (all classes, log scale)"); ax.set_ylabel("%"); ax.grid(alpha=.3); ax.legend(fontsize=7, loc="lower right"); ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(R / "fig_results_training_amount.png", dpi=170)

# --- most frequent confusions (true -> predicted), for the error analysis paragraph
from collections import Counter
for n in ("Template matching (ours)", "ResNet-18, synthetic"):
    cnt = Counter((classes[a], classes[b] if b >= 0 else "none") for a, b in zip(y, pred[n]) if a != b)
    print(f"\n{n}: {int((pred[n] != y).sum())} errors; top confusions:"); [print(f"  {a} -> {b}: {k}") for (a, b), k in cnt.most_common(8)]
    print("  crops under 40 px: errors", int(((pred[n] != y) & (side < 40)).sum()), "of", int((side < 40).sum()))
