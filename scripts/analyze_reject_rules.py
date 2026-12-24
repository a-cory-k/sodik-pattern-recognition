"""Rejection of non-signs without fitted weights.
Every rule is an absolute score of the best template (max over the templates left by the shape filter); the threshold is the 1st percentile
of that score on non-test sign crops (keeps 99% of real signs) -- junk is never used to set it. Reported on held-out sign crops vs junk.
Usage: uv run python scripts/analyze_reject_rules.py"""
import pickle
import numpy as np

D = "docs/paper_draft/resnet_results/"
ld = lambda f: pickle.load(open(D + f, "rb"))["res"]
nontest, test, junk = ld("railway_tm_nontest_c16.pkl"), ld("railway_tm_test_c16.pkl") + ld("railway_tm_newclass_c16.pkl"), ld("reject_junk_scores.pkl")   # 2176 + 22 test crops
# cue order: zncc, hog_sobel, color, hog_gauss, g4_1, g4_17, ss8_1, ss8_17, s1_1, s1_17
RULES = {
    "current: 0.8 ZNCC + 0.2 HOG": lambda v: 0.8 * v[:, 0] + 0.2 * v[:, 1],
    "ZNCC only": lambda v: v[:, 0],
    "mean of 3 HOG cues (g4,ss8,s1 x17)": lambda v: v[:, [5, 7, 9]].mean(1),
    "mean of colour + 3 HOG cues (recipe)": lambda v: v[:, [2, 5, 7, 9]].mean(1),
    "mean of ZNCC + colour + 3 HOG": lambda v: v[:, [0, 2, 5, 7, 9]].mean(1),
    "min of colour + 3 HOG cues": lambda v: v[:, [2, 5, 7, 9]].min(1),
}


def best(res, f):
    out = []
    for r in res:
        rows = r[4]
        out.append(max(f(np.stack([x[2] for x in rows])).max(), -9) if rows else -9.0)   # no template passes the shape filter -> rejected
    return np.array(out)


def auc(pos, neg):
    allv = np.concatenate([pos, neg]); rk = allv.argsort().argsort() + 1
    return (rk[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


hard = [r for r in junk if r[1] == "junk_hard"]; div = [r for r in junk if r[1] == "junk_diverse"]
print(f"signs: calibration {len(nontest)} (non-test), held-out {len(test)}; junk: {len(hard)} hard + {len(div)} diverse\n")
print(f"{'rule':38s} {'thr':>6s} {'signs kept':>10s} {'hard rej':>9s} {'div rej':>8s} {'AUC':>6s}   (threshold = 1st pct of non-test signs)")
for name, f in RULES.items():
    cal, st, jh, jd = best(nontest, f), best(test, f), best(hard, f), best(div, f)
    thr = np.percentile(cal, 1)
    print(f"{name:38s} {thr:6.3f} {100*(st >= thr).mean():9.2f}% {100*(jh < thr).mean():8.2f}% {100*(jd < thr).mean():7.2f}% {auc(st, np.concatenate([jh, jd])):6.3f}")
f = RULES["current: 0.8 ZNCC + 0.2 HOG"]; st, jh, jd = best(test, f), best(hard, f), best(div, f)
print(f"\ncurrent rule at its published threshold 0.30: signs kept {100*(st>=.3).mean():.2f}%, hard rejected {100*(jh<.3).mean():.2f}%, diverse rejected {100*(jd<.3).mean():.2f}%")
# how many hard junk crops are rejected already by the shape filter alone
print(f"junk with no template passing the shape filter: hard {100*np.mean([not r[4] for r in hard]):.1f}%, diverse {100*np.mean([not r[4] for r in div]):.1f}%; signs {100*np.mean([not r[4] for r in test]):.2f}%")


# ---- operating points and per-class thresholds ------------------------------------------------------------------
def best_cls(res, f):
    s, c = [], []
    for r in res:
        if not r[4]:
            s.append(-9.0); c.append(""); continue
        v = f(np.stack([x[2] for x in r[4]])); i = int(v.argmax()); s.append(float(v[i])); c.append(r[4][i][0])
    return np.array(s), np.array(c)


print("\n== keep-rate sweep: global threshold | per-predicted-class threshold (junk rejected, hard / diverse) ==")
for name, f in RULES.items():
    if name.startswith("min"):
        continue
    cal, cc = best_cls(nontest, f); st, sc = best_cls(test, f); jh, hc = best_cls(hard, f); jd, dc = best_cls(div, f)
    for keep in (99, 97, 95):
        q = 100 - keep; thr = np.percentile(cal, q)
        tc = {c: np.percentile(cal[cc == c], q) for c in set(cc) if (cc == c).sum() >= 20 and c}
        pc = lambda s, c: np.array([x >= tc.get(k, thr) for x, k in zip(s, c)])
        print(f"{name:38s} keep {keep}%: global signs {100*(st>=thr).mean():5.1f} hard {100*(jh<thr).mean():5.1f} div {100*(jd<thr).mean():5.1f} | per-class signs {100*pc(st,sc).mean():5.1f} hard {100*(~pc(jh,hc)).mean():5.1f} div {100*(~pc(jd,dc)).mean():5.1f}")

# ---- figure: signs kept vs junk rejected, one point per threshold -----------------------------------------------------
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

fig, ax = plt.subplots(figsize=(3.4, 3.0), dpi=300)
junk_all = list(hard) + list(div)
for name, col, ls in (("current: 0.8 ZNCC + 0.2 HOG", "#9a9a9a", "--"), ("mean of 3 HOG cues (g4,ss8,s1 x17)", "#c4572b", "-"), ("mean of colour + 3 HOG cues (recipe)", "#2b6cb0", "-")):
    f = RULES[name]; st = best(test, f); sj = best(junk_all, f)
    ts = np.unique(np.concatenate([st, sj])); ts = ts[ts > -9]
    ax.plot([100 * (st >= t).mean() for t in ts], [100 * (sj < t).mean() for t in ts], ls, color=col, lw=1.4, label=name.replace("mean of ", "").replace(" (g4,ss8,s1 x17)", "").replace(" x17", ""))
thr3 = np.percentile(best(nontest, RULES["mean of 3 HOG cues (g4,ss8,s1 x17)"]), 5); f3 = RULES["mean of 3 HOG cues (g4,ss8,s1 x17)"]
ax.plot(100 * (best(test, f3) >= thr3).mean(), 100 * (best(junk_all, f3) < thr3).mean(), "o", color="#c4572b", ms=4)
ax.plot(100 * (st >= .3).mean() if False else 100 * (best(test, RULES["current: 0.8 ZNCC + 0.2 HOG"]) >= .3).mean(), 100 * (best(junk_all, RULES["current: 0.8 ZNCC + 0.2 HOG"]) < .3).mean(), "s", color="#6b6b6b", ms=4)
ax.set_xlim(85, 100.3); ax.set_ylim(30, 100.5); ax.set_xlabel("real signs kept (%)", fontsize=7); ax.set_ylabel("non-signs rejected (%)", fontsize=7)
ax.tick_params(labelsize=6); ax.grid(alpha=.25, lw=.5); ax.legend(fontsize=5.5, loc="lower left", frameon=False)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
fig.tight_layout(); fig.savefig(D + "fig_results_reject.png"); print("saved fig; 3-HOG thresholds:", {q: round(float(np.percentile(best(nontest, f3), q)), 3) for q in (1, 3, 5)}, "junk total", len(junk_all))
