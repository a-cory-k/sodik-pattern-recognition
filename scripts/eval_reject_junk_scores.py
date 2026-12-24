"""Score non-sign crops (false candidates of our detector, plus the weather-themed junk set) with the same four template-matching cues as the signs,
so that absolute rejection rules can be compared (analyze_reject_rules.py). Usage: uv run python scripts/eval_reject_junk_scores.py OUT.pkl
Junk: up to N_HARD (default 1000) crops of scripts/hard_negative_junk (fixed seed, minus the three flagged as possibly real) + up to N_DIV (300) of ~/Desktop/junk_crops_diverse."""
import json, multiprocessing as mp, os, pickle, sys, time
from pathlib import Path
import numpy as np
import eval_railway_all_templatemask as R
import eval_tm_type_classifier as E
from color_scorer import render_all_templates_color
from eval_shape_filter_calibrated import calibrate_bands
from eval_tm_type_classifier import build_test_set, render_all_templates

HERE = Path(__file__).resolve().parent
SPLIT = HERE.parent / "docs/paper_draft/resnet_results/railway_split_c16.json"
NEW = "prepare_turn_off_electricity"
if __name__ == "__main__":
    out = Path(sys.argv[1])
    R.G["gray"] = render_all_templates(); R.G["rgb"] = render_all_templates_color()
    test = {Path(q).resolve() for q in json.load(open(SPLIT))["test_paths"]}
    E.TYPE_CLASS_NAMES.remove(NEW)
    R.G["bands"] = calibrate_bands({c: [q for q in ps if q.resolve() not in test] for c, ps in build_test_set().items()})
    rng = np.random.default_rng(0)
    hard = sorted((HERE / "hard_negative_junk").glob("*.png")); hard = [p for i, p in enumerate(hard) if i not in (888, 889, 890)]
    div = sorted((Path.home() / "Desktop/junk_crops_diverse").glob("*.png"))
    pick = lambda ps, n: [ps[i] for i in sorted(rng.permutation(len(ps))[:n])]
    items = [("junk_hard", p) for p in pick(hard, int(os.environ.get("N_HARD", 1000)))] + [("junk_diverse", p) for p in pick(div, int(os.environ.get("N_DIV", 300)))]
    res = pickle.load(open(out, "rb"))["res"] if out.exists() else []
    done = {r[0] for r in res}; items = [x for x in items if str(x[1]) not in done]
    print(len(items), "to do", flush=True); t0 = time.time()
    with mp.get_context("fork").Pool(int(os.environ.get("PROCS", 4))) as pool:
        for i, r in enumerate(pool.imap(R.one_crop, items, chunksize=2), 1):
            res.append(r)
            if i % 50 == 0 or i == len(items):
                pickle.dump({"cues": R.CUES, "res": res}, open(out.with_suffix(".tmp"), "wb")); out.with_suffix(".tmp").replace(out); print(f"{i}/{len(items)} {time.time()-t0:.0f}s", flush=True)
