"""Baselines against the template-matching recipe, on the same templates and test crops. Nothing is trained on signs.

chamfer : oriented chamfer distance (8 edge-orientation channels, both directions, truncated), best of 17 warped templates.
cdt     : colour distance transform (after Ruta et al. 2007): crop pixels are discretised into red/white/black/blue/yellow by
          fixed HSV rules and charged the distance to the nearest template pixel of the same colour; best of 17 warps.
resnet  : ImageNet-pretrained ResNet-50, layer2 / layer3 feature maps, cosine similarity, best template (no fine-tuning).

usage: DYLD_LIBRARY_PATH=/opt/homebrew/lib python scripts/baselines_edge_cnn.py railway RESULT.json OUT.json
       DYLD_LIBRARY_PATH=/opt/homebrew/lib python scripts/baselines_edge_cnn.py gtsrb SVG_DIR TEST_DIR GT.csv OUT.json
RESULT.json is a railway ResNet result file: its test_paths define the test crops.
"""

import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torchvision
from loguru import logger

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_railway_gtsrb_recipe import WARPS17, warp_stack  # noqa: E402

S, N_ORI, TRUNC, COLOURS = 64, 8, 10.0, 5


def edges(gray):
    """-> (N_ORI, S, S) binary edge map split by gradient orientation (mod 180)."""
    g = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), 1.0)
    gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)
    mag = np.hypot(gx, gy)
    on = cv2.Canny(g.astype(np.uint8), 0.3 * np.percentile(mag, 90), np.percentile(mag, 90), L2gradient=True) > 0
    ori = ((np.arctan2(gy, gx) % np.pi) / np.pi * N_ORI).astype(int) % N_ORI
    return np.stack([on & (ori == k) for k in range(N_ORI)])


def edge_dt(e):
    """Truncated distance to the nearest edge of the same (or a neighbouring, penalised) orientation, scaled to 0..1."""
    d = np.stack([np.minimum(cv2.distanceTransform((~e[k]).astype(np.uint8), cv2.DIST_L2, 3), TRUNC) for k in range(N_ORI)])
    return np.minimum(d, np.minimum(np.roll(d, 1, 0), np.roll(d, -1, 0)) + 3.0) / TRUNC


def colour_labels(rgb):
    """-> (S, S) 0 red, 1 white, 2 black, 3 blue, 4 yellow. Brightness is stretched first."""
    v = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)[..., 2].astype(np.float32)
    gain = 235.0 / max(np.percentile(v, 98), 40.0)
    hsv = cv2.cvtColor(np.clip(rgb * gain, 0, 255).astype(np.uint8), cv2.COLOR_RGB2HSV)
    h, s, v = hsv[..., 0].astype(int), hsv[..., 1], hsv[..., 2]
    out = np.where(v < 100, 2, 1)
    col = (s > 70) & (v > 50)
    out[col & ((h < 12) | (h > 160))] = 0
    out[col & (h >= 12) & (h < 40)] = 4
    out[col & (h >= 90) & (h < 140)] = 3
    return out


def colour_dt(lab, mask):
    """-> (COLOURS, S, S): distance to the nearest template pixel of each colour, truncated, 0..1 (1 if the colour is absent)."""
    out = np.ones((COLOURS, S, S), np.float32)
    for c in range(COLOURS):
        seed = (lab == c) & mask
        if seed.any():
            out[c] = np.minimum(cv2.distanceTransform((~seed).astype(np.uint8), cv2.DIST_L2, 3), TRUNC) / TRUNC
    return out


class Templates:
    def __init__(self, rgbs, masks):
        te, td, tc, tm = [], [], [], []
        for rgb, mask in zip(rgbs, masks):
            planes = [warp_stack(rgb[..., i], None, WARPS17, 255) for i in range(3)]
            ms = warp_stack(mask.astype(np.float32), None, WARPS17, 0) > 0.5
            for w in range(len(WARPS17)):
                img = np.clip(np.stack([p[w] for p in planes], -1), 0, 255).astype(np.uint8)
                e = edges(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY))
                te.append(e.reshape(-1))
                td.append(edge_dt(e).reshape(-1))
                tc.append(colour_dt(colour_labels(img), ms[w]).reshape(-1))
                tm.append(ms[w].reshape(-1))
        self.e = np.stack(te).astype(np.float32)
        self.e /= np.maximum(self.e.sum(1, keepdims=True), 1)
        self.d = np.stack(td).astype(np.float32)
        self.c = np.stack(tc).astype(np.float32)
        self.m = np.stack(tm).astype(np.float32)
        self.n = len(rgbs)

    def score(self, crops):
        """crops: list of RGB S x S -> dict method -> (n_crops, n_templates), larger is better."""
        e = np.stack([edges(cv2.cvtColor(c, cv2.COLOR_RGB2GRAY)).reshape(-1) for c in crops]).astype(np.float32)
        d = np.stack([edge_dt(x.reshape(N_ORI, S, S) > 0.5).reshape(-1) for x in e]).astype(np.float32)
        lab = np.stack([colour_labels(c) for c in crops])
        onehot = np.stack([(lab == c).reshape(len(crops), -1) for c in range(COLOURS)], 1).astype(np.float32)
        forward = (e / np.maximum(e.sum(1, keepdims=True), 1)) @ self.d.T
        chamfer = -(forward + d @ self.e.T)
        px = S * S
        cdt = -sum((onehot[:, c] @ (self.c[:, c * px:(c + 1) * px] * self.m).T) for c in range(COLOURS)) / self.m.sum(1)
        best = lambda x: x.reshape(len(crops), self.n, len(WARPS17)).max(2)
        return {"chamfer": best(chamfer), "cdt": best(cdt)}


def resnet_scores(crops, templates, batch=64):
    """crops / templates: lists of RGB images of any size."""
    device = torch.device("cpu")  # the GPU is busy with a training run
    m = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.DEFAULT).eval().to(device)
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

    def features(images):
        out = {"layer2": [], "layer3": []}
        for i in range(0, len(images), batch):
            x = np.stack([cv2.resize(im, (224, 224), interpolation=cv2.INTER_CUBIC) for im in images[i:i + batch]])
            x = (torch.from_numpy(x).permute(0, 3, 1, 2).contiguous().float() / 255 - mean) / std
            with torch.no_grad():
                y = m.layer1(m.maxpool(m.relu(m.bn1(m.conv1(x)))))
                l2 = m.layer2(y)
                l3 = m.layer3(l2)
            for name, f in (("layer2", l2), ("layer3", l3)):
                out[name].append(torch.nn.functional.normalize(f.flatten(1), dim=1).numpy())
            if i // batch % 20 == 0:
                logger.info(f"resnet features {i}/{len(images)}")
        return {k: np.concatenate(v) for k, v in out.items()}

    tf = features(templates)
    res = {}
    for i in range(0, len(crops), 1024):  # feature maps are large: score in chunks
        cf = features(crops[i:i + 1024])
        for k in tf:
            res.setdefault(f"resnet50_{k}", []).append(cf[k] @ tf[k].T)
    return {k: np.concatenate(v) for k, v in res.items()}


def report(name, scores, tcls, y, allowed=None):
    s = scores if allowed is None else np.where(allowed, scores, -np.inf)
    pred = tcls[s.argmax(1)]
    classes = np.unique(y)
    macro = float(np.mean([(pred[y == c] == c).mean() for c in classes]))
    acc = float((pred == y).mean())
    logger.info(f"RESULT {name:28s} acc {acc:.4f}  macro {macro:.4f}")
    return dict(acc=acc, macro=macro, pred=pred.tolist())


def main():
    mode, out = sys.argv[1], Path(sys.argv[-1])
    if mode == "gtsrb":
        from gtsrb_inputs import load_crop, load_templates, load_test_rows

        ids, _, trgb, tmask = load_templates(sys.argv[2])
        rows = load_test_rows(Path(sys.argv[3]), Path(sys.argv[4]))
        tcls, y = np.array(ids), np.array([r[1] for r in rows])
        crops = [load_crop(p, roi)[1] for p, _, roi in rows]
        rgbs, masks, big_crops, allowed = list(trgb), list(tmask), crops, None
    else:
        from color_scorer import render_all_templates_color
        from eval_shape_filter_calibrated import calibrate_bands, shape_ok_calibrated
        from eval_tm_type_classifier import build_test_set

        if os.environ.get("ADD_NUMBERS"):
            from real_gallery import add_real_numbers
            logger.info(f"stanicnik templates: {add_real_numbers()}")
        r = json.loads(Path(sys.argv[2]).read_text())
        classes, paths = r["classes"], r["test_paths"]
        y = np.array([classes.index(Path(p).relative_to(Path.home() / "Desktop/cropped_signs").parts[0]) for p in paths])
        rgbs, masks, tcls, ratios = [], [], [], []
        for cn, variants in sorted(render_all_templates_color().items()):
            for key, im in variants.items():
                th, tw = im.shape[:2]
                rgbs.append(cv2.resize(im, (S, S), interpolation=cv2.INTER_AREA))
                grey = cv2.cvtColor(rgbs[-1], cv2.COLOR_RGB2GRAY)
                from background_mask_exclude import foreground_mask_for_template

                masks.append(foreground_mask_for_template(grey))
                tcls.append(classes.index(cn))
                ratios.append(tw / th)
        tcls = np.array(tcls)
        big_crops = [cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB) for p in paths]
        crops = [cv2.resize(c, (S, S)) for c in big_crops]
        # the same aspect-ratio filter as the template-matching recipe (its bands are calibrated from labelled crops)
        test = {str(Path(p)) for p in paths}   # the filter is not calibrated on test crops
        if os.environ.get("EXCLUDE_JSON"):   # scoring only crops added later: the old test crops must stay out of the calibration as well
            test |= {str(Path(p)) for p in json.loads(Path(os.environ["EXCLUDE_JSON"]).read_text())["test_paths"]}
        import eval_tm_type_classifier as E
        removed = [c for c in os.environ.get("DROP_CLASS", "").split(",") if c]   # reproduce the old split: build_test_set() draws it class by class
        for c in removed:
            E.TYPE_CLASS_NAMES.remove(c)
        bands = calibrate_bands({c: [q for q in ps if str(q) not in test] for c, ps in build_test_set().items()})
        E.TYPE_CLASS_NAMES.extend(removed)
        fallback = np.array([[shape_ok_calibrated(c.shape[1] / c.shape[0], classes[k], tr, {}) for k, tr in zip(tcls, ratios)] for c in big_crops])   # template ratio only, no labels
        allowed = np.array([[shape_ok_calibrated(c.shape[1] / c.shape[0], classes[k], tr, bands) for k, tr in zip(tcls, ratios)] for c in big_crops])
    logger.info(f"{len(crops)} crops, {len(rgbs)} templates")
    res = {}
    templates = Templates(rgbs, masks)
    parts = [templates.score(crops[i:i + 256]) for i in range(0, len(crops), 256)]
    for k in ("chamfer", "cdt"):
        sc = np.concatenate([p[k] for p in parts])
        res[k] = report(k, sc, tcls, y)
        if allowed is not None:
            res[k + "+shape"] = report(k + "+shape", sc, tcls, y, allowed)
            res[k + "+fallback"] = report(k + "+fallback", sc, tcls, y, fallback)
    out.write_text(json.dumps(res))
    for k, sc in resnet_scores(big_crops, rgbs).items():
        res[k] = report(k, sc, tcls, y)
        if allowed is not None:
            res[k + "+shape"] = report(k + "+shape", sc, tcls, y, allowed)
            res[k + "+fallback"] = report(k + "+fallback", sc, tcls, y, fallback)
    out.write_text(json.dumps(res))


if __name__ == "__main__":
    main()
