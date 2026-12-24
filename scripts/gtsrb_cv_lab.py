"""Fast classical-CV cue bank for GTSRB (all 43 templates scored at once).

Per crop (64x64 ROI) it returns dict cue_name -> (43,) similarity to every template.
Variants explored:
  masks   sil (template silhouette) / inner (silhouette without the rim) / rim
  prep    raw / clahe (local contrast equalisation of the crop)
  tmatch  template degraded to the crop's native resolution (resolution-matched)
  zncc    shift +-1 or +-3 px
  hog     cells 2/4/8/16, unsigned or signed orientation
  colour  per-cell HSV (S cosH, S sinH, S)

Usage: DYLD_LIBRARY_PATH=/opt/homebrew/lib uv run python scripts/gtsrb_cv_lab.py SPLIT OUT.npz
  SPLIT = dev | test   (paths are read from the GTSRB_* env variables, see main())
"""

import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

SCRIPTS = Path(__file__).resolve().parent
for p in (SCRIPTS, SCRIPTS.parent / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
from gaussian_hog_scorer import _kernels  # noqa: E402
from gradient_computation.di_zenzo import _gaussian_derivatives_gray  # noqa: E402
from gtsrb_inputs import SIDE as S, load_crop, load_templates  # noqa: E402

EPS = 1e-6
YY, XX = np.mgrid[0:S, 0:S]
RIM_FRAC = 0.13
BUCKETS = [16, 20, 24, 28, 32, 40, 48, 64]
CLAHE = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))


def cell_ids(g):
    return ((YY * g // S) * g + (XX * g // S)).ravel()


def grads(gray, sigma=2.0):
    sk, dk = _kernels(sigma, 3.0)
    gx, gy = _gaussian_derivatives_gray(np.ascontiguousarray(gray, np.float32), sk, dk)
    return np.hypot(gx, gy), np.arctan2(gy, gx)


def spatial_corners(g, soft):
    """[(cell index (S*S,), weight (S*S,))]: hard assignment, or bilinear voting into the 4 nearest cells."""
    if not soft:
        return [(cell_ids(g), np.ones(S * S, np.float32))]
    u = ((XX + 0.5) * g / S - 0.5).ravel(); v = ((YY + 0.5) * g / S - 0.5).ravel()
    x0 = np.floor(u).astype(int); y0 = np.floor(v).astype(int); fx = u - x0; fy = v - y0
    out = []
    for dx, dy, w in ((0, 0, (1 - fx) * (1 - fy)), (1, 0, fx * (1 - fy)), (0, 1, (1 - fx) * fy), (1, 1, fx * fy)):
        xi, yi = x0 + dx, y0 + dy
        ok = (xi >= 0) & (xi < g) & (yi >= 0) & (yi < g)
        out.append((np.where(ok, yi * g + xi, 0), (w * ok).astype(np.float32)))
    return out


def hog_vec(mag, ang, M, g, signed, soft=False, floor_k=0.0, sspatial=False):
    """mag/ang: (S,S) shared or (K,S,S) per template; M: (K,S,S) float mask -> (K, g*g*nb) per-cell L2 normalised.
    soft: linear voting between the two nearest orientation bins; sspatial: bilinear voting between the 4 nearest cells."""
    K = M.shape[0]
    nb = 18 if signed else 9
    a = np.degrees(ang) % (360.0 if signed else 180.0)
    binw = (360.0 if signed else 180.0) / nb
    corners = spatial_corners(g, sspatial)
    out = np.zeros((K, g * g * nb), np.float32)
    mag_k = np.broadcast_to(mag, M.shape).reshape(K, -1)
    Mk = M.reshape(K, -1)
    if soft:
        f = a / binw - 0.5
        b0f = np.floor(f); w1 = (f - b0f).astype(np.float32)
        b0 = (b0f.astype(np.intp)) % nb; b1 = (b0 + 1) % nb
        bins = [(np.broadcast_to(b0, M.shape).reshape(K, -1), 1 - np.broadcast_to(w1, M.shape).reshape(K, -1)),
                (np.broadcast_to(b1, M.shape).reshape(K, -1), np.broadcast_to(w1, M.shape).reshape(K, -1))]
    else:
        b = np.minimum((a / binw).astype(np.intp), nb - 1)
        bins = [(np.broadcast_to(b, M.shape).reshape(K, -1), np.ones(M.shape, np.float32).reshape(K, -1))]
    for k in range(K):
        w = mag_k[k] * Mk[k]
        for cid, cw in corners:
            for bk, bw in bins:
                out[k] += np.bincount(cid * nb + bk[k], weights=w * cw * bw[k], minlength=g * g * nb)
    h = out.reshape(K, g * g, nb)
    n = np.linalg.norm(h, axis=2, keepdims=True)
    if floor_k > 0:   # crop side only: cells whose energy is at the crop's own noise level are gated towards zero
        cov = np.stack([np.bincount(cell_ids(g), weights=Mk[k], minlength=g * g) for k in range(K)])
        valid = cov > 0.5 * (S // g) ** 2
        nn = np.where(valid, n[..., 0], np.nan)
        f = floor_k * np.nanpercentile(nn, 25, axis=1)[:, None, None]
        h = h / (n + EPS) * (n ** 2 / (n ** 2 + f ** 2 + EPS))
    else:
        h /= n + EPS
    return h.reshape(K, -1)


def cos_rows(a, b):
    return (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + EPS)


def color_planes(rgb):
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV_FULL).astype(np.float32)
    h, s = hsv[..., 0] * (2 * np.pi / 256), hsv[..., 1] / 255
    return np.stack([s * np.cos(h), s * np.sin(h), s])


def color_vec(planes, M, g=4):
    K = M.shape[0]
    cid = cell_ids(g)
    Mk = M.reshape(K, -1)
    cnt = np.stack([np.bincount(cid, weights=Mk[k], minlength=g * g) for k in range(K)])
    nc = planes.shape[0] if planes.ndim == 3 else planes.shape[1]
    out = np.empty((K, nc, g * g), np.float32)
    for k in range(K):
        for c in range(nc):
            pl = planes[c] if planes.ndim == 3 else planes[k, c]
            out[k, c] = np.bincount(cid, weights=pl.ravel() * Mk[k], minlength=g * g) / np.maximum(cnt[k], 1)
    return out.reshape(K, -1)


WARPS = [(0, 1, 1, 0), (-6, 1, 1, 0), (6, 1, 1, 0), (0, .92, .92, 0), (0, 1.08, 1.08, 0), (0, .9, 1.1, 0), (0, 1.1, .9, 0), (0, 1, 1, -.1), (0, 1, 1, .1)]


def warp_all(tgray, trgb, sil, w):
    """Affine perturbation about the centre: rotation (deg), x/y scale, x-shear. Applied to every template."""
    rot, sx, sy, sh, tx, ty = (tuple(w) + (0, 0))[:6]
    c = (S - 1) / 2
    R = cv2.getRotationMatrix2D((c, c), rot, 1.0)
    A = np.vstack([R, [0, 0, 1]]) @ np.array([[sx, sh, c - sx * c - sh * c], [0, sy, c - sy * c], [0, 0, 1]])
    A = A[:2].copy(); A[0, 2] += tx; A[1, 2] += ty
    wg = lambda im, b: cv2.warpAffine(im, A, (S, S), flags=cv2.INTER_LINEAR, borderValue=b)
    return (np.stack([wg(t, 255) for t in tgray]), np.stack([wg(t, (255, 255, 255)) for t in trgb]),
            np.stack([wg(m.astype(np.uint8), 0) > 0 for m in sil]))


class Bank:
    """Template data at one resolution bucket (templates blurred to `bucket` px and back)."""

    def __init__(self, tgray, trgb, sil, bucket, warp=None):
        if warp is not None:
            tgray, trgb, sil = warp_all(tgray, trgb, sil, warp)
        self.sil = sil
        self._rgb = trgb
        if bucket < S:
            deg = lambda im: cv2.resize(cv2.resize(im, (bucket, bucket), interpolation=cv2.INTER_AREA), (S, S), interpolation=cv2.INTER_LINEAR)
            tgray = np.stack([deg(t) for t in tgray]); trgb = np.stack([deg(t) for t in trgb])
        self.T = tgray.astype(np.float32)
        dts = [cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, 3) for m in sil]
        inner = np.stack([d > RIM_FRAC * S for d in dts])
        self.M = {"sil": sil.astype(np.float32), "inner": inner.astype(np.float32), "rim": (sil & ~inner).astype(np.float32)}
        self._c = {}
        self.mag, self.ang, _, _ = self.g(2.0)

    @property
    def planes(self):
        if "planes" not in self._c:
            self._c["planes"] = np.stack([color_planes(t) for t in self._rgb])
        return self._c["planes"]

    def g(self, sigma):
        key = ("g", sigma)
        if key not in self._c:
            sk, dk = _kernels(sigma, 3.0)
            gxy = [_gaussian_derivatives_gray(np.ascontiguousarray(t, np.float32), sk, dk) for t in self.T]
            gx = np.stack([a for a, _ in gxy]); gy = np.stack([b for _, b in gxy])
            self._c[key] = (np.hypot(gx, gy), np.arctan2(gy, gx), gx, gy)
        return self._c[key]

    def zn(self, mask):
        key = ("zn", mask)
        if key not in self._c:
            M = self.M[mask]; n = M.sum((1, 2)) + EPS
            mt = (M * self.T).sum((1, 2)) / n
            Tc = M * (self.T - mt[:, None, None])
            self._c[key] = (M, n, Tc, (Tc * Tc).sum((1, 2)))
        return self._c[key]

    def hogt(self, mask, g, signed, soft=False, sigma=2.0, ss=False):
        key = ("h", mask, g, signed, soft, sigma, ss)
        if key not in self._c:
            mag, ang, _, _ = self.g(sigma)
            self._c[key] = hog_vec(mag, ang, self.M[mask], g, signed, soft, 0.0, ss)
        return self._c[key]

    def colt(self, mask):
        key = ("c", mask)
        if key not in self._c:
            self._c[key] = color_vec(self.planes, self.M[mask])
        return self._c[key]


def zncc_all(bank, crop, mask, shift):
    M, n, Tc, tt = bank.zn(mask)
    pad = np.pad(crop.astype(np.float32), shift, mode="edge")
    best = np.full(M.shape[0], -1.0, np.float32)
    for dy in range(2 * shift + 1):
        for dx in range(2 * shift + 1):
            C = pad[dy:dy + S, dx:dx + S]
            mc = np.einsum("kij,ij->k", M, C) / n
            cov = np.einsum("kij,ij->k", Tc, C)
            varc = np.einsum("kij,ij->k", M, C * C) - n * mc * mc
            best = np.maximum(best, cov / np.sqrt(np.maximum(varc, 0) * tt + EPS))
    return best


def gncc_all(bank, gx, gy, mask, shift, sigma=2.0):
    """Dense gradient-vector cosine inside the mask (signed by construction), max over shifts."""
    _, _, tgx, tgy = bank.g(sigma)
    M = bank.M[mask]
    tn = np.sqrt(np.einsum("kij,kij->k", M, tgx * tgx + tgy * tgy)) + EPS
    px, py = np.pad(gx, shift, mode="edge"), np.pad(gy, shift, mode="edge")
    best = np.full(M.shape[0], -1.0, np.float32)
    for dy in range(2 * shift + 1):
        for dx in range(2 * shift + 1):
            cx, cy = px[dy:dy + S, dx:dx + S], py[dy:dy + S, dx:dx + S]
            dot = np.einsum("kij,kij->k", M * tgx, np.broadcast_to(cx, M.shape)) + np.einsum("kij,kij->k", M * tgy, np.broadcast_to(cy, M.shape))
            cn = np.sqrt(np.einsum("kij,ij->k", M, cx * cx + cy * cy)) + EPS
            best = np.maximum(best, dot / (tn * cn))
    return best


_BANKS: dict = {}
_TPL: dict = {}


def get_bank(bucket, warp=None):
    key = (bucket, warp)
    if key not in _BANKS:
        _BANKS[key] = Bank(_TPL["gray"], _TPL["rgb"], _TPL["sil"], bucket, None if warp is None else (WARPS[warp] if isinstance(warp, int) else warp))
    return _BANKS[key]


def clahe_rgb(rgb):
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    lab[..., 0] = CLAHE.apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


def cues_for(rgb, native_side):
    out = {}
    bucket = min(BUCKETS, key=lambda b: abs(b - min(native_side, S)))
    for prep in ("raw", "clahe"):
        im = rgb if prep == "raw" else clahe_rgb(rgb)
        gray = cv2.cvtColor(im, cv2.COLOR_RGB2GRAY)
        mag, ang = grads(gray)
        planes = color_planes(im)
        banks = [("", get_bank(S))] + ([("rm_", get_bank(bucket))] if prep == "raw" else [])
        for pre, bank in banks:
            tag = ("" if prep == "raw" else "clahe_") + pre
            out[tag + "zncc_sil1"] = zncc_all(bank, gray, "sil", 1)
            out[tag + "zncc_sil3"] = zncc_all(bank, gray, "sil", 3)
            out[tag + "zncc_inner3"] = zncc_all(bank, gray, "inner", 3)
            for g in (2, 4, 8, 16):
                out[tag + f"hog{g}_sil"] = cos_rows(hog_vec(mag, ang, bank.M["sil"], g, False), bank.hogt("sil", g, False))
            for g in (4, 8):
                out[tag + f"hog{g}_inner"] = cos_rows(hog_vec(mag, ang, bank.M["inner"], g, False), bank.hogt("inner", g, False))
            out[tag + "hog8s_sil"] = cos_rows(hog_vec(mag, ang, bank.M["sil"], 8, True), bank.hogt("sil", 8, True))
            out[tag + "hog4_rim"] = cos_rows(hog_vec(mag, ang, bank.M["rim"], 4, False), bank.hogt("rim", 4, False))
            out[tag + "zncc_rim3"] = zncc_all(bank, gray, "rim", 3)
            for m in ("sil", "inner", "rim"):
                out[tag + f"color_{m}"] = cos_rows(color_vec(planes, bank.M[m]), bank.colt(m))
    return out


def cues2_for(rgb, native_side):
    """Round 2: signed / soft HOG variants, dense gradient NCC; raw|clahe crop x full|resolution-matched templates."""
    out = {}
    bucket = min(BUCKETS, key=lambda b: abs(b - min(native_side, S)))
    for prep in ("raw", "clahe"):
        im = rgb if prep == "raw" else clahe_rgb(rgb)
        gray = cv2.cvtColor(im, cv2.COLOR_RGB2GRAY)
        for bname, bank in (("x", get_bank(S)), ("rm", get_bank(bucket))):
            tag = f"r2_{prep}_{bname}_"
            for sigma in (1.0, 2.0, 3.0):
                mag, ang = grads(gray, sigma)
                for g in ((4, 8, 16) if sigma == 2.0 else (8,)):
                    out[tag + f"hog{g}s_s{sigma:g}"] = cos_rows(hog_vec(mag, ang, bank.M["sil"], g, True), bank.hogt("sil", g, True, False, sigma))
                if sigma == 2.0:
                    out[tag + "hog8ss"] = cos_rows(hog_vec(mag, ang, bank.M["sil"], 8, True, True), bank.hogt("sil", 8, True, True, 2.0))
                    out[tag + "hog8s_inner"] = cos_rows(hog_vec(mag, ang, bank.M["inner"], 8, True), bank.hogt("inner", 8, True, False, 2.0))
                    out[tag + "hog4s_inner"] = cos_rows(hog_vec(mag, ang, bank.M["inner"], 4, True), bank.hogt("inner", 4, True, False, 2.0))
                    sk, dk = _kernels(2.0, 3.0)
                    gx, gy = _gaussian_derivatives_gray(np.ascontiguousarray(gray, np.float32), sk, dk)
                    out[tag + "gncc_sil"] = gncc_all(bank, gx, gy, "sil", 2)
                    out[tag + "gncc_inner"] = gncc_all(bank, gx, gy, "inner", 2)
            planes = color_planes(im)
            out[tag + "color_sil"] = cos_rows(color_vec(planes, bank.M["sil"]), bank.colt("sil"))
            out[tag + "color_inner"] = cos_rows(color_vec(planes, bank.M["inner"]), bank.colt("inner"))
    return out


def cues3_for(rgb, native_side):
    """Round 3: best HOG cues matched against affinely perturbed templates (max / mean over warps)."""
    out = {}
    bucket = min(BUCKETS, key=lambda b: abs(b - min(native_side, S)))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    m1, a1 = grads(gray, 1.0); m2, a2 = grads(gray, 2.0)
    per = {"hog8ss": [], "hog4": [], "hog8s_s1": []}
    for w in range(len(WARPS)):
        bk = get_bank(bucket, w)
        per["hog8ss"].append(cos_rows(hog_vec(m2, a2, bk.M["sil"], 8, True, True), bk.hogt("sil", 8, True, True, 2.0)))
        per["hog4"].append(cos_rows(hog_vec(m2, a2, bk.M["sil"], 4, False), bk.hogt("sil", 4, False, False, 2.0)))
        per["hog8s_s1"].append(cos_rows(hog_vec(m1, a1, bk.M["sil"], 8, True), bk.hogt("sil", 8, True, False, 1.0)))
    for k, v in per.items():
        v = np.stack(v)
        out[f"r3_max_{k}"] = v.max(0); out[f"r3_mean_{k}"] = v.mean(0); out[f"r3_id_{k}"] = v[0]
        out[f"r3_max5_{k}"] = v[:5].max(0)   # rotations + isotropic scales only
    return out


def stretch_rgb(rgb, lo_p=2, hi_p=98):
    """Linear brightness stretch of the whole crop (same gain on R,G,B, so hue is kept)."""
    lum = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    lo, hi = np.percentile(lum, [lo_p, hi_p])
    hi = max(hi, lo + 8.0)
    return np.clip((rgb.astype(np.float32) - lo) * (255.0 / (hi - lo)), 0, 255).astype(np.uint8)


def prep_gray(rgb, prep):
    """Gray image after one brightness normalisation (see cues4_for)."""
    if prep == "raw":
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    if prep == "clahe":
        return cv2.cvtColor(clahe_rgb(rgb), cv2.COLOR_RGB2GRAY).astype(np.float32)
    st = cv2.cvtColor(stretch_rgb(rgb), cv2.COLOR_RGB2GRAY).astype(np.float32)
    if prep == "stretch":
        return st
    if prep == "log":       # gradient of log-intensity = gradient / local brightness
        return 40.0 * np.log1p(st / 8.0)
    if prep == "gamma":     # gamma chosen so that the crop mean becomes mid-grey
        m = float(np.clip(st.mean() / 255.0, 0.05, 0.95))
        return 255.0 * (st / 255.0) ** (np.log(0.5) / np.log(m))
    if prep == "retinex":   # divide by the local mean (illumination estimate)
        return st / (cv2.GaussianBlur(st, (0, 0), 8.0) + 10.0) * 128.0
    raise ValueError(prep)


def lab_planes(rgb, rel=True):
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    ab = lab[..., 1:] - 128.0
    if rel:   # crop only: scale chroma by its own 95th percentile so dark / bright crops are comparable
        ab = ab / max(float(np.percentile(np.hypot(ab[..., 0], ab[..., 1]), 95)), 4.0)
    return np.stack([ab[..., 0], ab[..., 1]])


def cues4_for(rgb, native_side):
    """Round 4: brightness normalisation x the three HOG recipes (over warped templates) + brightness-robust colour cues."""
    out = {}
    bucket = min(BUCKETS, key=lambda b: abs(b - min(native_side, S)))
    for prep in ("raw", "stretch", "log", "gamma", "retinex", "clahe"):
        gray = prep_gray(rgb, prep)
        m1, a1 = grads(gray, 1.0); m2, a2 = grads(gray, 2.0)
        per = {"hog8ss": [], "hog4": [], "hog8s_s1": []}
        for w in range(len(WARPS)):
            bk = get_bank(bucket, w)
            per["hog8ss"].append(cos_rows(hog_vec(m2, a2, bk.M["sil"], 8, True, True), bk.hogt("sil", 8, True, True, 2.0)))
            per["hog4"].append(cos_rows(hog_vec(m2, a2, bk.M["sil"], 4, False), bk.hogt("sil", 4, False, False, 2.0)))
            per["hog8s_s1"].append(cos_rows(hog_vec(m1, a1, bk.M["sil"], 8, True), bk.hogt("sil", 8, True, False, 1.0)))
        for k, v in per.items():
            v = np.stack(v)
            out[f"r4_{prep}_mean_{k}"] = v.mean(0); out[f"r4_{prep}_max_{k}"] = v.max(0)
    bk = get_bank(bucket)
    st = stretch_rgb(rgb)
    for tag, im in (("raw", rgb), ("stretch", st)):
        pl = color_planes(im)
        for m in ("sil", "inner", "rim"):
            out[f"r4_col_hsv_{tag}_{m}"] = cos_rows(color_vec(pl, bk.M[m]), bk.colt(m))
    pl = lab_planes(st)
    if "labp" not in bk._c:
        bk._c["labp"] = np.stack([lab_planes(t, rel=False) for t in bk._rgb])
    for m in ("sil", "inner", "rim"):
        out[f"r4_col_lab_stretch_{m}"] = cos_rows(color_vec(pl, bk.M[m], 4), color_vec(bk._c["labp"], bk.M[m], 4))
    return out


def noise_sigma(gray):
    """Immerkaer fast noise estimate (std of additive noise)."""
    g = gray.astype(np.float32)
    k = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float32)
    return float(np.sqrt(np.pi / 2) * np.abs(cv2.filter2D(g, -1, k)[1:-1, 1:-1]).mean() / 6)


def pca_gray(rgb):
    """Grey image along the crop's principal colour axis (sign fixed to agree with luminance)."""
    X = rgb.reshape(-1, 3).astype(np.float32); mu = X.mean(0)
    w, v = np.linalg.eigh(np.cov((X - mu).T))
    ax = v[:, -1] * (1 if v[:, -1] @ np.array([0.299, 0.587, 0.114]) >= 0 else -1)
    return ((X - mu) @ ax + 128).reshape(S, S).astype(np.float32)


def cues5_for(rgb, native_side):
    """Round 5: noise-floor HOG normalisation / NLM prefilter / PCA grey, each with the 3-HOG recipe over warped templates."""
    out = {}
    bucket = min(BUCKETS, key=lambda b: abs(b - min(native_side, S)))
    gray0 = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    nlm = cv2.fastNlMeansDenoising(gray0, None, max(3.0, 1.5 * noise_sigma(gray0)), 3, 11).astype(np.float32)
    variants = [("none", gray0.astype(np.float32), fk) for fk in (1.0, 2.0, 4.0)] + [("nlm", nlm, fk) for fk in (0.0, 2.0)] + \
               [("pca", pca_gray(rgb), fk) for fk in (0.0, 2.0)]
    for pre, gray, fk in variants:
        m1, a1 = grads(gray, 1.0); m2, a2 = grads(gray, 2.0)
        per = {"hog8ss": [], "hog4": [], "hog8s_s1": []}
        for w in range(len(WARPS)):
            bk = get_bank(bucket, w); M = bk.M["sil"]
            per["hog8ss"].append(cos_rows(hog_vec(m2, a2, M, 8, True, True, fk), bk.hogt("sil", 8, True, True, 2.0)))
            per["hog4"].append(cos_rows(hog_vec(m2, a2, M, 4, False, False, fk), bk.hogt("sil", 4, False, False, 2.0)))
            per["hog8s_s1"].append(cos_rows(hog_vec(m1, a1, M, 8, True, False, fk), bk.hogt("sil", 8, True, False, 1.0)))
        for k, v in per.items():
            v = np.stack(v)
            out[f"r5_{pre}_f{fk:g}_{'max' if k == 'hog8s_s1' else 'mean'}_{k}"] = v.max(0) if k == "hog8s_s1" else v.mean(0)
    return out


TRANSL = [(0, 1, 1, 0, tx, ty) for tx in (-2, 0, 2) for ty in (-2, 0, 2) if (tx, ty) != (0, 0)]


def cues6_for(rgb, native_side):
    """Round 6: pure classical refinements of the 3-HOG recipe. tr = + translated templates (+-2 px); ss = bilinear spatial voting."""
    out = {}
    bucket = min(BUCKETS, key=lambda b: abs(b - min(native_side, S)))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    m1, a1 = grads(gray, 1.0); m2, a2 = grads(gray, 2.0)
    for tag, warps, ss in (("tr", list(range(len(WARPS))) + TRANSL, False), ("ss", list(range(len(WARPS))), True)):
        if os.environ.get("GTSRB_R6", tag) != tag:
            continue
        per = {"hog8ss": [], "hog4": [], "hog8s_s1": []}
        for w in warps:
            bk = get_bank(bucket, w); M = bk.M["sil"]
            per["hog8ss"].append(cos_rows(hog_vec(m2, a2, M, 8, True, True, 0.0, ss), bk.hogt("sil", 8, True, True, 2.0, ss)))
            per["hog4"].append(cos_rows(hog_vec(m2, a2, M, 4, False, False, 0.0, ss), bk.hogt("sil", 4, False, False, 2.0, ss)))
            per["hog8s_s1"].append(cos_rows(hog_vec(m1, a1, M, 8, True, False, 0.0, ss), bk.hogt("sil", 8, True, False, 1.0, ss)))
        for k, v in per.items():
            v = np.stack(v)
            out[f"r6_{tag}_{'max' if k == 'hog8s_s1' else 'mean'}_{k}"] = v.max(0) if k == "hog8s_s1" else v.mean(0)
            out[f"r6_{tag}_max_{k}"] = v.max(0)
            if tag == "tr":
                out[f"r6_tr9_{'max' if k == 'hog8s_s1' else 'mean'}_{k}"] = (v[:9].max(0) if k == "hog8s_s1" else v[:9].mean(0))   # the 9 affine warps only (= round 3)
    return out


TRANSL1 = [(0, 1, 1, 0, tx, ty) for tx in (-1, 0, 1) for ty in (-1, 0, 1) if (tx, ty) != (0, 0)]


def hough_center(rgb, param2=14):
    """Classical alignment: centre of the sign's circular ring by the Hough circle transform (None if no clear circle)."""
    g = cv2.GaussianBlur(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), (5, 5), 1.5)
    c = cv2.HoughCircles(g, cv2.HOUGH_GRADIENT, 1, S, param1=80, param2=param2, minRadius=22, maxRadius=40)
    if c is None:
        return None
    cx, cy, _ = c[0][0]
    return (cx, cy) if abs(cx - (S - 1) / 2) <= 8 and abs(cy - (S - 1) / 2) <= 8 else None


def cues7_for(rgb, native_side):
    """Round 7: Hough-circle centring of the crop, then the recipe over 9 affine warps (h9) or + 8 translations of +-1 px (h17)."""
    out = {}
    bucket = min(BUCKETS, key=lambda b: abs(b - min(native_side, S)))
    c = hough_center(rgb)
    if c is not None:
        M = np.float32([[1, 0, (S - 1) / 2 - c[0]], [0, 1, (S - 1) / 2 - c[1]]])
        rgb = cv2.warpAffine(rgb, M, (S, S), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    out["r7_found"] = np.full(43, float(c is not None), np.float32)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    m1, a1 = grads(gray, 1.0); m2, a2 = grads(gray, 2.0)
    per = {"hog8ss": [], "hog4": [], "hog8s_s1": []}
    for w in list(range(len(WARPS))) + TRANSL1:
        bk = get_bank(bucket, w); M_ = bk.M["sil"]
        per["hog8ss"].append(cos_rows(hog_vec(m2, a2, M_, 8, True, True), bk.hogt("sil", 8, True, True, 2.0)))
        per["hog4"].append(cos_rows(hog_vec(m2, a2, M_, 4, False), bk.hogt("sil", 4, False, False, 2.0)))
        per["hog8s_s1"].append(cos_rows(hog_vec(m1, a1, M_, 8, True), bk.hogt("sil", 8, True, False, 1.0)))
    for k, v in per.items():
        v = np.stack(v); agg = (lambda x: x.max(0)) if k == "hog8s_s1" else (lambda x: x.mean(0))
        out[f"r7_h9_{k}"] = agg(v[:9]); out[f"r7_h17_{k}"] = agg(v)
    return out


def _work(item):
    cv2.setNumThreads(1)
    path, roi = item
    _, rgb = load_crop(path, roi)
    native = min(roi[2] - roi[0] + 1, roi[3] - roi[1] + 1)
    d = {"2": cues2_for, "3": cues3_for, "4": cues4_for, "5": cues5_for, "6": cues6_for, "7": cues7_for}.get(os.environ.get("GTSRB_ROUND"), cues_for)(rgb, native)
    names = sorted(d)
    return names, np.stack([d[n] for n in names]).astype(np.float32)


def run(rows, out_path):
    """rows: list of (path, class, roi) -> saves cues [n, n_cues, 43], labels, names"""
    ids, tg, trgb, tm = load_templates(os.environ["GTSRB_SVG"])
    _TPL.update(gray=tg, rgb=trgb, sil=tm)
    t0 = time.time(); res = []; names = None
    with mp.get_context("fork").Pool(4) as pool:
        for i, (nm, a) in enumerate(pool.imap(_work, [(r[0], r[2]) for r in rows], chunksize=16), 1):
            names = nm; res.append(a)
            if i % 500 == 0:
                print(f"{i}/{len(rows)} {time.time() - t0:.0f}s", flush=True)
    np.savez_compressed(out_path, cues=np.stack(res), labels=np.array([r[1] for r in rows]), names=np.array(names), ids=np.array(ids))
    print("saved", out_path, time.time() - t0, flush=True)


def dev_rows(train_dir, frames_per_track=4, seed=0):
    import csv
    rng = np.random.default_rng(seed); rows = []
    for cdir in sorted(Path(train_dir).glob("[0-9][0-9][0-9][0-9][0-9]")):
        recs = list(csv.DictReader(open(cdir / f"GT-{cdir.name}.csv"), delimiter=";"))
        tracks = {}
        for r in recs:
            tracks.setdefault(r["Filename"][:5], []).append(r)
        picks = []
        for t in tracks:
            fr = tracks[t]
            picks += [fr[int(i)] for i in np.linspace(0, len(fr) - 1, frames_per_track)]   # 4 frames per track, near to far
        for r in picks:
            roi = tuple(int(r[k]) for k in ("Roi.X1", "Roi.Y1", "Roi.X2", "Roi.Y2"))
            rows.append((cdir / r["Filename"], int(r["ClassId"]), roi))
    return rows


if __name__ == "__main__":
    from gtsrb_inputs import load_test_rows
    split, out = sys.argv[1], sys.argv[2]
    if split == "dev":
        rows = dev_rows(os.environ["GTSRB_TRAIN"])
    else:
        rows = load_test_rows(os.environ["GTSRB_TEST"], os.environ["GTSRB_GT"])
    run(rows, out)
