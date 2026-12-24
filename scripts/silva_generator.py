"""Port of the synthetic traffic-sign generator of Lopes da Silva & Ramires Fernandes (DeLTA 2022), MIT licensed:
https://github.com/Nau3D/bridging-the-gap-between-real-and-synthetic-traffic-sign-datasets (generator.py).

Variant reproduced: solid random backgrounds + exponential brightness ("SE", no real data of any kind). Parameters are the
ones of their code. Differences: Perlin noise is computed here (the `noise` package is not a project dependency), confetti
noise runs in Numba, brightness scaling is vectorised. Sample order/RNG therefore differ from theirs.

usage: python scripts/silva_generator.py TEMPLATE_DIR OUT.npz [PER_CLASS] [SEED]
TEMPLATE_DIR holds CLASS.png or CLASS_VARIANT.png (RGBA), CLASS = 0..42.
"""

import multiprocessing as mp
import os
import random as rd
import re
import sys
from pathlib import Path
from random import randint, random, uniform

import cv2
import numpy as np
from loguru import logger
from numba import njit
from PIL import Image, ImageEnhance

N_CLASSES = int(os.environ.get("SILVA_NCLASSES", 43))  # 43 for GTSRB, 16 for the railway signs
OUT_SIZE = 32  # their network input; samples are stored already resized (their loader does Resize((32, 32)))


@njit("float64[:,:](int64, float64, int64, int64)", cache=True)
def perlin_fbm(size, scale, octaves, seed):
    """Fractal Perlin noise, persistence 0.5, lacunarity 2."""
    np.random.seed(seed)
    perm = np.random.permutation(256)
    out = np.zeros((size, size))
    for i in range(size):
        for j in range(size):
            total, amp, freq = 0.0, 1.0, 1.0
            for _ in range(octaves):
                x, y = i / scale * freq, j / scale * freq
                xi, yi = int(x) & 255, int(y) & 255
                xf, yf = x - int(x), y - int(y)
                u = xf * xf * xf * (xf * (xf * 6 - 15) + 10)
                v = yf * yf * yf * (yf * (yf * 6 - 15) + 10)
                vals = np.empty(4)
                for k in range(4):
                    dx, dy = k & 1, k >> 1
                    g = perm[(perm[(xi + dx) & 255] + yi + dy) & 255] & 7
                    gx = (1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 0.0, 0.0)[g]
                    gy = (1.0, 1.0, -1.0, -1.0, 0.0, 0.0, 1.0, -1.0)[g]
                    vals[k] = gx * (xf - dx) + gy * (yf - dy)
                top = vals[0] + u * (vals[1] - vals[0])
                bot = vals[2] + u * (vals[3] - vals[2])
                total += amp * (top + v * (bot - top))
                amp *= 0.5
                freq *= 2.0
            out[i, j] = total
    return out


@njit("void(uint8[:,:,:], int64, int64, float64, int64, int64)", cache=True)
def confetti(image, kh, kw, probability, spacing, seed):
    """Their confetti_noise: a sliding window that paints random-colour squares, with their skip counters."""
    np.random.seed(seed)
    h, w = image.shape[0], image.shape[1]
    y, x = 0, 0
    for i in range(h - kh):
        if y > 0:
            y -= 1
            continue
        for j in range(w - kw):
            if x > 0:
                x -= 1
                continue
            if np.random.random() <= probability:
                for c in range(3):
                    image[i:i + kh, j:j + kw, c] = np.random.randint(0, 256)
                y, x = kh + spacing, kw + spacing


def change_brightness(image, brightness):
    mask = image[..., 3] == 255 if image.shape[2] == 4 else np.ones(image.shape[:2], bool)
    hsv = cv2.cvtColor(image[..., :3], cv2.COLOR_BGR2HSV)
    old = hsv[..., 2][mask].mean()
    hsv[..., 2] = np.minimum(np.round(hsv[..., 2] * (brightness / max(old, 1e-6))), 255).astype(np.uint8)
    out = cv2.cvtColor(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR), cv2.COLOR_BGR2BGRA)
    if image.shape[2] == 4:
        out[..., 3] = image[..., 3]
    return out


def hsv_jitter(image):
    if random() < 0.8:  # hue shift in [-6, 10] OpenCV units = [-12, 20] degrees
        shift = uniform(0, 16) - 6
        hsv = cv2.cvtColor(image[..., :3], cv2.COLOR_BGR2HSV)
        hsv[..., 0] = (hsv[..., 0] + shift) % 180
        shifted = cv2.cvtColor(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR), cv2.COLOR_BGR2BGRA)
        shifted[..., 3] = image[..., 3]
        image = shifted
    if random() < 0.8:
        enhanced = ImageEnhance.Color(Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGRA2RGBA))).enhance(uniform(0.4, 2))
        image = cv2.cvtColor(np.asarray(enhanced), cv2.COLOR_BGRA2RGBA)
    return image


def rotate(image, angle=15):
    h, w = image.shape[:2]
    m = cv2.getRotationMatrix2D((h / 2, w / 2), randint(0, angle * 2) - angle, 1)
    return cv2.warpAffine(image, m, (h, w))


def perspective_transform(image):
    y, x = image.shape[:2]
    src = np.float32([[0, 0], [x, 0], [x, y], [0, y]])
    quadrant = np.float32([[1, 1], [-1, 1], [-1, -1], [1, -1]])
    disp = []
    for _ in range(4):
        u, v = uniform(0.05, 0.25), uniform(0.05, 0.25)
        disp.append([round(u * x), round(u * y)])  # their code: v is drawn but unused
    corners = np.float32([src[i] + disp[i] * quadrant[i] for i in range(4)])
    img = cv2.warpPerspective(image, cv2.getPerspectiveTransform(src, corners), (x, y))
    bx, by, bw, bh = cv2.boundingRect(corners)
    return img[by:bh + by, bx:bw + bx]


def add_perlin(sign, noise_bgr, alpha=0.6):
    y, x = sign.shape[:2]
    mask = sign[..., 3] == 255
    top, left = randint(0, noise_bgr.shape[0] - 512), randint(0, noise_bgr.shape[1] - 512)
    patch = cv2.resize(noise_bgr[top:top + 512, left:left + 512], (x, y), interpolation=cv2.INTER_AREA)
    mixed = cv2.cvtColor(cv2.addWeighted(sign[..., :3], alpha, patch, 1 - alpha, 0), cv2.COLOR_BGR2BGRA)
    sign = sign.copy()
    sign[mask] = mixed[mask]
    return sign


def add_background(sign, size, margin_range, limit):
    s = randint(size[0], size[1])
    image = cv2.resize(sign, (s, s), interpolation=cv2.INTER_AREA)
    image = change_brightness(image, 10 + random() ** 2 * 240)  # "exp2"
    margin = uniform(margin_range[0], margin_range[1])
    side = round(s / (1 - 2 * margin))
    background = np.zeros((side, side, 3), np.uint8)
    background[:] = (randint(0, 255), randint(0, 255), randint(0, 255))
    if (1 - s / side) / 2 < limit:
        x = y = round((side - s) / 2)
    else:
        y = randint(round(side * limit), round(side - side * limit - s))
        x = randint(round(side * limit), round(side - side * limit - s))
    out = Image.fromarray(background)
    fg = Image.fromarray(image)
    out.paste(fg, (y, x), mask=fg)
    return np.asarray(out)


def motion_blur(image, size):
    kernel = np.zeros((size, size))
    kernel[int((size - 1) / 2), :] = 1 / size
    return cv2.filter2D(image, -1, kernel)


def _init(templates, noise_bgr):
    cv2.setNumThreads(1)
    global TEMPLATES, NOISE
    TEMPLATES, NOISE = templates, noise_bgr


def generate_class(job):
    class_id, per_class, seed = job
    rd.seed(seed * 1000 + class_id)
    out = np.zeros((per_class, OUT_SIZE, OUT_SIZE, 3), np.uint8)
    large = round(per_class * 0.8)
    for i in range(per_class):
        image = TEMPLATES[class_id][randint(0, len(TEMPLATES[class_id]) - 1)].copy()
        image = hsv_jitter(image)
        if random() < 0.7:
            image = rotate(image)
        if random() < 0.6:
            image = perspective_transform(image)
        image = add_perlin(image, NOISE)
        if i < large:
            image = add_background(image, (18, 48), (0.07, 0.21), 0.14)
            if random() < 0.3:
                image = motion_blur(image, randint(2, 5))
        else:
            if random() < 0.5:
                image = np.ascontiguousarray(image)
                confetti(image, 16, 16, 0.03, 8, randint(0, 2**31 - 1))
            image = add_background(image, (12, 17), (0.20, 0.25), 0.19)
        rgb = Image.fromarray(np.ascontiguousarray(image[..., ::-1]))
        out[i] = np.asarray(rgb.resize((OUT_SIZE, OUT_SIZE), Image.BILINEAR))
    return out


def load_templates(path):
    templates = [[] for _ in range(N_CLASSES)]
    for f in sorted(Path(path).glob("*.png")):
        m = re.fullmatch(r"(\d+)(_\d+)?\.png", f.name)
        if m:
            image = cv2.imread(str(f), cv2.IMREAD_UNCHANGED)
            assert image.ndim == 3 and image.shape[2] == 4, f"{f} is not RGBA"
            templates[int(m.group(1))].append(image)
    assert all(templates), "a class has no template"
    return templates


def main():
    template_dir, out_path = sys.argv[1], Path(sys.argv[2])
    per_class = int(sys.argv[3]) if len(sys.argv) > 3 else 2000
    seed = int(sys.argv[4]) if len(sys.argv) > 4 else 0
    templates = load_templates(template_dir)
    n = perlin_fbm(2048, 100.0, 6, seed)
    noise_bgr = cv2.cvtColor(np.round((n - n.min()) / (n.max() - n.min()) * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    logger.info(f"{sum(map(len, templates))} templates, generating {per_class} per class")
    with mp.Pool(4, initializer=_init, initargs=(templates, noise_bgr)) as pool:
        parts = pool.map(generate_class, [(c, per_class, seed) for c in range(N_CLASSES)], chunksize=1)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_path, x=np.concatenate(parts), y=np.repeat(np.arange(N_CLASSES), per_class))
    logger.info(f"saved {out_path}")


if __name__ == "__main__":
    main()
