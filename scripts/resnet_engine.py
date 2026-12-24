"""In-memory ResNet-18 fine-tuning and evaluation used by the ResNet-vs-template-matching experiments.

Same recipe as scripts/retrain_type_classifier_18class.py: ImageNet weights, layer2-4 + fc trainable, Adam 1e-4,
<= 15 epochs, early stopping on validation loss (best checkpoint kept), brightness/contrast/saturation jitter 0.15,
images padded to a square and resized to a fixed input size. Differences (documented in the paper notes):
the data are uint8 arrays already padded to a square; batch 64; the resize happens on the GPU.
"""

import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from loguru import logger
from torchvision import models

DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
MEAN = torch.tensor([0.485, 0.456, 0.406], device=DEVICE).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225], device=DEVICE).view(1, 3, 1, 1)


def prep(batch: np.ndarray, size: int, train: bool) -> torch.Tensor:
    """uint8 [B,H,W,3] RGB -> normalised float [B,3,size,size] on the device (+ colour jitter when training)."""
    x = torch.from_numpy(batch).to(DEVICE).permute(0, 3, 1, 2).contiguous().float() / 255
    if train:
        b = x.shape[0]
        u = lambda: (1 + (torch.rand(b, 1, 1, 1, device=DEVICE) * 2 - 1) * 0.15)
        x = x * u()                                                       # brightness
        m = x.mean((1, 2, 3), keepdim=True); x = (x - m) * u() + m          # contrast
        g = x.mean(1, keepdim=True); x = (x - g) * u() + g                  # saturation
        x = x.clamp(0, 1)
    x = F.interpolate(x, size=(size, size), mode="bilinear", align_corners=False)
    return ((x - MEAN) / STD).contiguous()


def build_model(n_classes: int, unfreeze_all: bool = False) -> nn.Module:
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    for name, p in model.named_parameters():
        p.requires_grad = unfreeze_all or name.startswith(("layer2", "layer3", "layer4", "fc"))
    model.fc = nn.Linear(model.fc.in_features, n_classes)
    return model.to(DEVICE)


@torch.no_grad()
def predict(model: nn.Module, x: np.ndarray, size: int, bs: int = 256) -> np.ndarray:
    model.eval()
    return np.concatenate([model(prep(x[i:i + bs], size, False)).float().cpu().numpy() for i in range(0, len(x), bs)])


def fit(x_tr, y_tr, x_va, y_va, n_classes, size, epochs=15, patience=5, bs=64, lr=1e-4, seed=0, log=logger.info, unfreeze_all=False):
    """Returns the model with the best validation loss."""
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    model = build_model(n_classes, unfreeze_all)
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr)
    best, best_state, bad = 1e9, None, 0
    for ep in range(1, epochs + 1):
        model.train(); t0 = time.time(); order = rng.permutation(len(x_tr)); tl = 0.0
        for i in range(0, len(order), bs):
            idx = np.sort(order[i:i + bs])
            xb = prep(x_tr[idx], size, True); yb = torch.from_numpy(y_tr[idx]).to(DEVICE)
            loss = F.cross_entropy(model(xb), yb)
            opt.zero_grad(); loss.backward(); opt.step(); tl += loss.item() * len(idx)
        lg = predict(model, x_va, size)
        vl = float(F.cross_entropy(torch.from_numpy(lg), torch.from_numpy(y_va)))
        va = float((lg.argmax(1) == y_va).mean())
        log(f"epoch {ep}: train loss {tl / len(order):.4f}  val loss {vl:.4f}  val acc {va:.4f}  ({time.time() - t0:.0f}s)")
        if vl < best:
            best, bad = vl, 0; best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                log("early stop"); break
    model.load_state_dict(best_state)
    return model


def report(y, pred, n_classes):
    """accuracy, mean per-class accuracy, per-class accuracy, support"""
    support = np.bincount(y, minlength=n_classes)
    per = np.array([(pred[y == c] == c).mean() if support[c] else np.nan for c in range(n_classes)])
    return float((pred == y).mean()), float(np.nanmean(per)), per, support
