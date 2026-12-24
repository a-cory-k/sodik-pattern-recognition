"""Training recipe of Lopes da Silva & Ramires Fernandes (DeLTA 2022): their 3-conv CNN at 32x32, Adam 1e-4, batch 64,
ReduceLROnPlateau on the training loss, each epoch = 9 differently augmented copies of the set, 40 epochs.
The official GTSRB test set is evaluated after each epoch for the log only; the reported number is the LAST epoch
(no epoch is chosen by looking at the test set). Network and augmentations follow their model.py / train_dataset.py (MIT).

usage: python scripts/silva_train.py TRAIN.npz TEST_DIR GT.csv OUT.json [EPOCHS] [SEED] [CHECKPOINT]
"""

import csv
import json
import os
import sys
import time
from math import ceil
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from loguru import logger
from PIL import Image
from torchvision import transforms as T

N_CLASSES, SIZE = int(os.environ.get("SILVA_NCLASSES", 43)), 32


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1, self.bn1 = nn.Conv2d(3, 100, 5), nn.BatchNorm2d(100)
        self.conv2, self.bn2 = nn.Conv2d(100, 150, 5), nn.BatchNorm2d(150)
        self.conv3, self.bn3 = nn.Conv2d(150, 250, 5), nn.BatchNorm2d(250)
        self.conv_drop = nn.Dropout2d()  # p=0.5 as in their code (the paper's table says 0.05)
        self.fc1, self.fc2 = nn.Linear(250 * 4 * 4, 350), nn.Linear(350, N_CLASSES)

    def forward(self, x):
        x = self.conv_drop(self.bn1(F.leaky_relu(self.conv1(x))))
        x = self.conv_drop(self.bn2(F.max_pool2d(F.leaky_relu(self.conv2(x)), 2)))
        x = self.conv_drop(self.bn3(F.max_pool2d(F.leaky_relu(self.conv3(x)), 2)))
        x = F.relu(self.fc1(x.flatten(1)))
        return F.log_softmax(self.fc2(F.dropout(x, training=self.training)), dim=1)


AUGMENTS = [
    [], [T.ColorJitter(brightness=2)], [T.ColorJitter(hue=0.4)], [T.ColorJitter(contrast=2)], [T.ColorJitter(saturation=2)],
    [T.RandomAffine(degrees=5, translate=(0.1, 0.1))], [T.RandomRotation(5)],
    [T.Resize((ceil(SIZE * 1.1),) * 2), T.CenterCrop(SIZE)], [T.RandomAffine(degrees=5, shear=2)],
]


class Augmented(torch.utils.data.Dataset):
    def __init__(self, x, y):
        self.x, self.y = x, y
        self.tf = [T.Compose(a + [T.ToTensor()]) for a in AUGMENTS]

    def __len__(self):
        return len(self.y) * len(self.tf)

    def __getitem__(self, i):
        k, j = divmod(i, len(self.y))
        return self.tf[k](Image.fromarray(self.x[j])), int(self.y[j])


def load_test(test_dir, gt):
    if gt == "railway":   # the 2198 railway test crops (same ones as the other methods), squashed to 32x32 like the GTSRB crops
        R = Path("docs/paper_draft/resnet_results")
        split = json.load(open(R / "railway_split_c16.json"))
        paths = split["test_paths"] + json.load(open(R / "railway_split_c16_extra.json"))["test_paths"]
        ci = {c: i for i, c in enumerate(split["classes"])}
        to32 = T.Compose([T.Resize((SIZE, SIZE)), T.ToTensor()])
        x = torch.stack([to32(Image.open(p).convert("RGB")) for p in paths])
        return x, torch.tensor([ci[Path(p).relative_to(Path.home() / "Desktop/cropped_signs").parts[0]] for p in paths])
    rows = list(csv.DictReader(open(gt), delimiter=";"))
    to32 = T.Compose([T.Resize((SIZE, SIZE)), T.ToTensor()])
    x = torch.stack([to32(Image.open(Path(test_dir) / r["Filename"]).convert("RGB")) for r in rows])
    return x, torch.tensor([int(r["ClassId"]) for r in rows])


def main():
    train_npz, test_dir, gt, out = sys.argv[1], sys.argv[2], sys.argv[3], Path(sys.argv[4])
    epochs = int(sys.argv[5]) if len(sys.argv) > 5 else 40
    seed = int(sys.argv[6]) if len(sys.argv) > 6 else 0
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("mps")
    d = np.load(train_npz)
    loader = torch.utils.data.DataLoader(Augmented(d["x"], d["y"]), batch_size=64, shuffle=True, num_workers=4, persistent_workers=True)
    x_test, y_test = load_test(test_dir, gt)
    model = Net().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-4)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, "min", patience=5, factor=0.5)
    history = []
    ckpt = Path(sys.argv[7]) if len(sys.argv) > 7 else None  # resume after a reboot
    if ckpt and ckpt.exists():
        c = torch.load(ckpt, map_location=device, weights_only=False)
        model.load_state_dict(c["model"])
        opt.load_state_dict(c["opt"])
        sched.load_state_dict(c["sched"])
        history = c["history"]
        logger.info(f"resuming after epoch {len(history)}")
    for epoch in range(len(history) + 1, epochs + 1):
        t = time.time()
        model.train()
        total = torch.zeros((), device=device)
        for step, (x, y) in enumerate(loader):
            if step % 1000 == 0:
                logger.info(f"epoch {epoch}: batch {step}/{len(loader)}  ({time.time() - t:.0f}s)")
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = F.nll_loss(model(x), y)
            loss.backward()
            opt.step()
            total += loss.detach()
        train_loss = float(total) / len(loader.dataset)
        sched.step(train_loss)
        model.eval()
        with torch.no_grad():
            pred = torch.cat([model(b.to(device)).argmax(1).cpu() for b in x_test.split(256)])
        acc = float((pred == y_test).float().mean())
        macro = float(np.mean([float((pred[y_test == c] == c).float().mean()) for c in range(N_CLASSES)]))
        history.append(dict(epoch=epoch, train_loss=train_loss, test_acc=acc, test_macro_acc=macro, seconds=time.time() - t))
        logger.info(f"epoch {epoch}: train loss {train_loss:.5f}  test {acc:.4f}  macro {macro:.4f}  ({history[-1]['seconds']:.0f}s)")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(dict(n_train=len(d["y"]), epochs_done=epoch, test_acc=acc, test_macro_acc=macro, history=history, pred=pred.tolist())))
        if ckpt:
            torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), history=history), ckpt.with_suffix(".tmp"))
            ckpt.with_suffix(".tmp").replace(ckpt)


if __name__ == "__main__":
    main()
