"""Step 2.6 - clothing photo classifier: a CNN written by hand vs a pretrained ResNet18.

Data: Fashion-MNIST (Zalando, MIT licence), 28x28 grey pictures of 10 clothing types. It is a stand-in for
real product photos (the real set needs a Kaggle login). The README says so.
Downloads: Fashion-MNIST (~30 MB), ResNet18 ImageNet weights (~45 MB).
Run:  setup/py.sh -m src.reviewlens.vision
"""
import time

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from torch import nn
from torchvision import datasets, models

from src.common.paths import MODELS, RAW
from src.common.report import save_fig, save_json

SEED = 0
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CLASSES = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat", "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]


class SmallCNN(nn.Module):
    """Two conv blocks (conv - batch norm - ReLU, twice, then pooling) and a small classifier."""

    def __init__(self):
        super().__init__()
        def block(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(),
                                 nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(),
                                 nn.MaxPool2d(2), nn.Dropout(0.25))
        self.features = nn.Sequential(block(1, 32), block(32, 64))
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(64 * 7 * 7, 128), nn.ReLU(), nn.Dropout(0.4), nn.Linear(128, 10))

    def forward(self, x):
        return self.head(self.features(x))


def load():
    tr = datasets.FashionMNIST(RAW, train=True, download=True)
    te = datasets.FashionMNIST(RAW, train=False, download=True)
    Xtr = tr.data.float().div(255).unsqueeze(1)
    Xte = te.data.float().div(255).unsqueeze(1)
    return Xtr, tr.targets, Xte, te.targets


def augment(x):
    """Random shift of up to 2 pixels and a random left-right flip (clothes are mirror-symmetric enough)."""
    n = x.size(0)
    flip = torch.rand(n, device=x.device) < 0.5
    x = torch.where(flip[:, None, None, None], x.flip(3), x)
    pad = F.pad(x, (2, 2, 2, 2))
    dx, dy = np.random.randint(0, 5, 2)
    return pad[:, :, dy:dy + 28, dx:dx + 28]


@torch.no_grad()
def predict(model, X, prep=lambda x: x):
    model.eval()
    out = [model(prep(X[i:i + 1000].to(DEV))).argmax(1).cpu() for i in range(0, len(X), 1000)]
    return torch.cat(out)


def train(model, Xtr, ytr, Xva, yva, epochs, lr, prep=lambda x: x, aug=True, batch=128):
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    steps = epochs * int(np.ceil(len(Xtr) / batch))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps)
    Xtr, ytr = Xtr.to(DEV), ytr.to(DEV)
    curve = []
    for epoch in range(epochs):
        model.train()
        perm = torch.randperm(len(Xtr), device=DEV)
        for i in range(0, len(perm), batch):
            idx = perm[i:i + batch]
            x = augment(Xtr[idx]) if aug else Xtr[idx]
            opt.zero_grad()
            F.cross_entropy(model(prep(x)), ytr[idx]).backward()
            opt.step(); sched.step()
        acc = (predict(model, Xva, prep) == yva).float().mean().item()
        curve.append(acc)
        print(f"  epoch {epoch + 1}/{epochs} val acc {acc:.4f}")
    return curve


def main():
    torch.manual_seed(SEED); np.random.seed(SEED)
    Xtr, ytr, Xte, yte = load()
    perm = torch.randperm(len(Xtr), generator=torch.Generator().manual_seed(SEED))
    va_idx, tr_idx = perm[:5000], perm[5000:]
    Xva, yva, Xtr, ytr = Xtr[va_idx], ytr[va_idx], Xtr[tr_idx], ytr[tr_idx]
    out = {"n_train": len(Xtr), "n_val": len(Xva), "n_test": len(Xte)}
    rows = []

    # 1. no deep learning: logistic regression on raw pixels
    t0 = time.time()
    lr = LogisticRegression(max_iter=300).fit(Xtr.flatten(1).numpy()[:30000], ytr.numpy()[:30000])
    rows.append({"model": "logistic regression on pixels (30k images)", "test_accuracy": float(lr.score(Xte.flatten(1).numpy(), yte.numpy())),
                 "train_seconds": round(time.time() - t0, 1), "parameters": 7850})

    # 2. my CNN
    cnn = SmallCNN().to(DEV)
    t0 = time.time()
    curve = train(cnn, Xtr, ytr, Xva, yva, epochs=14, lr=3e-3)
    pred = predict(cnn, Xte)
    rows.append({"model": "small CNN (own, with augmentation)", "test_accuracy": float((pred == yte).float().mean()),
                 "train_seconds": round(time.time() - t0, 1), "parameters": int(sum(p.numel() for p in cnn.parameters())),
                 "val_accuracy_by_epoch": curve})
    cnn_pred = pred

    # 3. pretrained ResNet18 (ImageNet), fine-tuned; pictures are enlarged to 64x64 and repeated to 3 channels
    mean = torch.tensor([0.485, 0.456, 0.406], device=DEV).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=DEV).view(1, 3, 1, 1)
    prep = lambda x: (F.interpolate(x.repeat(1, 3, 1, 1), size=64, mode="bilinear") - mean) / std  # noqa: E731
    rn = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    rn.fc = nn.Linear(512, 10)
    rn = rn.to(DEV)
    t0 = time.time()
    curve2 = train(rn, Xtr, ytr, Xva, yva, epochs=4, lr=2e-3, prep=prep, aug=True, batch=128)
    pred2 = predict(rn, Xte, prep)
    rows.append({"model": "ResNet18 pretrained on ImageNet, fine-tuned", "test_accuracy": float((pred2 == yte).float().mean()),
                 "train_seconds": round(time.time() - t0, 1), "parameters": int(sum(p.numel() for p in rn.parameters())),
                 "val_accuracy_by_epoch": curve2})
    out["results"] = rows
    for r in rows:
        print({k: v for k, v in r.items() if k != "val_accuracy_by_epoch"})

    # where does the best model go wrong?
    best_pred = pred2 if curve2[-1] >= curve[-1] else cnn_pred                  # which one: decided on validation
    cm = confusion_matrix(yte.numpy(), best_pred.numpy())
    per_class = {CLASSES[i]: float(cm[i, i] / cm[i].sum()) for i in range(10)}
    off = cm.copy(); np.fill_diagonal(off, 0)
    worst = [(CLASSES[i], CLASSES[j], int(off[i, j])) for i, j in zip(*np.unravel_index(np.argsort(-off, axis=None)[:5], off.shape))]
    out["per_class_accuracy_best_model"] = per_class
    out["most_confused_pairs"] = [{"true": a, "predicted": b, "images": n} for a, b, n in worst]
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(10), CLASSES, rotation=90, fontsize=7)
    ax.set_yticks(range(10), CLASSES, fontsize=7)
    ax.set_title("Confusion matrix (best vision model, test set)")
    ax.grid(False)
    save_fig("reviewlens", "vision_confusion", fig)

    wrong = np.where(best_pred.numpy() != yte.numpy())[0][:16]
    fig, axes = plt.subplots(2, 8, figsize=(12, 3.4))
    for ax, i in zip(axes.ravel(), wrong):
        ax.imshow(Xte[i, 0], cmap="gray"); ax.axis("off")
        ax.set_title(f"is {CLASSES[yte[i]][:8]}\nsaid {CLASSES[best_pred[i]][:8]}", fontsize=7)
    save_fig("reviewlens", "vision_mistakes", fig)
    torch.save(cnn.state_dict(), MODELS / "fashion_cnn.pt")
    save_json("reviewlens", "vision", out)


if __name__ == "__main__":
    main()
