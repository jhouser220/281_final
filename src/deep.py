"""Deep-learning models for patch cell-type classification.

Same task as the classical baseline (predict the majority label of each 16x16
patch), but instead of hand-crafted features these models see the raw pixels of
a WINDOW centred on the patch -- which also supplies spatial context.

Two models:
    SmallCNN            trained from scratch on the windows
    frozen encoder      ImageNet-pretrained ResNet-18 as a fixed feature
                        extractor + a class-balanced logistic-regression head

A streaming evaluator runs a model over an entire split tile-by-tile, so we
never hold all ~200k test windows in memory at once.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .preprocessing import PATCH, macenko_normalize, valid_patch_mask

WINDOW = 48                     # 3 x PATCH: patch + one ring of context
_SIDE = (224 - PATCH) // PATCH + 1
_IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
_IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _tile_windows(item, window=WINDOW, stain_normalize=True):
    """Windows + labels for every non-padding patch of one tile.
    Returns (W_arr (n, 3, window, window) float32, labels (n,) int)."""
    img = np.transpose(item["image"], (1, 2, 0)).astype(np.float32)
    if img.max() > 1.0:
        img = img / img.max()
    if stain_normalize:
        img = macenko_normalize(img)
    mask = item["semantic_mask"]

    pad = window // 2
    padded = np.pad(img, ((pad, pad), (pad, pad), (0, 0)), mode="reflect")
    keep = valid_patch_mask(item["image"], PATCH).reshape(_SIDE, _SIDE)

    wins, labels = [], []
    from collections import Counter
    for r in range(_SIDE):
        for c in range(_SIDE):
            if not keep[r, c]:
                continue
            cy, cx = r * PATCH + PATCH // 2, c * PATCH + PATCH // 2
            win = padded[cy:cy + window, cx:cx + window, :]      # (window, window, 3)
            wins.append(win.transpose(2, 0, 1))                  # -> (3, window, window)
            mp = mask[r * PATCH:(r + 1) * PATCH, c * PATCH:(c + 1) * PATCH]
            labels.append(Counter(mp.ravel()).most_common(1)[0][0])
    if not wins:
        return np.empty((0, 3, window, window), np.float32), np.empty((0,), np.int64)
    return np.asarray(wins, np.float32), np.asarray(labels, np.int64)


def sample_windows(dataset, per_class_cap=None, window=WINDOW, seed=0):
    """Collect windows across a split, capping the number kept per class
    (balanced subsample for tractable training). Rare classes keep everything."""
    rng = np.random.RandomState(seed)
    by_class = {}
    order = rng.permutation(len(dataset))
    for idx in order:
        Xw, yw = _tile_windows(dataset[int(idx)], window)
        for x, y in zip(Xw, yw):
            y = int(y)
            bucket = by_class.setdefault(y, [])
            if per_class_cap is None or len(bucket) < per_class_cap:
                bucket.append(x)
    X = np.concatenate([np.asarray(v) for v in by_class.values()]) if by_class else \
        np.empty((0, 3, window, window), np.float32)
    y = np.concatenate([np.full(len(v), k, np.int64) for k, v in by_class.items()])
    p = rng.permutation(len(y))
    return X[p], y[p]


# ------------------------------- CNN ----------------------------------------
class SmallCNN(nn.Module):
    def __init__(self, n_classes=15):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.MaxPool2d(2),                                             # 48 -> 24
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.MaxPool2d(2),                                             # 24 -> 12
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(0.3), nn.Linear(128, n_classes))

    def forward(self, x):
        return self.head(self.features(x))


def train_cnn(X, y, device, class_weight=None, epochs=8, batch_size=256, lr=1e-3, seed=0):
    torch.manual_seed(seed)
    model = SmallCNN(n_classes=15).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    w = None if class_weight is None else torch.tensor(class_weight, dtype=torch.float32, device=device)
    lossf = nn.CrossEntropyLoss(weight=w)
    Xt = torch.tensor(X); yt = torch.tensor(y)
    n = len(Xt)
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n)
        total = 0.0
        for i in range(0, n, batch_size):
            idx = perm[i:i + batch_size]
            xb = Xt[idx].to(device); yb = yt[idx].to(device)
            opt.zero_grad()
            loss = lossf(model(xb), yb)
            loss.backward(); opt.step()
            total += loss.item() * len(idx)
        print(f"  epoch {ep + 1}/{epochs}  loss {total / n:.4f}")
    return model


@torch.no_grad()
def predict_cnn_stream(model, dataset, device, batch_size=512, window=WINDOW):
    """Run the CNN over a whole split tile-by-tile. Returns (y_true, y_pred)."""
    model.eval()
    ys, ps = [], []
    for i in range(len(dataset)):
        Xw, yw = _tile_windows(dataset[i], window)
        if len(Xw) == 0:
            continue
        Xt = torch.tensor(Xw)
        preds = []
        for b in range(0, len(Xt), batch_size):
            preds.append(model(Xt[b:b + batch_size].to(device)).argmax(1).cpu())
        ps.append(torch.cat(preds).numpy()); ys.append(yw)
    return np.concatenate(ys), np.concatenate(ps)


# ------------------------- pretrained encoder -------------------------------
def load_encoder(device):
    """ImageNet-pretrained ResNet-18 with the classifier head removed (512-dim)."""
    from torchvision.models import ResNet18_Weights, resnet18
    net = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    net.fc = nn.Identity()
    net.eval().to(device)
    for p in net.parameters():
        p.requires_grad_(False)
    return net


@torch.no_grad()
def _embed_batch(encoder, x, device):
    """x: (n, 3, W, W) float in [0,1] -> (n, 512) embeddings."""
    x = F.interpolate(x, size=224, mode="bilinear", align_corners=False)
    x = (x - _IMAGENET_MEAN.to(x.device)) / _IMAGENET_STD.to(x.device)
    return encoder(x.to(device)).cpu().numpy()


@torch.no_grad()
def embed_array(encoder, X, device, batch_size=256):
    Xt = torch.tensor(X)
    out = [ _embed_batch(encoder, Xt[b:b + batch_size], device)
            for b in range(0, len(Xt), batch_size) ]
    return np.concatenate(out) if out else np.empty((0, 512), np.float32)


@torch.no_grad()
def embed_stream(encoder, dataset, device, batch_size=256, window=WINDOW):
    """Embed a whole split tile-by-tile. Returns (embeddings (N,512), y (N,))."""
    embs, ys = [], []
    for i in range(len(dataset)):
        Xw, yw = _tile_windows(dataset[i], window)
        if len(Xw) == 0:
            continue
        embs.append(embed_array(encoder, Xw, device, batch_size)); ys.append(yw)
    return np.concatenate(embs), np.concatenate(ys)
