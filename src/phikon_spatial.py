"""Spatial Phikon-v2 experiments for the 14 x 14 PhenoCell patch grid.

The frozen encoder produces one 1,024-dimensional contextual token per
16 x 16 image patch.  Every head is trained on identical rubric-subset rows;
unselected tokens remain available as spatial context but never enter the loss.
"""
from __future__ import annotations

import json
import os
import time
from copy import deepcopy
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.utils.class_weight import compute_class_weight
from torch import nn
from torch.utils.data import DataLoader, Dataset

from .data import load_datasets
from .embeddings import _normalized_image
from .rubric import score_predictions

SIDE = 14
TOKENS_PER_TILE = SIDE * SIDE
N_CLASSES = 15
PHIKON_DIM = 1024

# Keep a broken optional TensorFlow install out of the PyTorch-only image stack.
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")


def _label_name_map():
    return json.loads(Path("data/processed/label_dict.json").read_text(encoding="utf-8"))


def _split_grid_metadata(data, subset, split):
    """Return tile ids plus full-valid and selected-row grid maps."""
    selected_rows = subset[f"idx_{split}"]
    selected_tiles = data[f"tile_index_{split}"][selected_rows].astype(np.int64)
    tile_ids = np.unique(selected_tiles)
    tile_to_pos = {int(tile): pos for pos, tile in enumerate(tile_ids)}
    y_grid = np.full((len(tile_ids), TOKENS_PER_TILE), -100, np.int16)
    row_grid = np.full((len(tile_ids), TOKENS_PER_TILE), -1, np.int32)
    valid_grid = np.zeros((len(tile_ids), TOKENS_PER_TILE), bool)

    all_tiles = data[f"tile_index_{split}"].astype(np.int64)
    all_patches = data[f"patch_index_{split}"].astype(np.int64)
    for tile, patch in zip(all_tiles, all_patches):
        pos = tile_to_pos.get(int(tile))
        if pos is not None:
            valid_grid[pos, int(patch)] = True

    selected_patches = data[f"patch_index_{split}"][selected_rows].astype(np.int64)
    selected_y = data[f"y_{split}"][selected_rows].astype(np.int16)
    for local_row, (tile, patch, label) in enumerate(
        zip(selected_tiles, selected_patches, selected_y)
    ):
        pos = tile_to_pos[int(tile)]
        y_grid[pos, int(patch)] = label
        row_grid[pos, int(patch)] = local_row
    return tile_ids, y_grid, row_grid, valid_grid


def extract_phikon_grid_embeddings(
    data_path="data/processed/patch_dataset.npz",
    subset_path="data/processed/rubric_subset.npz",
    output_dir="data/processed/phikon_grids",
    token_output_path="data/processed/phikon_v2_embeddings.npz",
    batch_size=4,
):
    """Extract full-tile Phikon grids and the matching selected-token archive."""
    from transformers import AutoImageProcessor, AutoModel

    data = np.load(data_path, allow_pickle=True)
    subset = np.load(subset_path)
    datasets, _, _ = load_datasets()
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("Phikon grid extraction requires CUDA for practical execution")
    processor = AutoImageProcessor.from_pretrained("owkin/phikon-v2")
    model = AutoModel.from_pretrained(
        "owkin/phikon-v2", torch_dtype=torch.float16, low_cpu_mem_usage=True
    ).eval().to(device)
    timings = {"encoder": "owkin/phikon-v2", "device": str(device)}
    selected_payload = {}

    for split in ("train", "valid", "test"):
        tile_ids, y_grid, row_grid, valid_grid = _split_grid_metadata(data, subset, split)
        token_path = out / f"tokens_{split}.npy"
        tokens_mm = np.lib.format.open_memmap(
            token_path, mode="w+", dtype=np.float16,
            shape=(len(tile_ids), TOKENS_PER_TILE, PHIKON_DIM),
        )
        started = time.perf_counter()
        for start in range(0, len(tile_ids), batch_size):
            batch_ids = tile_ids[start:start + batch_size]
            images = [_normalized_image(datasets[split][int(tile)]) for tile in batch_ids]
            inputs = processor(
                images=images, return_tensors="pt", do_rescale=False
            )
            inputs = {key: value.to(device, non_blocking=True) for key, value in inputs.items()}
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
                encoded = model(**inputs).last_hidden_state[:, 1:, :]
            if encoded.shape[1:] != (TOKENS_PER_TILE, PHIKON_DIM):
                raise ValueError(f"Unexpected Phikon token shape: {tuple(encoded.shape)}")
            tokens_mm[start:start + len(batch_ids)] = encoded.cpu().numpy().astype(np.float16)
            if start == 0 or (start // batch_size) % 100 == 0:
                print(f"{split}: {min(start + batch_size, len(tile_ids))}/{len(tile_ids)} tiles", flush=True)
        tokens_mm.flush()
        timings[f"{split}_seconds"] = time.perf_counter() - started
        np.save(out / f"tile_ids_{split}.npy", tile_ids)
        np.save(out / f"y_grid_{split}.npy", y_grid)
        np.save(out / f"row_grid_{split}.npy", row_grid)
        np.save(out / f"valid_grid_{split}.npy", valid_grid)

        chosen = row_grid >= 0
        flat_rows = row_grid[chosen]
        selected = np.empty((chosen.sum(), PHIKON_DIM), np.float16)
        selected_y = np.empty(chosen.sum(), np.int16)
        tile_pos, patch_pos = np.nonzero(chosen)
        selected[flat_rows] = tokens_mm[tile_pos, patch_pos]
        selected_y[flat_rows] = y_grid[tile_pos, patch_pos]
        selected_payload[f"X_{split}"] = selected
        selected_payload[f"y_{split}"] = selected_y
        selected_payload[f"row_index_{split}"] = subset[f"idx_{split}"]

    np.savez_compressed(token_output_path, **selected_payload)
    Path("results").mkdir(exist_ok=True)
    Path("results/phikon_grid_extraction_timing.json").write_text(
        json.dumps(timings, indent=2), encoding="utf-8"
    )
    del model
    torch.cuda.empty_cache()
    return timings


class GridDataset(Dataset):
    def __init__(self, root, split):
        root = Path(root)
        self.tokens = np.load(root / f"tokens_{split}.npy", mmap_mode="r")
        self.labels = np.load(root / f"y_grid_{split}.npy", mmap_mode="r")
        self.rows = np.load(root / f"row_grid_{split}.npy", mmap_mode="r")
        self.valid = np.load(root / f"valid_grid_{split}.npy", mmap_mode="r")

    def __len__(self):
        return len(self.tokens)

    def __getitem__(self, index):
        return (
            torch.from_numpy(np.array(self.tokens[index], dtype=np.float32, copy=True)),
            torch.from_numpy(np.array(self.labels[index], dtype=np.int64, copy=True)),
            torch.from_numpy(np.array(self.rows[index], dtype=np.int64, copy=True)),
            torch.from_numpy(np.array(self.valid[index], dtype=bool, copy=True)),
        )


class ResidualConvBlock(nn.Module):
    def __init__(self, channels, dropout):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, groups=channels),
            nn.Conv2d(channels, channels, 1),
            nn.GroupNorm(8, channels), nn.GELU(), nn.Dropout2d(dropout),
        )

    def forward(self, x):
        return x + self.block(x)


class TokenMLPHead(nn.Module):
    name = "phikon_token_mlp"

    def __init__(self, hidden=256, dropout=.25):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(PHIKON_DIM), nn.Linear(PHIKON_DIM, hidden),
            nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, N_CLASSES),
        )

    def forward(self, tokens, valid=None):
        return self.net(tokens)


class SpatialCNNHead(nn.Module):
    name = "phikon_spatial_cnn"

    def __init__(self, hidden=192, dropout=.15, blocks=3):
        super().__init__()
        self.norm = nn.LayerNorm(PHIKON_DIM)
        self.project = nn.Linear(PHIKON_DIM, hidden)
        self.blocks = nn.Sequential(*[ResidualConvBlock(hidden, dropout) for _ in range(blocks)])
        self.classifier = nn.Conv2d(hidden, N_CLASSES, 1)

    def forward(self, tokens, valid=None):
        x = self.project(self.norm(tokens)).transpose(1, 2).reshape(-1, self.project.out_features, SIDE, SIDE)
        if valid is not None:
            x = x * valid.reshape(-1, 1, SIDE, SIDE)
        return self.classifier(self.blocks(x)).flatten(2).transpose(1, 2)


class SpatialTransformerHead(nn.Module):
    name = "phikon_spatial_transformer"

    def __init__(self, hidden=256, dropout=.15, layers=2, heads=8):
        super().__init__()
        self.norm = nn.LayerNorm(PHIKON_DIM)
        self.project = nn.Linear(PHIKON_DIM, hidden)
        self.position = nn.Parameter(torch.zeros(1, TOKENS_PER_TILE, hidden))
        layer = nn.TransformerEncoderLayer(
            hidden, heads, hidden * 2, dropout=dropout, activation="gelu",
            batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, layers)
        self.classifier = nn.Linear(hidden, N_CLASSES)
        nn.init.trunc_normal_(self.position, std=.02)

    def forward(self, tokens, valid=None):
        x = self.project(self.norm(tokens)) + self.position
        padding = ~valid if valid is not None else None
        return self.classifier(self.encoder(x, src_key_padding_mask=padding))


class MultiScalePyramidHead(nn.Module):
    """Fuse token, 3x3 (48 px), 7x7 (112 px), and whole-tile context."""
    name = "phikon_multiscale_pyramid"

    def __init__(self, hidden=128, dropout=.15):
        super().__init__()
        self.norm = nn.LayerNorm(PHIKON_DIM)
        self.project = nn.Linear(PHIKON_DIM, hidden)
        self.fuse = nn.Sequential(
            nn.Conv2d(hidden * 4, hidden * 2, 1), nn.GroupNorm(8, hidden * 2),
            nn.GELU(), nn.Dropout2d(dropout), ResidualConvBlock(hidden * 2, dropout),
            nn.Conv2d(hidden * 2, N_CLASSES, 1),
        )

    def forward(self, tokens, valid=None):
        x = self.project(self.norm(tokens)).transpose(1, 2).reshape(-1, self.project.out_features, SIDE, SIDE)
        mask = valid.reshape(-1, 1, SIDE, SIDE).to(x.dtype) if valid is not None else torch.ones_like(x[:, :1])
        x = x * mask
        contexts = [x]
        for kernel in (3, 7):
            numerator = F.avg_pool2d(x, kernel, stride=1, padding=kernel // 2) * (kernel ** 2)
            denominator = F.avg_pool2d(mask, kernel, stride=1, padding=kernel // 2) * (kernel ** 2)
            contexts.append(numerator / denominator.clamp_min(1))
        global_context = x.sum((2, 3), keepdim=True) / mask.sum((2, 3), keepdim=True).clamp_min(1)
        contexts.append(global_context.expand_as(x))
        return self.fuse(torch.cat(contexts, 1)).flatten(2).transpose(1, 2)


HEADS = {
    "token_mlp": TokenMLPHead,
    "spatial_cnn": SpatialCNNHead,
    "spatial_transformer": SpatialTransformerHead,
    "multiscale_pyramid": MultiScalePyramidHead,
}


def _class_weights(labels):
    labels = np.asarray(labels)
    labels = labels[labels >= 0]
    present = np.unique(labels)
    weights = np.ones(N_CLASSES, np.float32)
    weights[present] = compute_class_weight("balanced", classes=present, y=labels)
    return torch.tensor(weights)


def _collect_predictions(model, loader, device):
    model.eval()
    total = sum(int((dataset_item >= 0).sum()) for dataset_item in loader.dataset.rows)
    truth = np.empty(total, np.int64)
    pred = np.empty(total, np.int64)
    with torch.inference_mode():
        for tokens, labels, rows, valid in loader:
            tokens, valid = tokens.to(device, non_blocking=True), valid.to(device, non_blocking=True)
            with torch.autocast("cuda", enabled=device.type == "cuda", dtype=torch.float16):
                logits = model(tokens, valid)
            chosen = rows >= 0
            destinations = rows[chosen].numpy()
            truth[destinations] = labels[chosen].numpy()
            pred[destinations] = logits.argmax(-1).cpu()[chosen].numpy()
    return truth, pred


def _plot_deep_results(summary, output_dir):
    out = Path(output_dir)
    fig, ax = plt.subplots(figsize=(10, 5.5))
    ordered = summary.sort_values("test_macro_f1_biological")
    ax.barh(ordered["display_name"], ordered["test_macro_f1_biological"], color="#2E75B6")
    ax.set_xlabel("Test biological macro-F1")
    ax.set_title("Pathology-token architecture comparison")
    ax.grid(axis="x", alpha=.25)
    fig.tight_layout()
    Path("figures").mkdir(exist_ok=True)
    fig.savefig("figures/phikon_architecture_comparison.png", dpi=180)
    plt.close(fig)


def train_spatial_variants(
    grid_dir="data/processed/phikon_grids",
    output_dir="results/phikon_spatial",
    architectures=("token_mlp", "spatial_cnn", "spatial_transformer", "multiscale_pyramid"),
    epochs=30,
    patience=5,
    batch_size=32,
    learning_rate=3e-4,
    seed=281,
):
    """Train all frozen-token heads; select epochs on validation, then test once."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    datasets = {split: GridDataset(grid_dir, split) for split in ("train", "valid", "test")}
    loaders = {
        "train": DataLoader(datasets["train"], batch_size=batch_size, shuffle=True,
                            num_workers=0, pin_memory=device.type == "cuda"),
        "valid": DataLoader(datasets["valid"], batch_size=batch_size, shuffle=False,
                            num_workers=0, pin_memory=device.type == "cuda"),
        "test": DataLoader(datasets["test"], batch_size=batch_size, shuffle=False,
                           num_workers=0, pin_memory=device.type == "cuda"),
    }
    weights = _class_weights(datasets["train"].labels).to(device)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    summaries = []
    label_dict = _label_name_map()

    for arch in architectures:
        model = HEADS[arch]().to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-3)
        scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
        best_score, best_state, stale = -1.0, None, 0
        history = []
        started = time.perf_counter()
        for epoch in range(1, epochs + 1):
            model.train()
            loss_total = selected_total = 0
            for tokens, labels, _, valid in loaders["train"]:
                tokens = tokens.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)
                valid = valid.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast("cuda", enabled=device.type == "cuda", dtype=torch.float16):
                    logits = model(tokens, valid)
                    loss = F.cross_entropy(
                        logits.flatten(0, 1), labels.flatten(), weight=weights,
                        ignore_index=-100,
                    )
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                count = int((labels >= 0).sum())
                loss_total += float(loss.detach()) * count
                selected_total += count
            y_valid, pred_valid = _collect_predictions(model, loaders["valid"], device)
            scores = score_predictions(y_valid, pred_valid)
            history.append({"epoch": epoch, "train_loss": loss_total / selected_total, **scores})
            print(f"{arch} epoch {epoch}: val biological macro-F1={scores['macro_f1_biological']:.4f}", flush=True)
            if scores["macro_f1_biological"] > best_score + 1e-6:
                best_score = scores["macro_f1_biological"]
                best_state = deepcopy(model.state_dict())
                stale = 0
            else:
                stale += 1
                if stale >= patience:
                    break
        train_seconds = time.perf_counter() - started
        model.load_state_dict(best_state)
        started_test = time.perf_counter()
        y_test, pred_test = _collect_predictions(model, loaders["test"], device)
        test_seconds = time.perf_counter() - started_test
        test_scores = score_predictions(y_test, pred_test)
        display = {
            "token_mlp": "Phikon-v2 token MLP",
            "spatial_cnn": "Phikon-v2 spatial CNN",
            "spatial_transformer": "Phikon-v2 2D transformer",
            "multiscale_pyramid": "Phikon-v2 multi-scale pyramid",
        }[arch]
        row = {
            "architecture": arch, "display_name": display,
            "parameters": sum(p.numel() for p in model.parameters()),
            "best_epoch": int(pd.DataFrame(history)["macro_f1_biological"].idxmax() + 1),
            "valid_macro_f1_biological": best_score,
            "train_seconds": train_seconds, "test_inference_seconds": test_seconds,
            "test_ms_per_patch": 1000 * test_seconds / len(y_test),
            **{f"test_{key}": value for key, value in test_scores.items()},
        }
        summaries.append(row)
        torch.save({"state_dict": model.state_dict(), "architecture": arch, "config": row}, output / f"{arch}.pt")
        pd.DataFrame(history).to_csv(output / f"history__{arch}.csv", index=False)
        np.savez_compressed(output / f"predictions__{arch}.npz", y_true=y_test, y_pred=pred_test)
        report = classification_report(
            y_test, pred_test, labels=list(range(N_CLASSES)),
            target_names=[label_dict[str(i)] for i in range(N_CLASSES)],
            zero_division=0, output_dict=True,
        )
        pd.DataFrame(report).T.to_csv(output / f"per_class__{arch}.csv")
        del model
        torch.cuda.empty_cache()

    summary = pd.DataFrame(summaries).sort_values("test_macro_f1_biological", ascending=False)
    summary.to_csv(output / "summary.csv", index=False)
    _plot_deep_results(summary, output)
    return summary
