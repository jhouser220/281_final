"""Partial Phikon-v2 fine-tuning on PhenoCell spatial label grids."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import classification_report
from torch import nn
from torch.utils.data import DataLoader, Dataset

from .data import load_datasets
from .embeddings import _normalized_image
from .phikon_spatial import (
    HEADS, N_CLASSES, TOKENS_PER_TILE, _class_weights, _label_name_map,
)
from .rubric import score_predictions


class RawTileGridDataset(Dataset):
    def __init__(self, grid_dir, split, processor, source_dataset=None):
        datasets = None
        if source_dataset is None:
            datasets, _, _ = load_datasets()
        root = Path(grid_dir)
        self.dataset = source_dataset if source_dataset is not None else datasets[split]
        self.tile_ids = np.load(root / f"tile_ids_{split}.npy")
        self.labels = np.load(root / f"y_grid_{split}.npy", mmap_mode="r")
        self.rows = np.load(root / f"row_grid_{split}.npy", mmap_mode="r")
        self.valid = np.load(root / f"valid_grid_{split}.npy", mmap_mode="r")
        self.processor = processor
        pixel_path = root / f"pixels_{split}.npy"
        self.pixels = np.load(pixel_path, mmap_mode="r") if pixel_path.exists() else None

    def __len__(self):
        return len(self.tile_ids)

    def __getitem__(self, index):
        if self.pixels is not None:
            pixels = torch.from_numpy(np.array(self.pixels[index], dtype=np.float32, copy=True))
        else:
            image = _normalized_image(self.dataset[int(self.tile_ids[index])])
            pixels = self.processor(
                images=image, return_tensors="pt", do_rescale=False
            )["pixel_values"][0]
        return (
            pixels,
            torch.from_numpy(np.array(self.labels[index], dtype=np.int64, copy=True)),
            torch.from_numpy(np.array(self.rows[index], dtype=np.int64, copy=True)),
            torch.from_numpy(np.array(self.valid[index], dtype=bool, copy=True)),
        )


class FineTunedPhikon(nn.Module):
    def __init__(self, encoder, head):
        super().__init__()
        self.encoder = encoder
        self.head = head

    def forward(self, pixels, valid):
        tokens = self.encoder(pixel_values=pixels).last_hidden_state[:, 1:, :]
        if tokens.shape[1] != TOKENS_PER_TILE:
            raise ValueError(f"Expected {TOKENS_PER_TILE} tokens, got {tokens.shape[1]}")
        return self.head(tokens, valid)


def _unfreeze_last_blocks(encoder, count):
    for parameter in encoder.parameters():
        parameter.requires_grad = False
    layers = getattr(getattr(encoder, "encoder", None), "layer", None)
    if layers is None:
        layers = getattr(encoder, "blocks", None)
    if layers is None:
        raise AttributeError("Could not locate Phikon transformer blocks")
    for block in layers[-count:]:
        for parameter in block.parameters():
            parameter.requires_grad = True
    final_norm = getattr(encoder, "layernorm", None)
    if final_norm is not None:
        for parameter in final_norm.parameters():
            parameter.requires_grad = True


def _collect(model, loader, device):
    model.eval()
    total = sum(int((row >= 0).sum()) for row in loader.dataset.rows)
    truth, pred = np.empty(total, np.int64), np.empty(total, np.int64)
    with torch.inference_mode():
        for pixels, labels, rows, valid in loader:
            pixels = pixels.to(device, non_blocking=True)
            valid_device = valid.to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.float16):
                logits = model(pixels, valid_device)
            chosen = rows >= 0
            destinations = rows[chosen].numpy()
            truth[destinations] = labels[chosen].numpy()
            pred[destinations] = logits.argmax(-1).cpu()[chosen].numpy()
    return truth, pred


def finetune_phikon_last_block(
    head_name="multiscale_pyramid",
    grid_dir="data/processed/phikon_grids",
    checkpoint_dir="results/phikon_spatial",
    output_dir="results/phikon_spatial",
    epochs=5,
    patience=2,
    batch_size=2,
    accumulation_steps=8,
    encoder_lr=1e-5,
    head_lr=2e-4,
    unfrozen_blocks=1,
    seed=281,
):
    """Unfreeze the final encoder block after initializing a frozen-token head."""
    from transformers import AutoImageProcessor, AutoModel

    if head_name not in HEADS:
        raise ValueError(f"Unknown head: {head_name}")
    if not torch.cuda.is_available():
        raise RuntimeError("Partial Phikon fine-tuning requires CUDA")
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda")
    processor = AutoImageProcessor.from_pretrained("owkin/phikon-v2")
    encoder = AutoModel.from_pretrained(
        "owkin/phikon-v2", torch_dtype=torch.float32, low_cpu_mem_usage=True
    )
    if hasattr(encoder, "gradient_checkpointing_enable"):
        encoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    _unfreeze_last_blocks(encoder, unfrozen_blocks)
    head = HEADS[head_name]()
    frozen = torch.load(
        Path(checkpoint_dir) / f"{head_name}.pt", map_location="cpu", weights_only=True
    )
    head.load_state_dict(frozen["state_dict"])
    model = FineTunedPhikon(encoder, head).to(device)

    source_datasets, _, _ = load_datasets()
    datasets = {
        split: RawTileGridDataset(grid_dir, split, processor, source_datasets[split])
        for split in ("train", "valid", "test")
    }
    loaders = {
        "train": DataLoader(datasets["train"], batch_size=batch_size, shuffle=True,
                            num_workers=0, pin_memory=True),
        "valid": DataLoader(datasets["valid"], batch_size=batch_size * 2, shuffle=False,
                            num_workers=0, pin_memory=True),
        "test": DataLoader(datasets["test"], batch_size=batch_size * 2, shuffle=False,
                           num_workers=0, pin_memory=True),
    }
    weights = _class_weights(datasets["train"].labels).to(device)
    encoder_parameters = [p for p in encoder.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW([
        {"params": encoder_parameters, "lr": encoder_lr},
        {"params": head.parameters(), "lr": head_lr},
    ], weight_decay=1e-3)
    scaler = torch.amp.GradScaler("cuda")
    trainable_names = {name for name, p in model.named_parameters() if p.requires_grad}
    best_score, best_state, stale = -1.0, None, 0
    history = []
    started = time.perf_counter()

    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss_total = selected_total = 0
        for step, (pixels, labels, _, valid) in enumerate(loaders["train"], 1):
            pixels = pixels.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            valid = valid.to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.float16):
                logits = model(pixels, valid)
                raw_loss = F.cross_entropy(
                    logits.flatten(0, 1), labels.flatten(),
                    weight=weights, ignore_index=-100,
                )
                loss = raw_loss / accumulation_steps
            scaler.scale(loss).backward()
            if step % accumulation_steps == 0 or step == len(loaders["train"]):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad], 1.0
                )
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
            count = int((labels >= 0).sum())
            loss_total += float(raw_loss.detach()) * count
            selected_total += count
            if step % 500 == 0:
                print(f"{head_name} fine-tune epoch {epoch}: {step}/{len(loaders['train'])}", flush=True)

        y_valid, pred_valid = _collect(model, loaders["valid"], device)
        scores = score_predictions(y_valid, pred_valid)
        history.append({"epoch": epoch, "train_loss": loss_total / selected_total, **scores})
        print(
            f"{head_name} fine-tune epoch {epoch}: "
            f"val biological macro-F1={scores['macro_f1_biological']:.4f}", flush=True
        )
        if scores["macro_f1_biological"] > best_score + 1e-6:
            best_score = scores["macro_f1_biological"]
            best_state = {
                name: value.detach().cpu().clone()
                for name, value in model.state_dict().items()
                if name in trainable_names
            }
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                break

    model.load_state_dict(best_state, strict=False)
    test_started = time.perf_counter()
    y_test, pred_test = _collect(model, loaders["test"], device)
    test_seconds = time.perf_counter() - test_started
    test_scores = score_predictions(y_test, pred_test)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    stem = f"phikon_last{unfrozen_blocks}_{head_name}"
    row = {
        "architecture": stem,
        "display_name": f"Phikon-v2 last-block fine-tune + {head_name.replace('_', ' ')}",
        "unfrozen_blocks": unfrozen_blocks,
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "best_epoch": int(pd.DataFrame(history)["macro_f1_biological"].idxmax() + 1),
        "valid_macro_f1_biological": best_score,
        "train_seconds": time.perf_counter() - started,
        "test_inference_seconds": test_seconds,
        "test_ms_per_patch": 1000 * test_seconds / len(y_test),
        **{f"test_{key}": value for key, value in test_scores.items()},
    }
    torch.save({"trainable_state_dict": best_state, "config": row}, output / f"{stem}.pt")
    pd.DataFrame(history).to_csv(output / f"history__{stem}.csv", index=False)
    np.savez_compressed(output / f"predictions__{stem}.npz", y_true=y_test, y_pred=pred_test)
    label_dict = _label_name_map()
    report = classification_report(
        y_test, pred_test, labels=list(range(N_CLASSES)),
        target_names=[label_dict[str(i)] for i in range(N_CLASSES)],
        zero_division=0, output_dict=True,
    )
    pd.DataFrame(report).T.to_csv(output / f"per_class__{stem}.csv")
    (output / f"summary__{stem}.json").write_text(json.dumps(row, indent=2), encoding="utf-8")
    return row
