"""Pretrained feature extractors aligned to the 14 x 14 patch grid."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .data import load_datasets
from .preprocessing import PATCH, macenko_normalize

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
SIDE = 224 // PATCH
WINDOW = 48


def device_for_inference():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _normalized_image(item):
    image = np.transpose(item["image"], (1, 2, 0)).astype(np.float32)
    if image.max() > 1:
        image /= image.max()
    return macenko_normalize(image)


def _window_from_image(image, patch_index, window=WINDOW):
    row, col = divmod(int(patch_index), SIDE)
    pad = window // 2
    padded = np.pad(image, ((pad, pad), (pad, pad), (0, 0)), mode="reflect")
    cy, cx = row * PATCH + PATCH // 2, col * PATCH + PATCH // 2
    return padded[cy:cy + window, cx:cx + window].transpose(2, 0, 1)


def _extract_resnet_split(dataset, tile_indices, patch_indices, device,
                          batch_size=256):
    from torchvision.models import ResNet18_Weights, resnet18

    model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    model.fc = torch.nn.Identity()
    model.eval().to(device)
    order = np.argsort(tile_indices, kind="stable")
    output = np.empty((len(order), 512), dtype=np.float32)
    batch, positions = [], []
    cached_tile = cached_image = None

    def flush():
        if not batch:
            return
        x = torch.from_numpy(np.asarray(batch, np.float32)).to(device)
        x = F.interpolate(x, size=224, mode="bilinear", align_corners=False)
        x = (x - IMAGENET_MEAN.to(device)) / IMAGENET_STD.to(device)
        with torch.inference_mode():
            z = model(x).cpu().numpy()
        output[np.asarray(positions)] = z
        batch.clear()
        positions.clear()

    for sorted_pos, source_pos in enumerate(order):
        tile = int(tile_indices[source_pos])
        if tile != cached_tile:
            cached_tile = tile
            cached_image = _normalized_image(dataset[tile])
        batch.append(_window_from_image(cached_image, patch_indices[source_pos]))
        positions.append(source_pos)
        if len(batch) >= batch_size:
            flush()
    flush()
    return output


def extract_resnet18_embeddings(data_path="data/processed/patch_dataset.npz",
                                subset_path="data/processed/rubric_subset.npz",
                                output_path="data/processed/resnet18_embeddings.npz",
                                batch_size=256):
    data = np.load(data_path, allow_pickle=True)
    subset = np.load(subset_path)
    datasets, _, _ = load_datasets()
    device = device_for_inference()
    payload, timings = {}, {"encoder": "resnet18", "device": str(device)}
    for split in ("train", "valid", "test"):
        rows = subset[f"idx_{split}"]
        start = time.perf_counter()
        payload[f"X_{split}"] = _extract_resnet_split(
            datasets[split], data[f"tile_index_{split}"][rows],
            data[f"patch_index_{split}"][rows], device, batch_size,
        )
        timings[f"{split}_seconds"] = time.perf_counter() - start
        payload[f"y_{split}"] = data[f"y_{split}"][rows]
        payload[f"row_index_{split}"] = rows
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_path, **payload)
    Path("results").mkdir(exist_ok=True)
    Path("results/resnet18_extraction_timing.json").write_text(
        json.dumps(timings, indent=2), encoding="utf-8"
    )
    return timings


def _extract_phikon_split(dataset, tile_indices, patch_indices, device,
                          batch_size=4):
    """Extract one contextualized ViT token per selected 16 x 16 patch."""
    from transformers import AutoImageProcessor, AutoModel

    processor = AutoImageProcessor.from_pretrained("owkin/phikon-v2")
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    model = AutoModel.from_pretrained("owkin/phikon-v2", torch_dtype=dtype)
    model.eval().to(device)
    output = np.empty((len(tile_indices), 1024), dtype=np.float32)
    unique_tiles = np.unique(tile_indices)

    for start in range(0, len(unique_tiles), batch_size):
        tile_batch = unique_tiles[start:start + batch_size]
        images = [_normalized_image(dataset[int(t)]) for t in tile_batch]
        inputs = processor(images=images, return_tensors="pt", do_rescale=False)
        inputs = {k: v.to(device) for k, v in inputs.items()}
        with torch.inference_mode(), torch.autocast(device_type=device.type,
                                                     enabled=device.type == "cuda"):
            tokens = model(**inputs).last_hidden_state[:, 1:, :]
        if tokens.shape[1] != SIDE * SIDE:
            raise ValueError(f"Expected 196 patch tokens, received {tokens.shape[1]}")
        tokens = tokens.float().cpu().numpy()
        for batch_pos, tile in enumerate(tile_batch):
            destinations = np.flatnonzero(tile_indices == tile)
            output[destinations] = tokens[batch_pos, patch_indices[destinations].astype(int)]
    return output


def extract_phikon_v2_embeddings(data_path="data/processed/patch_dataset.npz",
                                 subset_path="data/processed/rubric_subset.npz",
                                 output_path="data/processed/phikon_v2_embeddings.npz",
                                 batch_size=4):
    data = np.load(data_path, allow_pickle=True)
    subset = np.load(subset_path)
    datasets, _, _ = load_datasets()
    device = device_for_inference()
    payload, timings = {}, {"encoder": "phikon_v2", "device": str(device)}
    for split in ("train", "valid", "test"):
        rows = subset[f"idx_{split}"]
        start = time.perf_counter()
        payload[f"X_{split}"] = _extract_phikon_split(
            datasets[split], data[f"tile_index_{split}"][rows],
            data[f"patch_index_{split}"][rows], device, batch_size,
        )
        timings[f"{split}_seconds"] = time.perf_counter() - start
        payload[f"y_{split}"] = data[f"y_{split}"][rows]
        payload[f"row_index_{split}"] = rows
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_path, **payload)
    Path("results").mkdir(exist_ok=True)
    Path("results/phikon_v2_extraction_timing.json").write_text(
        json.dumps(timings, indent=2), encoding="utf-8"
    )
    return timings
