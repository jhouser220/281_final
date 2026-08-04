"""Cache model-ready normalized Phikon inputs for repeated fine-tuning epochs."""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from .data import load_datasets
from .embeddings import _normalized_image

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")


def cache_phikon_pixel_values(
    grid_dir="data/processed/phikon_grids", batch_size=32
):
    """Write float16 processor outputs once so fine-tuning is GPU-bound."""
    from transformers import AutoImageProcessor

    root = Path(grid_dir)
    processor = AutoImageProcessor.from_pretrained("owkin/phikon-v2")
    datasets, _, _ = load_datasets()
    outputs = {}
    for split in ("train", "valid", "test"):
        tile_ids = np.load(root / f"tile_ids_{split}.npy")
        path = root / f"pixels_{split}.npy"
        pixels = np.lib.format.open_memmap(
            path, mode="w+", dtype=np.float16,
            shape=(len(tile_ids), 3, 224, 224),
        )
        for start in range(0, len(tile_ids), batch_size):
            batch_ids = tile_ids[start:start + batch_size]
            images = [_normalized_image(datasets[split][int(tile)]) for tile in batch_ids]
            processed = processor(
                images=images, return_tensors="np", do_rescale=False
            )["pixel_values"]
            pixels[start:start + len(batch_ids)] = processed.astype(np.float16)
            if start == 0 or (start // batch_size) % 25 == 0:
                print(f"{split}: cached {min(start + batch_size, len(tile_ids))}/{len(tile_ids)}", flush=True)
        pixels.flush()
        outputs[split] = str(path)
    return outputs
