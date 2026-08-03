"""End-to-end dataset preparation and rubric figures."""
from __future__ import annotations

import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from skimage.color import rgb2gray, rgb2hed
from skimage.feature import hog, local_binary_pattern

from .data import load_datasets
from .features import FEATURE_NAMES_CONTEXT, build_split
from .preprocessing import border_widths, macenko_normalize


def _encode_groups(values):
    names, codes = np.unique(values.astype(str), return_inverse=True)
    return names, codes.astype(np.int16)


def build_processed_dataset(output_path="data/processed/patch_dataset.npz"):
    """Generate the canonical 66-column table and row-aligned metadata."""
    datasets, label_dict, split_df = load_datasets()
    payload, timing, summary = {}, {}, {
        "tile_counts": {split: len(ds) for split, ds in datasets.items()},
        "n_classes_including_background": len(label_dict),
        "labels": label_dict,
        "split_is_grouped_by_sample_name": True,
    }
    for split in ("train", "valid", "test"):
        start = time.perf_counter()
        X, y, metadata = build_split(datasets[split], context=True, return_metadata=True)
        timing[f"{split}_feature_seconds"] = time.perf_counter() - start
        sample_names, sample_group = _encode_groups(metadata["sample_name"])
        payload.update({
            f"X_{split}": X,
            f"y_{split}": y,
            f"tile_index_{split}": metadata["tile_index"],
            f"patch_index_{split}": metadata["patch_index"],
            f"sample_group_{split}": sample_group,
            f"sample_names_{split}": sample_names,
        })
        counts = np.bincount(y, minlength=15)
        summary[f"{split}_patches"] = int(len(y))
        summary[f"{split}_class_counts"] = {
            str(i): {"name": label_dict[i], "count": int(counts[i])}
            for i in range(15)
        }
    payload["feature_names"] = np.asarray(FEATURE_NAMES_CONTEXT)
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, **payload)
    (output.parent / "label_dict.json").write_text(
        json.dumps({int(k): v for k, v in label_dict.items()}, indent=2), encoding="utf-8"
    )
    Path("results").mkdir(exist_ok=True)
    Path("results/feature_extraction_timing.json").write_text(json.dumps(timing, indent=2), encoding="utf-8")
    Path("results/dataset_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def _to_rgb(item):
    image = np.transpose(item["image"], (1, 2, 0)).astype(np.float32)
    if image.max() > 1:
        image /= image.max()
    return image


def plot_feature_examples(output="figures/feature_examples.png"):
    datasets, label_dict, _ = load_datasets()
    indices = [3169, 1157, 4071]
    row_labels = ["Diverse cell types", "Dendritic-cell example", "NK-cell example"]
    fig, axes = plt.subplots(3, 6, figsize=(20, 10))
    for row, (idx, row_label) in enumerate(zip(indices, row_labels)):
        item = datasets["train"][idx]
        raw = _to_rgb(item)
        normalized = macenko_normalize(raw)
        gray = rgb2gray(normalized)
        _, hog_image = hog(gray, orientations=9, pixels_per_cell=(16, 16),
                           cells_per_block=(1, 1), visualize=True)
        lbp = local_binary_pattern((gray * 255).astype(np.uint8), 8, 1, method="uniform")
        hematoxylin = rgb2hed(normalized)[:, :, 0]
        panels = [raw, normalized, item["semantic_mask"], hog_image, lbp, hematoxylin]
        cmaps = [None, None, "tab20", "gray", "magma", "gray"]
        titles = ["Original H&E", "Macenko normalized", "Semantic labels",
                  "HOG visualization", "Local binary pattern", "Hematoxylin channel"]
        for col, (panel, cmap, title) in enumerate(zip(panels, cmaps, titles)):
            axes[row, col].imshow(panel, cmap=cmap)
            axes[row, col].axis("off")
            if row == 0:
                axes[row, col].set_title(title, fontsize=11)
        axes[row, 0].set_ylabel(row_label, fontsize=11)
    fig.suptitle("Simple feature extraction on representative PhenoCell tiles", fontsize=16)
    fig.tight_layout()
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_dataset_variation(data_path="data/processed/patch_dataset.npz"):
    data = np.load(data_path, allow_pickle=True)
    label_dict = json.loads(Path("data/processed/label_dict.json").read_text())
    out = Path("figures")
    out.mkdir(exist_ok=True)
    labels = np.arange(15)
    names = [label_dict[str(i)] for i in labels]
    width = .25
    fig, ax = plt.subplots(figsize=(14, 7))
    for pos, split in enumerate(("train", "valid", "test")):
        counts = np.bincount(data[f"y_{split}"], minlength=15)
        ax.bar(labels + (pos - 1) * width, counts, width, label=split.title())
    ax.set_yscale("log")
    ax.set_xticks(labels, names, rotation=55, ha="right")
    ax.set_ylabel("Patch count (log scale)")
    ax.set_title("Extreme class imbalance across the grouped dataset splits")
    ax.legend()
    ax.grid(axis="y", alpha=.25)
    fig.tight_layout()
    fig.savefig(out / "class_distribution_by_split.png", dpi=180)
    plt.close(fig)

    rng = np.random.default_rng(281)
    y = data["y_train"]
    idx = np.concatenate([rng.choice(np.flatnonzero(y == c), size=min(800, np.sum(y == c)), replace=False)
                          for c in labels])
    selected_features = [0, 6, 12, 22, 31, 32]
    selected_names = [str(data["feature_names"][i]) for i in selected_features]
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    for ax, feature_idx, feature_name in zip(axes.ravel(), selected_features, selected_names):
        values = [data["X_train"][idx[y[idx] == c], feature_idx] for c in labels]
        ax.boxplot(values, showfliers=False)
        ax.set_title(feature_name)
        ax.set_xticks(labels + 1, [str(i) for i in labels])
        ax.set_xlabel("Cell-type label")
        ax.grid(axis="y", alpha=.2)
    fig.suptitle("Within- and between-class variation in representative handcrafted features")
    fig.tight_layout()
    fig.savefig(out / "feature_variation_by_class.png", dpi=180)
    plt.close(fig)


def plot_padding_variation(output="figures/padding_variation.png"):
    datasets, _, _ = load_datasets()
    widths = np.asarray([border_widths(item["image"]) for item in datasets["train"]])
    maximum = widths.max(axis=1)
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.hist(maximum, bins=30, color="#C0504D", edgecolor="white")
    ax.set_xlabel("Maximum padding width on any side (pixels)")
    ax.set_ylabel("Training tiles")
    ax.set_title("Variation in padding introduced by fixed-size tiling")
    ax.grid(axis="y", alpha=.25)
    fig.tight_layout()
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180)
    plt.close(fig)
