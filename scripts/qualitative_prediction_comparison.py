"""Create a qualitative patch-prediction comparison from saved project models.

The figure contrasts the weakest reported patch baseline with the strongest
linear probe and strongest spatial patch head on the same held-out tile.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import load_datasets
from src.embeddings import _normalized_image
from src.phikon_spatial import MultiScalePyramidHead


DATA = ROOT / "data" / "processed"
GRID = DATA / "phikon_grids"
RESULTS = ROOT / "results"
OUTPUT = ROOT / "report" / "neurips2024" / "generated"

LABELS = {
    0: "Background",
    1: "B cells",
    2: "Macrophages/Monocytes",
    3: "Adipocytes",
    4: "Dendritic cells",
    5: "T cells",
    6: "Granulocytes",
    7: "NK cells",
    8: "Nerves",
    9: "Plasma cells",
    10: "Smooth muscle",
    11: "Stroma",
    12: "Tumor cells",
    13: "Vasculature/Lymphatics",
    14: "Other cells",
}

COLORS = [
    "#2C7FB8", "#E76F51", "#7F7F7F", "#E9C46A", "#8E5EA2",
    "#16A6B6", "#F28E2B", "#A6D854", "#5AB4AC", "#8DA0CB",
    "#A65628", "#F4A3A8", "#8BC34A", "#80B1D3", "#CAB2D6",
]


def predict_hog_full(patch_data: np.lib.npyio.NpzFile) -> np.ndarray:
    model = joblib.load(ROOT / "models" / "hog__logistic_regression.joblib")
    features = patch_data["X_test"][:, 22:31]
    return model.predict(features).astype(np.int16)


def predict_phikon_linear(tokens: np.ndarray, valid: np.ndarray) -> np.ndarray:
    model = joblib.load(ROOT / "models" / "phikon_v2__logistic_regression.joblib")
    output = np.full(valid.shape, -1, dtype=np.int16)
    flat_tokens = tokens.reshape(-1, tokens.shape[-1])
    flat_output = output.reshape(-1)
    indices = np.flatnonzero(valid.reshape(-1))
    for start in range(0, len(indices), 4096):
        batch_indices = indices[start:start + 4096]
        batch = np.asarray(flat_tokens[batch_indices], dtype=np.float32)
        flat_output[batch_indices] = model.predict(batch).astype(np.int16)
    return output


def predict_pyramid(tokens: np.ndarray, valid: np.ndarray) -> np.ndarray:
    checkpoint = torch.load(
        RESULTS / "phikon_spatial" / "multiscale_pyramid.pt",
        map_location="cpu",
        weights_only=False,
    )
    model = MultiScalePyramidHead()
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    output = np.full(valid.shape, -1, dtype=np.int16)
    with torch.inference_mode():
        for start in range(0, len(tokens), 32):
            end = min(start + 32, len(tokens))
            batch_tokens = torch.from_numpy(
                np.array(tokens[start:end], dtype=np.float32, copy=True)
            )
            batch_valid = torch.from_numpy(
                np.array(valid[start:end], dtype=bool, copy=True)
            )
            logits = model(batch_tokens, batch_valid)
            prediction = logits.argmax(-1).cpu().numpy().astype(np.int16)
            prediction[~np.asarray(valid[start:end])] = -1
            output[start:end] = prediction
    return output


def full_patch_grids(
    patch_data: np.lib.npyio.NpzFile, predictions: np.ndarray, n_tiles: int
) -> tuple[np.ndarray, np.ndarray]:
    truth = np.full((n_tiles, 196), -1, dtype=np.int16)
    pred = np.full((n_tiles, 196), -1, dtype=np.int16)
    tile = patch_data["tile_index_test"]
    patch = patch_data["patch_index_test"]
    truth[tile, patch] = patch_data["y_test"].astype(np.int16)
    pred[tile, patch] = predictions
    return truth, pred


def biological_accuracy(truth: np.ndarray, prediction: np.ndarray) -> tuple[int, int]:
    mask = truth > 0
    return int((truth[mask] == prediction[mask]).sum()), int(mask.sum())


def choose_representative_tile(
    tile_ids: np.ndarray,
    truth: np.ndarray,
    hog: np.ndarray,
    linear: np.ndarray,
    pyramid: np.ndarray,
) -> tuple[int, list[dict[str, float]]]:
    candidates = []
    for position, tile_id in enumerate(tile_ids):
        y = truth[tile_id]
        biological = y > 0
        class_count = len(np.unique(y[biological]))
        n_biological = int(biological.sum())
        if n_biological < 20 or class_count < 3:
            continue
        hog_acc = float((hog[tile_id][biological] == y[biological]).mean())
        linear_acc = float((linear[position][biological] == y[biological]).mean())
        pyramid_acc = float((pyramid[position][biological] == y[biological]).mean())
        if pyramid_acc <= hog_acc or linear_acc < hog_acc:
            continue
        candidates.append({
            "position": position,
            "tile_id": int(tile_id),
            "n_biological": n_biological,
            "class_count": class_count,
            "hog_accuracy": hog_acc,
            "linear_accuracy": linear_acc,
            "pyramid_accuracy": pyramid_acc,
            "improvement": pyramid_acc - hog_acc,
        })
    if not candidates:
        raise RuntimeError("No tile satisfied the prespecified qualitative criteria")
    median_improvement = float(np.median([row["improvement"] for row in candidates]))
    selected = min(candidates, key=lambda row: abs(row["improvement"] - median_improvement))
    return int(selected["position"]), candidates


def draw_mask(ax, grid: np.ndarray, cmap: ListedColormap, title: str) -> None:
    masked = np.ma.masked_where(grid.reshape(14, 14) < 0, grid.reshape(14, 14))
    ax.set_facecolor("white")
    ax.imshow(masked, cmap=cmap, vmin=-0.5, vmax=14.5, interpolation="nearest")
    ax.set_title(title, fontsize=10, fontweight="bold", pad=8)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_color("#444444")
        spine.set_linewidth(0.8)


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    patch_data = np.load(DATA / "patch_dataset.npz", allow_pickle=True)
    tile_ids = np.load(GRID / "tile_ids_test.npy")
    tokens = np.load(GRID / "tokens_test.npy", mmap_mode="r")
    valid = np.load(GRID / "valid_grid_test.npy", mmap_mode="r")

    hog_predictions = predict_hog_full(patch_data)
    n_test_tiles = int(patch_data["tile_index_test"].max()) + 1
    truth, hog_grid = full_patch_grids(patch_data, hog_predictions, n_test_tiles)
    linear_grid = predict_phikon_linear(tokens, valid)
    pyramid_grid = predict_pyramid(tokens, valid)

    selected_position, candidates = choose_representative_tile(
        tile_ids, truth, hog_grid, linear_grid, pyramid_grid
    )
    tile_id = int(tile_ids[selected_position])
    datasets, _, _ = load_datasets()
    item = datasets["test"][tile_id]
    image = _normalized_image(item)

    selected_truth = truth[tile_id]
    selected_hog = hog_grid[tile_id]
    selected_linear = linear_grid[selected_position]
    selected_pyramid = pyramid_grid[selected_position]
    hog_correct, n_bio = biological_accuracy(selected_truth, selected_hog)
    linear_correct, _ = biological_accuracy(selected_truth, selected_linear)
    pyramid_correct, _ = biological_accuracy(selected_truth, selected_pyramid)

    present = sorted(set(
        np.concatenate([
            selected_truth[selected_truth >= 0],
            selected_hog[selected_hog >= 0],
            selected_linear[selected_linear >= 0],
            selected_pyramid[selected_pyramid >= 0],
        ]).tolist()
    ))
    cmap = ListedColormap(COLORS)
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 8.2), constrained_layout=True)

    axes[0, 0].imshow(np.clip(image, 0, 1))
    axes[0, 0].set_title("Macenko-normalized H&E input", fontsize=10, fontweight="bold", pad=8)
    axes[0, 0].set_xticks([])
    axes[0, 0].set_yticks([])
    for spine in axes[0, 0].spines.values():
        spine.set_color("#444444")
        spine.set_linewidth(0.8)

    class_count = len(np.unique(selected_truth[selected_truth > 0]))
    draw_mask(
        axes[0, 1], selected_truth, cmap,
        f"Patch-majority ground truth\n{n_bio} biological patches; {class_count} phenotypes",
    )

    axes[0, 2].axis("off")
    handles = [Patch(facecolor=COLORS[label], edgecolor="none", label=LABELS[label]) for label in present]
    handles.append(Patch(facecolor="white", edgecolor="#777777", label="Padding / invalid patch"))
    axes[0, 2].legend(
        handles=handles, loc="center left", frameon=False, fontsize=9,
        title="Classes visible in this comparison", title_fontsize=10,
        ncol=1,
    )

    draw_mask(
        axes[1, 0], selected_hog, cmap,
        f"HOG + logistic regression (baseline)\n{hog_correct}/{n_bio} biological patches correct; test F1 = 0.058",
    )
    draw_mask(
        axes[1, 1], selected_linear, cmap,
        f"Phikon-v2 + logistic regression\n{linear_correct}/{n_bio} biological patches correct; test F1 = 0.241",
    )
    draw_mask(
        axes[1, 2], selected_pyramid, cmap,
        f"Phikon-v2 multi-scale pyramid (best)\n{pyramid_correct}/{n_bio} biological patches correct; test F1 = 0.249",
    )

    fig.suptitle(
        "What the patch models predict on the same held-out H&E tile",
        fontsize=15,
        fontweight="bold",
    )
    png_path = OUTPUT / "qualitative_prediction_comparison.png"
    pdf_path = OUTPUT / "qualitative_prediction_comparison.pdf"
    fig.savefig(png_path, dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(pdf_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    selected = next(row for row in candidates if row["position"] == selected_position)
    metadata = {
        **selected,
        "tile_name": item.get("tile_name", str(tile_id)),
        "sample_name": item.get("sample_name", ""),
        "candidate_count": len(candidates),
        "selection_rule": (
            "At least 20 biological patches and three biological classes; both Phikon models "
            "must match or exceed HOG; select the tile nearest the median positive pyramid-over-HOG improvement."
        ),
        "outputs": [str(png_path), str(pdf_path)],
    }
    (OUTPUT / "qualitative_prediction_comparison.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
