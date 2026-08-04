"""Consolidate and visualize executed pathology-model experiments."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score


def _labels():
    return json.loads(Path("data/processed/label_dict.json").read_text(encoding="utf-8"))


def build_deep_model_summary(
    classical_path="results/model_summary.csv",
    spatial_dir="results/phikon_spatial",
    output_path="results/deep_model_summary.csv",
):
    classical = pd.read_csv(classical_path)
    rows = []
    for _, row in classical[classical["representation"].isin(["resnet18", "phikon_v2"])].iterrows():
        rows.append({
            "architecture": f"{row['representation']}__{row['classifier']}",
            "display_name": f"{row['feature_display']} + {row['classifier'].replace('_', ' ')}",
            "training_regime": "linear probe",
            "parameters": np.nan,
            "best_epoch": np.nan,
            "valid_macro_f1_biological": row["valid_macro_f1_biological"],
            "test_accuracy": row["test_accuracy"],
            "test_macro_f1_biological": row["test_macro_f1_biological"],
            "test_weighted_f1": row["test_weighted_f1"],
            "train_seconds": row["train_seconds"],
            "test_inference_seconds": row["test_inference_seconds"],
            "test_ms_per_patch": row["test_ms_per_patch"],
        })

    frozen = pd.read_csv(Path(spatial_dir) / "summary.csv")
    for _, row in frozen.iterrows():
        rows.append({
            "architecture": row["architecture"],
            "display_name": row["display_name"],
            "training_regime": "frozen Phikon-v2",
            "parameters": row["parameters"],
            "best_epoch": row["best_epoch"],
            "valid_macro_f1_biological": row["valid_macro_f1_biological"],
            "test_accuracy": row["test_accuracy"],
            "test_macro_f1_biological": row["test_macro_f1_biological"],
            "test_weighted_f1": row["test_weighted_f1"],
            "train_seconds": row["train_seconds"],
            "test_inference_seconds": row["test_inference_seconds"],
            "test_ms_per_patch": row["test_ms_per_patch"],
        })

    for path in sorted(Path(spatial_dir).glob("summary__phikon_last*.json")):
        row = json.loads(path.read_text(encoding="utf-8"))
        rows.append({
            "architecture": row["architecture"],
            "display_name": row["display_name"],
            "training_regime": "last-block fine-tune",
            "parameters": row["trainable_parameters"],
            "best_epoch": row["best_epoch"],
            "valid_macro_f1_biological": row["valid_macro_f1_biological"],
            "test_accuracy": row["test_accuracy"],
            "test_macro_f1_biological": row["test_macro_f1_biological"],
            "test_weighted_f1": row["test_weighted_f1"],
            "train_seconds": row["train_seconds"],
            "test_inference_seconds": row["test_inference_seconds"],
            "test_ms_per_patch": row["test_ms_per_patch"],
        })
    summary = pd.DataFrame(rows).sort_values("test_macro_f1_biological", ascending=False)
    summary.to_csv(output_path, index=False)
    return summary


def create_deep_figures(
    summary_path="results/deep_model_summary.csv",
    spatial_dir="results/phikon_spatial",
    output_dir="figures/deep_models",
):
    summary = pd.read_csv(summary_path)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    colors = {
        "linear probe": "#7F8C8D",
        "frozen Phikon-v2": "#2E75B6",
        "last-block fine-tune": "#C0504D",
    }
    ordered = summary.sort_values("test_macro_f1_biological")
    fig, ax = plt.subplots(figsize=(11, 7))
    ax.barh(
        ordered["display_name"], ordered["test_macro_f1_biological"],
        color=[colors[value] for value in ordered["training_regime"]],
    )
    ax.set_xlabel("Test biological macro-F1 (14 cell types)")
    ax.set_title("Deep architecture and training-regime comparison")
    ax.grid(axis="x", alpha=.25)
    for y, value in enumerate(ordered["test_macro_f1_biological"]):
        ax.text(value + .003, y, f"{value:.3f}", va="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "deep_model_comparison.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    frozen_histories = []
    for path in sorted(Path(spatial_dir).glob("history__*.csv")):
        if "phikon_last" in path.name:
            continue
        history = pd.read_csv(path)
        history["architecture"] = path.stem.replace("history__", "")
        frozen_histories.append(history)
    fig, ax = plt.subplots(figsize=(9, 5.5))
    for history in frozen_histories:
        ax.plot(
            history["epoch"], history["macro_f1_biological"], marker="o",
            markersize=3, label=history["architecture"].iloc[0].replace("_", " "),
        )
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation biological macro-F1")
    ax.set_title("Frozen Phikon head selection uses validation only")
    ax.grid(alpha=.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "validation_curves.png", dpi=180)
    plt.close(fig)

    best = summary[summary["architecture"].isin([
        "token_mlp", "spatial_cnn", "spatial_transformer", "multiscale_pyramid"
    ])].iloc[0]
    prediction_path = Path(spatial_dir) / f"predictions__{best['architecture']}.npz"
    predictions = np.load(prediction_path)
    y_true, y_pred = predictions["y_true"], predictions["y_pred"]
    labels = _labels()
    names = [labels[str(index)] for index in range(15)]
    values = f1_score(y_true, y_pred, labels=list(range(15)), average=None, zero_division=0)
    order = np.argsort(values)
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.barh(np.asarray(names)[order], values[order], color="#2E75B6")
    ax.set_xlim(0, 1)
    ax.set_xlabel("F1 score")
    ax.set_title(f"Per-class test F1: {best['display_name']}")
    ax.grid(axis="x", alpha=.25)
    fig.tight_layout()
    fig.savefig(out / "best_per_class_f1.png", dpi=180)
    plt.close(fig)

    matrix = confusion_matrix(y_true, y_pred, labels=list(range(15))).astype(float)
    matrix /= np.maximum(matrix.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(11, 9))
    image = ax.imshow(matrix, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(15), range(15))
    ax.set_yticks(range(15), names)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True cell type")
    ax.set_title(f"Row-normalized confusion matrix: {best['display_name']}")
    fig.colorbar(image, ax=ax, fraction=.046, pad=.04)
    # Keep full class names visible after the PNG is scaled into the report.
    fig.subplots_adjust(left=.28, right=.89, bottom=.09, top=.91)
    fig.savefig(out / "best_confusion_matrix.png", dpi=180)
    plt.close(fig)
    return best.to_dict()


if __name__ == "__main__":
    print(build_deep_model_summary().to_string(index=False))
    print(create_deep_figures())
