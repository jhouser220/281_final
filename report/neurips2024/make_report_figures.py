"""Generate report-only figures from recorded experiment summaries.

This script never retrains or re-evaluates a model.  It reads the committed CSV
artifacts and creates a compact accuracy/efficiency figure for the LaTeX report.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / "generated"


LABELS = {
    "hog": "HOG",
    "color_lbp": "Color/H&E + LBP",
    "handcrafted_33": "Handcrafted",
    "handcrafted_context_66": "Handcrafted + context",
    "resnet18": "ResNet-18",
    "phikon_v2": "Phikon-v2",
}

COLORS = {
    "hog": "#7f7f7f",
    "color_lbp": "#d89000",
    "handcrafted_33": "#c45a00",
    "handcrafted_context_66": "#2a9d8f",
    "resnet18": "#457b9d",
    "phikon_v2": "#6a4c93",
}

MARKERS = {"logistic_regression": "o", "linear_svm": "s"}


def build() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(ROOT / "results" / "model_summary.csv")

    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.55), constrained_layout=True)
    panels = [
        ("train_seconds", "Classifier training time (s)"),
        ("test_ms_per_patch", "Classifier inference (ms / patch)"),
    ]

    for ax, (xcol, xlabel) in zip(axes, panels):
        for row in df.itertuples(index=False):
            ax.scatter(
                getattr(row, xcol),
                row.test_macro_f1_biological,
                s=52,
                marker=MARKERS[row.classifier],
                facecolor=COLORS[row.representation],
                edgecolor="white",
                linewidth=0.7,
                alpha=0.96,
                zorder=3,
            )
        ax.set_xscale("log")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Test biological macro-F1")
        ax.grid(True, which="both", color="#d9d9d9", linewidth=0.55, alpha=0.75)
        ax.set_axisbelow(True)
        ax.set_ylim(0.045, 0.255)

    annotations = {
        "phikon_v2": ("Phikon-v2 + LR\naccuracy choice", (7, 8)),
        "hog": ("HOG + LR\nefficiency choice", (8, -24)),
        "handcrafted_context_66": ("Context + LR", (6, 7)),
    }
    selected = df[df["classifier"].eq("logistic_regression")]
    for ax, (xcol, _) in zip(axes, panels):
        for row in selected.itertuples(index=False):
            if row.representation not in annotations:
                continue
            label, offset = annotations[row.representation]
            ax.annotate(
                label,
                (getattr(row, xcol), row.test_macro_f1_biological),
                xytext=offset,
                textcoords="offset points",
                fontsize=7.5,
                color="#222222",
                arrowprops={"arrowstyle": "-", "color": "#888888", "lw": 0.7},
            )

    handles = []
    for rep, label in LABELS.items():
        handles.append(
            plt.Line2D(
                [], [], marker="o", linestyle="", markersize=6,
                markerfacecolor=COLORS[rep], markeredgecolor="white", label=label
            )
        )
    handles.extend(
        [
            plt.Line2D([], [], marker="o", linestyle="", color="#333333", label="Logistic regression"),
            plt.Line2D([], [], marker="s", linestyle="", color="#333333", label="Linear SVM"),
        ]
    )
    fig.legend(
        handles=handles,
        loc="outside lower center",
        ncol=4,
        frameon=False,
        fontsize=7.5,
        columnspacing=1.2,
        handletextpad=0.4,
    )
    fig.suptitle("Accuracy-efficiency frontier for linear cell-phenotype probes", fontsize=11)
    fig.savefig(OUT / "accuracy_efficiency_pareto.pdf", bbox_inches="tight")
    fig.savefig(OUT / "accuracy_efficiency_pareto.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    build()

