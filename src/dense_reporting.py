"""Figures for the literature-aligned dense phenotyping experiments."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "dense_phenotyping"
FIGURES = ROOT / "figures" / "dense_phenotyping"

PUBLISHED = {
    "Phikon SimpleSeg": 0.242689,
    "Phikon UNetR": 0.279790,
    "UNI2 SimpleSeg": 0.303247,
    "Virchow2 SimpleSeg": 0.285711,
}


def _style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 160,
    })


def generate_dense_figures():
    FIGURES.mkdir(parents=True, exist_ok=True)
    _style()
    summary = pd.read_csv(RESULTS / "summary.csv")
    lookup = dict(zip(summary["architecture"], summary["test_macro_f1_biological"]))

    names = [
        "Local Phikon\nSimpleSeg", "Published Phikon\nSimpleSeg",
        "Local Phikon\nUNetR", "Published Phikon\nUNetR",
        "Published UNI2\nSimpleSeg", "Published Virchow2\nSimpleSeg",
    ]
    values = [
        lookup["phikon_v2__simple_seg"], PUBLISHED["Phikon SimpleSeg"],
        lookup["phikon_v2__unetr"], PUBLISHED["Phikon UNetR"],
        PUBLISHED["UNI2 SimpleSeg"], PUBLISHED["Virchow2 SimpleSeg"],
    ]
    colors = ["#2E75B6", "#9DC3E6", "#1F4E78", "#9DC3E6", "#70AD47", "#ED7D31"]
    fig, ax = plt.subplots(figsize=(8.2, 3.9))
    bars = ax.bar(np.arange(len(names)), values, color=colors, width=.72)
    ax.set_xticks(np.arange(len(names)), names)
    ax.set_ylabel("Test macro-F1 (14 biological classes)")
    ax.set_ylim(0, .34)
    ax.set_title("Instance-level reproduction approaches the official SimpleSeg baseline")
    ax.grid(axis="y", alpha=.22)
    for bar, value in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width()/2, value + .006, f"{value:.3f}",
                ha="center", va="bottom", fontweight="bold", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(FIGURES / "local_vs_published_macro_f1.png", bbox_inches="tight")
    plt.close(fig)

    simple = pd.read_csv(RESULTS / "per_class__phikon_v2__simple_seg.csv", index_col=0).iloc[:14]
    unetr = pd.read_csv(RESULTS / "per_class__phikon_v2__unetr.csv", index_col=0).iloc[:14]
    labels = list(simple.index)
    y = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(8.2, 5.9))
    ax.barh(y + .18, simple["f1-score"], height=.34, label="Phikon SimpleSeg", color="#5B9BD5")
    ax.barh(y - .18, unetr["f1-score"], height=.34, label="Phikon UNetR", color="#1F4E78")
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlim(0, .68)
    ax.set_xlabel("Test F1")
    ax.set_title("Dense models still fail on the two rarest immune classes")
    ax.grid(axis="x", alpha=.22)
    ax.legend(loc="lower center", bbox_to_anchor=(.5, -.17), ncol=2, frameon=False)
    for index, support in enumerate(simple["support"].astype(int)):
        ax.text(.67, index, f"n={support:,}", ha="right", va="center", fontsize=7, color="#666666")
    fig.tight_layout()
    fig.savefig(FIGURES / "dense_per_class_f1.png", bbox_inches="tight")
    plt.close(fig)

    for arch, label, color in (
        ("phikon_v2__simple_seg", "SimpleSeg", "#5B9BD5"),
        ("phikon_v2__unetr", "UNetR", "#1F4E78"),
    ):
        history = pd.read_csv(RESULTS / f"history__{arch}.csv")
        history = history[history["epoch"] > 0]
        plt.plot(history["epoch"], history["valid_macro_f1_biological"],
                 marker="o", linewidth=2, label=label, color=color)
    plt.xlabel("Epoch")
    plt.ylabel("Validation instance macro-F1")
    plt.title("Validation-only checkpoint selection")
    plt.grid(alpha=.22)
    plt.legend(frameon=False)
    plt.tight_layout()
    plt.savefig(FIGURES / "dense_validation_curves.png", bbox_inches="tight")
    plt.close()

    return [str(path) for path in sorted(FIGURES.glob("*.png"))]


if __name__ == "__main__":
    print("\n".join(generate_dense_figures()))

