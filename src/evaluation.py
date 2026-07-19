"""Evaluation helpers: metrics and standard plots for the model notebook."""
import numpy as np
from sklearn.inspection import permutation_importance
from sklearn.metrics import (classification_report, confusion_matrix,
                             f1_score)


def summarize(y_true, y_pred, label_dict, split_name=""):
    """Print a classification report and return {macro_f1, weighted_f1}."""
    present = sorted(set(y_true.tolist()) | set(y_pred.tolist()))
    names = [f"{k}:{label_dict[k]}" for k in present]
    macro = f1_score(y_true, y_pred, average="macro")
    weighted = f1_score(y_true, y_pred, average="weighted")
    print(f"== {split_name} ==")
    print("Macro-F1   :", round(macro, 4))
    print("Weighted-F1:", round(weighted, 4))
    print(classification_report(y_true, y_pred, labels=present,
                                target_names=names, zero_division=0))
    return {"macro_f1": macro, "weighted_f1": weighted}


def plot_confusion_matrix(ax, y_true, y_pred, label_dict, title="Confusion matrix"):
    present = sorted(set(y_true.tolist()) | set(y_pred.tolist()))
    cm = confusion_matrix(y_true, y_pred, labels=present).astype(float)
    cm_norm = cm / cm.sum(axis=1, keepdims=True).clip(min=1)
    im = ax.imshow(cm_norm, cmap="viridis", vmin=0, vmax=1)
    ax.set_xticks(range(len(present)))
    ax.set_xticklabels(present)
    ax.set_yticks(range(len(present)))
    ax.set_yticklabels([label_dict[k] for k in present])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True cell type")
    ax.set_title(title)
    for i in range(len(present)):
        for j in range(len(present)):
            if cm_norm[i, j] > 0.01:
                ax.text(j, i, f"{cm_norm[i, j]:.2f}", ha="center", va="center",
                        color="white" if cm_norm[i, j] < 0.6 else "black", fontsize=7)
    return im


def plot_per_class_f1(ax, y_true, y_pred, label_dict, title="Per-class F1"):
    present = sorted(set(y_true.tolist()) | set(y_pred.tolist()))
    f1 = f1_score(y_true, y_pred, labels=present, average=None, zero_division=0)
    order = np.argsort(f1)
    ax.barh([label_dict[present[i]] for i in order], f1[order],
            color="steelblue", edgecolor="black")
    ax.set_xlabel("F1")
    ax.set_title(title)
    ax.grid(axis="x", linestyle="--", alpha=0.5)


def feature_importance(model, X, y, feature_names, n_repeats=3,
                       sample=20000, random_state=0):
    """Return (names, importances) sorted descending. Uses native importances if
    available, else permutation importance on a subsample."""
    if hasattr(model, "feature_importances_"):
        imp = model.feature_importances_
    else:
        rng = np.random.RandomState(random_state)
        idx = rng.choice(len(X), size=min(sample, len(X)), replace=False)
        imp = permutation_importance(model, X[idx], y[idx], n_repeats=n_repeats,
                                     random_state=random_state,
                                     scoring="f1_macro").importances_mean
    order = np.argsort(imp)[::-1]
    return [feature_names[i] for i in order], imp[order]
