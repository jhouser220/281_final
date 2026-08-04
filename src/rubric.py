"""Rubric-aligned experiment and visualization helpers.

The functions in this module deliberately keep model selection on the validation
split. Test predictions are produced only for the winning configuration of each
feature/classifier pair.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.manifold import TSNE
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

BIOLOGICAL_LABELS = list(range(1, 15))
FEATURE_GROUPS = {
    "hog": np.arange(22, 31),
    "color_lbp": np.arange(0, 22),
    "handcrafted_33": np.arange(0, 33),
    "handcrafted_context_66": np.arange(0, 66),
}
DISPLAY_NAMES = {
    "hog": "HOG (simple)",
    "color_lbp": "Color/H&E + LBP (simple)",
    "handcrafted_33": "All handcrafted (33)",
    "handcrafted_context_66": "Handcrafted + context (66)",
    "resnet18": "ResNet-18 embeddings (complex)",
    "phikon_v2": "Phikon-v2 token embeddings (advanced)",
}


def _json_default(value):
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(type(value).__name__)


def write_json(path, payload):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(payload, indent=2, default=_json_default), encoding="utf-8")


def stratified_cap_indices(y, per_class, seed=281):
    """Return deterministic, class-stratified row indices."""
    rng = np.random.default_rng(seed)
    chosen = []
    for label in np.unique(y):
        idx = np.flatnonzero(y == label)
        chosen.append(rng.choice(idx, size=min(per_class, len(idx)), replace=False))
    out = np.concatenate(chosen)
    rng.shuffle(out)
    return out.astype(np.int64)


def ensure_subset_file(data, path, train_cap=3000, valid_cap=750, test_cap=750):
    path = Path(path)
    if path.exists():
        return np.load(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {}
    for offset, split in enumerate(("train", "valid", "test")):
        payload[f"idx_{split}"] = stratified_cap_indices(
            data[f"y_{split}"], (train_cap, valid_cap, test_cap)[offset], seed=281 + offset
        )
    np.savez_compressed(path, **payload)
    return np.load(path)


def score_predictions(y_true, y_pred):
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1_all": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "macro_f1_biological": f1_score(
            y_true, y_pred, labels=BIOLOGICAL_LABELS, average="macro", zero_division=0
        ),
        "weighted_f1": f1_score(y_true, y_pred, average="weighted", zero_division=0),
    }


def _make_model(classifier, c_value, balanced, seed=281):
    class_weight = "balanced" if balanced else None
    if classifier == "logistic_regression":
        estimator = LogisticRegression(
            C=c_value, class_weight=class_weight, max_iter=600,
            solver="lbfgs", random_state=seed,
        )
    elif classifier == "linear_svm":
        # Hinge-loss SGD optimizes a linear SVM objective and scales to the
        # 512-dimensional deep embeddings. alpha is inversely related to C.
        estimator = SGDClassifier(
            loss="hinge", alpha=1e-4 / c_value, class_weight=class_weight,
            max_iter=300, tol=1e-3, average=False, n_jobs=1,
            early_stopping=True, validation_fraction=0.1, n_iter_no_change=5,
            random_state=seed,
        )
    else:
        raise ValueError(f"Unknown classifier: {classifier}")
    return make_pipeline(StandardScaler(), estimator)


def tune_one(X_train, y_train, X_valid, y_valid, classifier, c_grid, seed=281,
             search_cap=12000):
    """Tune without the test set, then refit the winner on all training rows."""
    trials = []
    best = None
    if len(y_train) > search_cap:
        rng = np.random.default_rng(seed)
        search_idx = rng.choice(len(y_train), size=search_cap, replace=False)
        X_search, y_search = X_train[search_idx], y_train[search_idx]
    else:
        X_search, y_search = X_train, y_train
    for balanced in (False, True):
        for c_value in c_grid:
            model = _make_model(classifier, c_value, balanced, seed)
            start = time.perf_counter()
            model.fit(X_search, y_search)
            train_seconds = time.perf_counter() - start
            start = time.perf_counter()
            pred = model.predict(X_valid)
            valid_seconds = time.perf_counter() - start
            scores = score_predictions(y_valid, pred)
            row = {
                "classifier": classifier,
                "C": c_value,
                "class_weight": "balanced" if balanced else "none",
                "train_seconds": train_seconds,
                "valid_inference_seconds": valid_seconds,
                **{f"valid_{k}": v for k, v in scores.items()},
            }
            trials.append(row)
            if best is None or row["valid_macro_f1_biological"] > best[0]:
                best = (row["valid_macro_f1_biological"], balanced, c_value, row)
    # The test set remains untouched: only validation-selected settings are
    # refit on the complete training subset.
    final_model = _make_model(classifier, best[2], best[1], seed)
    start = time.perf_counter()
    final_model.fit(X_train, y_train)
    best[3]["train_seconds"] = time.perf_counter() - start
    best[3]["search_train_rows"] = len(y_search)
    return final_model, best[3], pd.DataFrame(trials)


def _plot_confusion(y_true, y_pred, label_dict, path, title):
    labels = list(range(15))
    cm = confusion_matrix(y_true, y_pred, labels=labels).astype(float)
    cm /= np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(12, 10))
    im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(labels, [str(i) for i in labels])
    ax.set_yticks(labels, [label_dict[str(i)] if str(i) in label_dict else label_dict[i] for i in labels])
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True cell type")
    ax.set_title(title)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Row-normalized proportion")
    # Reserve an explicit label gutter: tight_layout can still clip the longest
    # pathology class names once the figure is scaled into the report.
    fig.subplots_adjust(left=0.27, right=0.90, bottom=0.09, top=0.92)
    fig.savefig(path, dpi=170)
    plt.close(fig)


def _plot_per_class(y_true, y_pred, label_dict, path, title):
    labels = list(range(15))
    values = f1_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    names = [label_dict[str(i)] if str(i) in label_dict else label_dict[i] for i in labels]
    order = np.argsort(values)
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.barh(np.asarray(names)[order], values[order], color="#2E75B6")
    ax.set_xlim(0, 1)
    ax.set_xlabel("F1 score")
    ax.set_title(title)
    ax.grid(axis="x", alpha=.25)
    # Reserve an explicit label gutter: tight_layout can still clip the longest
    # pathology class names once the figure is scaled into the report.
    fig.subplots_adjust(left=0.27, right=0.90, bottom=0.09, top=0.92)
    fig.savefig(path, dpi=170)
    plt.close(fig)


def _representation_arrays(data, subset, name, embedding_file=None):
    if name in FEATURE_GROUPS:
        cols = FEATURE_GROUPS[name]
        return tuple(data[f"X_{split}"][subset[f"idx_{split}"]][:, cols]
                     for split in ("train", "valid", "test"))
    if embedding_file is None:
        raise ValueError(f"{name} requires an embedding file")
    emb = np.load(embedding_file)
    for split in ("train", "valid", "test"):
        if not np.array_equal(emb[f"row_index_{split}"], subset[f"idx_{split}"]):
            raise ValueError(f"{name} embeddings do not match the rubric subset for {split}")
    return tuple(emb[f"X_{split}"] for split in ("train", "valid", "test"))


def run_experiments(data_path="data/processed/patch_dataset.npz",
                    subset_path="data/processed/rubric_subset.npz",
                    output_dir="results", model_dir="models",
                    include_resnet=True, include_phikon=False,
                    c_grid=(0.01, 0.1, 1.0, 10.0)):
    data = np.load(data_path, allow_pickle=True)
    subset = ensure_subset_file(data, subset_path)
    label_dict = json.loads(Path("data/processed/label_dict.json").read_text())
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    Path(model_dir).mkdir(parents=True, exist_ok=True)
    figure_dir = Path("figures/classification")
    figure_dir.mkdir(parents=True, exist_ok=True)

    representations = list(FEATURE_GROUPS)
    embedding_files = {}
    if include_resnet and Path("data/processed/resnet18_embeddings.npz").exists():
        representations.append("resnet18")
        embedding_files["resnet18"] = "data/processed/resnet18_embeddings.npz"
    if include_phikon and Path("data/processed/phikon_v2_embeddings.npz").exists():
        representations.append("phikon_v2")
        embedding_files["phikon_v2"] = "data/processed/phikon_v2_embeddings.npz"

    summary_path = Path(output_dir) / "model_summary.csv"
    search_path = Path(output_dir) / "validation_search.csv"
    if summary_path.exists():
        existing_summary = pd.read_csv(summary_path)
        summary_rows = existing_summary.to_dict("records")
        completed = set(zip(existing_summary["representation"], existing_summary["classifier"]))
    else:
        summary_rows, completed = [], set()
    tuning_frames = [pd.read_csv(search_path)] if search_path.exists() else []
    for representation in representations:
        Xtr, Xva, Xte = _representation_arrays(
            data, subset, representation, embedding_files.get(representation)
        )
        ytr = data["y_train"][subset["idx_train"]]
        yva = data["y_valid"][subset["idx_valid"]]
        yte = data["y_test"][subset["idx_test"]]
        for classifier in ("logistic_regression", "linear_svm"):
            if (representation, classifier) in completed:
                continue
            grid = (0.01, 0.1, 1.0) if representation == "resnet18" and classifier == "linear_svm" else c_grid
            model, chosen, trials = tune_one(Xtr, ytr, Xva, yva, classifier, grid)
            trials.insert(0, "representation", representation)
            tuning_frames.append(trials)
            start = time.perf_counter()
            test_pred = model.predict(Xte)
            test_seconds = time.perf_counter() - start
            test_scores = score_predictions(yte, test_pred)
            row = {
                "representation": representation,
                "feature_display": DISPLAY_NAMES[representation],
                "feature_dimension": Xtr.shape[1],
                "classifier": classifier,
                "selected_C": chosen["C"],
                "selected_class_weight": chosen["class_weight"],
                "train_seconds": chosen["train_seconds"],
                "test_inference_seconds": test_seconds,
                "test_ms_per_patch": 1000 * test_seconds / len(yte),
                **{k: chosen[k] for k in chosen if k.startswith("valid_")},
                **{f"test_{k}": v for k, v in test_scores.items()},
            }
            summary_rows.append(row)
            # Persist after every pair so a long deep-feature run is resumable.
            pd.DataFrame(summary_rows).sort_values(
                "test_macro_f1_biological", ascending=False
            ).to_csv(Path(output_dir) / "model_summary.csv", index=False)
            pd.concat(tuning_frames, ignore_index=True).to_csv(
                Path(output_dir) / "validation_search.csv", index=False
            )
            stem = f"{representation}__{classifier}"
            joblib.dump(model, Path(model_dir) / f"{stem}.joblib")
            report = classification_report(
                yte, test_pred, labels=list(range(15)),
                target_names=[label_dict[str(i)] for i in range(15)],
                zero_division=0, output_dict=True,
            )
            pd.DataFrame(report).T.to_csv(Path(output_dir) / f"per_class__{stem}.csv")
            np.savez_compressed(Path(output_dir) / f"predictions__{stem}.npz",
                                y_true=yte, y_pred=test_pred)
            _plot_per_class(yte, test_pred, label_dict,
                            figure_dir / f"per_class_f1__{stem}.png",
                            f"Per-class test F1: {DISPLAY_NAMES[representation]} + {classifier.replace('_', ' ').title()}")
            _plot_confusion(yte, test_pred, label_dict,
                            figure_dir / f"confusion__{stem}.png",
                            f"Test confusion matrix: {DISPLAY_NAMES[representation]} + {classifier.replace('_', ' ').title()}")

    summary = pd.DataFrame(summary_rows).sort_values("test_macro_f1_biological", ascending=False)
    summary.to_csv(Path(output_dir) / "model_summary.csv", index=False)
    pd.concat(tuning_frames, ignore_index=True).to_csv(Path(output_dir) / "validation_search.csv", index=False)

    fig, ax = plt.subplots(figsize=(11, 6))
    labels = summary["feature_display"] + "\n" + summary["classifier"].str.replace("_", " ")
    ax.barh(labels[::-1], summary["test_macro_f1_biological"][::-1], color="#2E75B6")
    ax.set_xlabel("Test macro-F1 (14 biological cell types)")
    ax.set_title("Rubric model comparison")
    ax.grid(axis="x", alpha=.25)
    fig.tight_layout()
    fig.savefig("figures/model_comparison.png", dpi=180)
    plt.close(fig)
    return summary


def plot_feature_spaces(data_path="data/processed/patch_dataset.npz",
                        subset_path="data/processed/rubric_subset.npz",
                        output_dir="figures/feature_spaces", per_class=200,
                        include_resnet=True, include_phikon=False):
    data = np.load(data_path, allow_pickle=True)
    subset = ensure_subset_file(data, subset_path)
    label_dict = json.loads(Path("data/processed/label_dict.json").read_text())
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    y_all = data["y_train"][subset["idx_train"]]
    local_idx = stratified_cap_indices(y_all, per_class, seed=9281)
    representations = list(FEATURE_GROUPS)
    embedding_files = {}
    if include_resnet and Path("data/processed/resnet18_embeddings.npz").exists():
        representations.append("resnet18")
        embedding_files["resnet18"] = "data/processed/resnet18_embeddings.npz"
    if include_phikon and Path("data/processed/phikon_v2_embeddings.npz").exists():
        representations.append("phikon_v2")
        embedding_files["phikon_v2"] = "data/processed/phikon_v2_embeddings.npz"

    for representation in representations:
        X, _, _ = _representation_arrays(data, subset, representation,
                                          embedding_files.get(representation))
        X = StandardScaler().fit_transform(X[local_idx])
        y = y_all[local_idx]
        pca = PCA(n_components=min(50, X.shape[1]), random_state=281)
        Xp = pca.fit_transform(X)
        tsne = TSNE(n_components=2, init="pca", learning_rate="auto",
                    perplexity=min(30, max(5, len(Xp) // 100)),
                    max_iter=1000, random_state=281)
        Xt = tsne.fit_transform(Xp)
        fig, axes = plt.subplots(1, 2, figsize=(16, 7))
        cmap = plt.get_cmap("tab20", 15)
        p2 = Xp[:, :2] if Xp.shape[1] >= 2 else np.c_[Xp[:, 0], np.zeros(len(Xp))]
        for label in range(15):
            mask = y == label
            name = label_dict[str(label)]
            axes[0].scatter(p2[mask, 0], p2[mask, 1], s=8, alpha=.55,
                            color=cmap(label), label=name)
            axes[1].scatter(Xt[mask, 0], Xt[mask, 1], s=8, alpha=.55,
                            color=cmap(label), label=name)
        axes[0].set_title(f"PCA - {DISPLAY_NAMES[representation]}")
        axes[0].set_xlabel("PC1")
        axes[0].set_ylabel("PC2")
        axes[1].set_title(f"t-SNE after PCA - {DISPLAY_NAMES[representation]}")
        axes[1].set_xlabel("t-SNE 1")
        axes[1].set_ylabel("t-SNE 2")
        axes[1].legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
        fig.suptitle(f"Feature-space separation ({len(y):,} stratified training patches)")
        fig.tight_layout()
        fig.savefig(out / f"pca_tsne__{representation}.png", dpi=180, bbox_inches="tight")
        plt.close(fig)
        write_json(out / f"pca_variance__{representation}.json", {
            "n_samples": len(y),
            "explained_variance_pc1": pca.explained_variance_ratio_[0],
            "explained_variance_pc2": pca.explained_variance_ratio_[1] if Xp.shape[1] > 1 else 0,
            "explained_variance_first_10": pca.explained_variance_ratio_[:10],
        })
