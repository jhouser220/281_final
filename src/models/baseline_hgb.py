"""Baseline patch-level classifier: class-balanced gradient-boosted trees.

A histogram gradient-boosting classifier on the 33-dim patch feature table.
Class-balanced sample weights counter the extreme label imbalance
(Background/Stroma/Tumor dominate; NK cells, Adipocytes, Nerves are rare).
"""
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.utils.class_weight import compute_sample_weight

NAME = "baseline_hgb"
DISPLAY_NAME = "Baseline HGB (patch)"


def build_model(random_state=42):
    return HistGradientBoostingClassifier(
        max_iter=200, learning_rate=0.1, max_depth=None,
        l2_regularization=1.0, random_state=random_state,
    )


def train(X, y, random_state=42):
    """Fit a class-balanced HGB classifier and return it."""
    model = build_model(random_state=random_state)
    sample_weight = compute_sample_weight("balanced", y)
    model.fit(X, y, sample_weight=sample_weight)
    return model


def predict(model, X):
    return model.predict(X)
