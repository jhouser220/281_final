"""Model zoo.

Each model lives in its own module and exposes the same small interface so the
model notebook can treat them uniformly and teammates can drop in a new model as
a single file:

    NAME          str, short identifier (also the artifact filename stem)
    DISPLAY_NAME  str, human-readable name for plots/tables
    train(X, y)   fit and return a fitted estimator
    predict(model, X) -> y_pred

Trained artifacts are saved to / loaded from the top-level ``models/`` directory
via :func:`save_model` / :func:`load_model`.
"""
import os

import joblib

MODELS_DIR = "models"


def save_model(model, name, models_dir=MODELS_DIR):
    os.makedirs(models_dir, exist_ok=True)
    path = os.path.join(models_dir, f"{name}.joblib")
    joblib.dump(model, path)
    return path


def load_model(name, models_dir=MODELS_DIR):
    return joblib.load(os.path.join(models_dir, f"{name}.joblib"))
