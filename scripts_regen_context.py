"""Regenerate the classical patch dataset WITH spatial context (66-dim).
Plain 33-dim features are the first 33 columns. Saves to data/processed/."""
import json
import os

import numpy as np

from src.data import load_datasets
from src.features import build_split, FEATURE_NAMES_CONTEXT

os.makedirs("data/processed", exist_ok=True)
datasets, label_dict, _ = load_datasets()

X_train, y_train = build_split(datasets["train"], context=True)
X_valid, y_valid = build_split(datasets["valid"], context=True)
X_test,  y_test  = build_split(datasets["test"],  context=True)

np.savez_compressed(
    "data/processed/patch_dataset.npz",
    X_train=X_train, y_train=y_train,
    X_valid=X_valid, y_valid=y_valid,
    X_test=X_test, y_test=y_test,
    feature_names=np.array(FEATURE_NAMES_CONTEXT),
)
with open("data/processed/label_dict.json", "w") as f:
    json.dump({int(k): v for k, v in label_dict.items()}, f, indent=2)

print("saved patch_dataset.npz (context):", X_train.shape, X_valid.shape, X_test.shape)
