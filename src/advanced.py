"""Advanced nonlinear probe for pretrained pathology embeddings.

This model is intentionally separate from the two rubric classifiers. It adds a
small residual MLP on top of frozen Phikon-v2 tokens, class-balanced loss,
early stopping on validation macro-F1, and a single final test evaluation.
"""
from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import classification_report
from sklearn.utils.class_weight import compute_class_weight
from torch import nn

from .rubric import score_predictions


class ResidualMLPProbe(nn.Module):
    def __init__(self, input_dim, n_classes=15, hidden=256, dropout=0.25):
        super().__init__()
        self.project = nn.Sequential(
            nn.Linear(input_dim, hidden), nn.LayerNorm(hidden), nn.GELU(),
            nn.Dropout(dropout),
        )
        self.block = nn.Sequential(
            nn.Linear(hidden, hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.Dropout(dropout),
        )
        self.head = nn.Linear(hidden, n_classes)

    def forward(self, x):
        z = self.project(x)
        return self.head(torch.nn.functional.gelu(z + self.block(z)))


def _predict(model, X, device, batch_size=1024):
    model.eval()
    out = []
    with torch.inference_mode():
        for start in range(0, len(X), batch_size):
            xb = torch.from_numpy(X[start:start + batch_size]).float().to(device)
            out.append(model(xb).argmax(1).cpu().numpy())
    return np.concatenate(out)


def train_advanced_probe(embedding_path="data/processed/phikon_v2_embeddings.npz",
                         output_dir="results/advanced_phikon", epochs=30,
                         batch_size=512, learning_rate=3e-4, patience=5,
                         seed=281):
    torch.manual_seed(seed)
    np.random.seed(seed)
    data = np.load(embedding_path)
    Xtr, ytr = data["X_train"].astype(np.float32), data["y_train"]
    Xva, yva = data["X_valid"].astype(np.float32), data["y_valid"]
    Xte, yte = data["X_test"].astype(np.float32), data["y_test"]
    mean, std = Xtr.mean(0), Xtr.std(0).clip(1e-6)
    Xtr, Xva, Xte = (Xtr - mean) / std, (Xva - mean) / std, (Xte - mean) / std
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ResidualMLPProbe(Xtr.shape[1]).to(device)
    present = np.unique(ytr)
    weights = np.ones(15, dtype=np.float32)
    weights[present] = compute_class_weight("balanced", classes=present, y=ytr)
    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(weights, device=device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-3)

    best_score, best_state, stale = -np.inf, None, 0
    history = []
    rng = np.random.default_rng(seed)
    for epoch in range(epochs):
        model.train()
        order = rng.permutation(len(ytr))
        total_loss = 0.0
        for start in range(0, len(order), batch_size):
            idx = order[start:start + batch_size]
            xb = torch.from_numpy(Xtr[idx]).float().to(device)
            yb = torch.from_numpy(ytr[idx]).long().to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(xb), yb)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(idx)
        val_pred = _predict(model, Xva, device)
        val_scores = score_predictions(yva, val_pred)
        history.append({"epoch": epoch + 1, "train_loss": total_loss / len(ytr), **val_scores})
        if val_scores["macro_f1_biological"] > best_score:
            best_score = val_scores["macro_f1_biological"]
            best_state, stale = deepcopy(model.state_dict()), 0
        else:
            stale += 1
            if stale >= patience:
                break

    model.load_state_dict(best_state)
    test_pred = _predict(model, Xte, device)
    test_scores = score_predictions(yte, test_pred)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state": model.state_dict(), "mean": mean, "std": std,
                "input_dim": Xtr.shape[1]}, out / "phikon_residual_mlp.pt")
    pd.DataFrame(history).to_csv(out / "training_history.csv", index=False)
    label_dict = json.loads(Path("data/processed/label_dict.json").read_text())
    report = classification_report(yte, test_pred, labels=list(range(15)),
                                   target_names=[label_dict[str(i)] for i in range(15)],
                                   zero_division=0, output_dict=True)
    pd.DataFrame(report).T.to_csv(out / "per_class_test.csv")
    (out / "summary.json").write_text(json.dumps({"best_validation_macro_f1_biological": best_score,
                                                   **{f"test_{k}": v for k, v in test_scores.items()}}, indent=2),
                                      encoding="utf-8")
    return test_scores
