"""MLP (PyTorch) y su bucle de entrenamiento con parada temprana."""
from __future__ import annotations

import copy
from typing import Any

import numpy as np
import torch
from sklearn.metrics import average_precision_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


class MLP(nn.Module):
    """Perceptrón multicapa: densas + ReLU + Dropout, un nodo de salida (logit).

    La sigmoide se aplica al inferir (`predict_proba`); durante el entrenamiento se usa
    BCEWithLogitsLoss, equivalente a sigmoide + entropía cruzada binaria pero más estable.
    """

    def __init__(self, n_inputs: int, hidden: list[int], dropout: float):
        super().__init__()
        layers: list[nn.Module] = []
        d = n_inputs
        for h in hidden:
            layers += [nn.Linear(d, h), nn.ReLU(), nn.Dropout(dropout)]
            d = h
        layers.append(nn.Linear(d, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def predict_proba(model: nn.Module, X: np.ndarray, batch_size: int = 8192) -> np.ndarray:
    model.eval()
    out = []
    with torch.inference_mode():
        for i in range(0, len(X), batch_size):
            xb = torch.as_tensor(X[i : i + batch_size], dtype=torch.float32)
            out.append(torch.sigmoid(model(xb)).numpy())
    return np.concatenate(out) if out else np.empty(0)


def train_mlp(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    cfg: dict[str, Any],
    seed: int,
) -> tuple[MLP, dict[str, Any]]:
    """Entrena con ponderación de la clase positiva y devuelve el mejor modelo según PR-AUC de validación."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    n_pos = float(np.sum(y_train))
    n_neg = float(len(y_train) - n_pos)
    pw = n_neg / max(n_pos, 1.0) if cfg["pos_weight"] == "auto" else float(cfg["pos_weight"])

    model = MLP(X_train.shape[1], list(cfg["hidden"]), float(cfg["dropout"]))
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pw, dtype=torch.float32))
    opt = torch.optim.Adam(
        model.parameters(), lr=float(cfg["learning_rate"]), weight_decay=float(cfg["weight_decay"])
    )

    ds = TensorDataset(
        torch.as_tensor(X_train, dtype=torch.float32), torch.as_tensor(y_train, dtype=torch.float32)
    )
    gen = torch.Generator().manual_seed(seed)
    loader = DataLoader(ds, batch_size=int(cfg["batch_size"]), shuffle=True, generator=gen)

    history: list[dict[str, float]] = []
    best_ap, best_state, best_epoch, stale = -1.0, None, 0, 0

    for epoch in range(1, int(cfg["max_epochs"]) + 1):
        model.train()
        total, count = 0.0, 0
        for xb, yb in loader:
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
            total += loss.item() * len(xb)
            count += len(xb)

        val_ap = float(average_precision_score(y_val, predict_proba(model, X_val)))
        history.append({"epoch": epoch, "train_loss": total / count, "val_pr_auc": val_ap})

        if val_ap > best_ap:
            best_ap, best_state, best_epoch, stale = val_ap, copy.deepcopy(model.state_dict()), epoch, 0
        else:
            stale += 1
            if stale >= int(cfg["patience"]):
                break

    model.load_state_dict(best_state)
    model.eval()
    info = {
        "pos_weight": pw,
        "best_epoch": best_epoch,
        "best_val_pr_auc": best_ap,
        "epochs_run": len(history),
        "history": history,
    }
    return model, info
