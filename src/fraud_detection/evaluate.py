"""Métricas, selección de umbral y figuras."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def compute_metrics(y, p, threshold: float) -> dict[str, Any]:
    y = np.asarray(y).astype(int)
    p = np.asarray(p, dtype=float)
    pred = (p >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "n": int(len(y)),
        "n_fraud": int(y.sum()),
        "pr_auc": float(average_precision_score(y, p)),
        "roc_auc": float(roc_auc_score(y, p)),
        "brier": float(brier_score_loss(y, p)),
        "threshold": float(threshold),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "alert_rate": float(pred.mean()),
    }


def select_threshold(
    y,
    p,
    strategy: str = "min_recall",
    min_recall: float = 0.8,
    cost_fn: float = 100.0,
    cost_fp: float = 1.0,
) -> float:
    """Elige el umbral usando exclusivamente los datos recibidos (validación).

    - min_recall: el umbral más alto (menos alertas) que alcanza el recall mínimo.
    - cost: el umbral que minimiza cost_fn * FN + cost_fp * FP.
    Una transacción se marca cuando puntaje >= umbral.
    """
    y = np.asarray(y).astype(int)
    p = np.asarray(p, dtype=float)
    n_pos = int(y.sum())
    if n_pos == 0:
        raise ValueError("La validación no contiene casos positivos")

    order = np.argsort(-p, kind="stable")
    ps, ys = p[order], y[order]
    tp = np.cumsum(ys)
    fp = np.cumsum(1 - ys)
    # un corte posible por cada puntaje distinto (se incluyen empates completos)
    idx = np.r_[np.where(np.diff(ps) != 0)[0], len(ps) - 1]
    tp_c, fp_c, thr = tp[idx], fp[idx], ps[idx]

    if strategy == "min_recall":
        ok = (tp_c / n_pos) >= min_recall
        i = int(np.argmax(ok)) if ok.any() else len(thr) - 1
    elif strategy == "cost":
        cost = cost_fn * (n_pos - tp_c) + cost_fp * fp_c
        i = int(np.argmin(cost))
    else:
        raise ValueError(f"Estrategia de umbral desconocida: {strategy!r}")
    return float(thr[i])


def calibration_table(y, p, bins: int = 10) -> list[dict[str, float]]:
    """Tabla de fiabilidad con cuantiles de puntaje (más útil que bins uniformes con clases raras)."""
    y = np.asarray(y).astype(int)
    p = np.asarray(p, dtype=float)
    edges = np.unique(np.quantile(p, np.linspace(0, 1, bins + 1)))
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (p >= lo) & (p <= hi if hi == edges[-1] else p < hi)
        if mask.any():
            rows.append(
                {
                    "mean_score": float(p[mask].mean()),
                    "observed_rate": float(y[mask].mean()),
                    "n": int(mask.sum()),
                }
            )
    return rows


# ---------------------------------------------------------------------------- figuras
def plot_results(
    y_test, scores: dict[str, np.ndarray], thresholds: dict[str, float], history, out_dir: str | Path
) -> list[str]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    y_test = np.asarray(y_test).astype(int)
    files = []

    fig, ax = plt.subplots(figsize=(5.5, 4.2))
    for name, p in scores.items():
        prec, rec, _ = precision_recall_curve(y_test, p)
        ax.plot(rec, prec, label=f"{name} (PR-AUC={average_precision_score(y_test, p):.3f})")
    ax.axhline(y_test.mean(), ls=":", c="gray", label="azar")
    ax.set(xlabel="Recall", ylabel="Precisión", title="Curva precisión-recall (prueba)", ylim=(0, 1.02))
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "pr_curve.png", dpi=130)
    plt.close(fig)
    files.append("pr_curve.png")

    fig, ax = plt.subplots(figsize=(5.5, 4.2))
    for name, p in scores.items():
        fpr, tpr, _ = roc_curve(y_test, p)
        ax.plot(fpr, tpr, label=f"{name} (ROC-AUC={roc_auc_score(y_test, p):.3f})")
    ax.plot([0, 1], [0, 1], ls=":", c="gray")
    ax.set(xlabel="Tasa de falsos positivos", ylabel="Recall", title="Curva ROC (prueba)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "roc_curve.png", dpi=130)
    plt.close(fig)
    files.append("roc_curve.png")

    for name, p in scores.items():
        m = compute_metrics(y_test, p, thresholds[name])
        cm = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
        fig, ax = plt.subplots(figsize=(4, 3.6))
        ax.imshow(cm, cmap="Blues")
        for (i, j), v in np.ndenumerate(cm):
            ax.text(j, i, f"{v:,}", ha="center", va="center", color="black")
        ax.set(
            xticks=[0, 1],
            yticks=[0, 1],
            xticklabels=["legítima", "alerta"],
            yticklabels=["legítima", "fraude"],
            xlabel="Predicción",
            ylabel="Real",
            title=f"Matriz de confusión: {name}",
        )
        fig.tight_layout()
        fname = f"confusion_{name}.png"
        fig.savefig(out / fname, dpi=130)
        plt.close(fig)
        files.append(fname)

    if history:
        fig, ax = plt.subplots(figsize=(5.5, 4.0))
        ep = [h["epoch"] for h in history]
        ax.plot(ep, [h["train_loss"] for h in history], label="pérdida de entrenamiento")
        ax.set(xlabel="Época", ylabel="Pérdida")
        ax2 = ax.twinx()
        ax2.plot(ep, [h["val_pr_auc"] for h in history], c="tab:orange", label="PR-AUC validación")
        ax2.set_ylabel("PR-AUC")
        fig.legend(loc="center right", fontsize=8)
        ax.set_title("Curvas de aprendizaje del MLP")
        fig.tight_layout()
        fig.savefig(out / "learning_curve.png", dpi=130)
        plt.close(fig)
        files.append("learning_curve.png")

    return files
