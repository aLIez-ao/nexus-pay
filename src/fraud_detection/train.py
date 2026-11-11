"""Entrenamiento y evaluación: línea base (regresión logística) frente a MLP sobre los mismos cortes."""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression

from .artifacts import save_artifact
from .calibration import PlattCalibrator
from .config import load_config
from .data import load_dataset, profile, split_dataset, split_summary, validate_frame
from .evaluate import calibration_table, compute_metrics, plot_results, select_threshold
from .features import build_preprocessor
from .model import predict_proba, train_mlp


def set_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def run(cfg: dict[str, Any]) -> dict[str, Any]:
    seed = cfg["seed"]
    set_seeds(seed)
    label = cfg["data"]["label_column"]
    feats = cfg["features"]
    columns = list(feats["numeric"]) + list(feats["categorical"])
    reports = Path(cfg["paths"]["reports_dir"])
    reports.mkdir(parents=True, exist_ok=True)

    # 1) datos, perfilado y particiones (antes de ajustar cualquier transformación)
    df = validate_frame(load_dataset(cfg), cfg)
    data_profile = profile(df, cfg)
    train, val, test = split_dataset(df, cfg)
    splits = split_summary({"train": train, "val": val, "test": test}, cfg)
    y_tr, y_va, y_te = (p[label].to_numpy().astype(int) for p in (train, val, test))

    # 2) preprocesamiento ajustado SOLO con entrenamiento
    pre = build_preprocessor(feats["numeric"], feats["categorical"], feats.get("log_transform"))
    X_tr = pre.fit_transform(train[columns])
    X_va, X_te = pre.transform(val[columns]), pre.transform(test[columns])

    # 3) modelos
    baseline = LogisticRegression(
        class_weight="balanced", max_iter=int(cfg["baseline"]["max_iter"]), random_state=seed
    ).fit(X_tr, y_tr)
    mlp, mlp_info = train_mlp(X_tr, y_tr, X_va, y_va, cfg["model"], seed)

    raw = {
        "baseline": (baseline.predict_proba(X_va)[:, 1], baseline.predict_proba(X_te)[:, 1]),
        "mlp": (predict_proba(mlp, X_va), predict_proba(mlp, X_te)),
    }

    # 4) calibración y umbral con validación; evaluación única en prueba
    t_cfg = cfg["threshold"]
    results: dict[str, Any] = {}
    cal_objs, test_scores, thresholds = {}, {}, {}
    for name, (p_va_raw, p_te_raw) in raw.items():
        cal = PlattCalibrator().fit(p_va_raw, y_va)
        p_va, p_te = cal.predict(p_va_raw), cal.predict(p_te_raw)
        thr = select_threshold(
            y_va, p_va, t_cfg["strategy"], t_cfg["min_recall"], t_cfg["cost_fn"], t_cfg["cost_fp"]
        )
        results[name] = {
            "val": compute_metrics(y_va, p_va, thr),
            "test": compute_metrics(y_te, p_te, thr),
            "calibration_test": calibration_table(y_te, p_te),
        }
        cal_objs[name], test_scores[name], thresholds[name] = cal, p_te, thr

    figures = plot_results(y_te, test_scores, thresholds, mlp_info["history"], reports / "figures")

    # 5) artefacto versionado (se sirve el MLP)
    extra = {
        "data": {
            "source": cfg["data"]["source"],
            "synthetic": cfg["data"]["source"] == "synthetic",
            "splits": splits,
            "split_strategy": cfg["split"]["strategy"],
        },
        "training": {k: v for k, v in mlp_info.items() if k != "history"},
        "metrics_val": results["mlp"]["val"],
        "metrics_test": results["mlp"]["test"],
    }
    artifact_dir = save_artifact(
        cfg["paths"]["artifacts_dir"],
        preprocessor=pre,
        model=mlp,
        calibrator=cal_objs["mlp"],
        threshold=thresholds["mlp"],
        cfg=cfg,
        extra=extra,
    )

    summary = {
        "model_version": cfg["model_version"],
        "data_source": cfg["data"]["source"],
        "splits": splits,
        "threshold_policy": t_cfg,
        "mlp_training": {k: v for k, v in mlp_info.items() if k != "history"},
        "results": results,
        "mlp_beats_baseline_on_test_pr_auc": results["mlp"]["test"]["pr_auc"]
        > results["baseline"]["test"]["pr_auc"],
        "figures": figures,
        "artifact_dir": str(artifact_dir),
    }
    (reports / "metrics.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    (reports / "data_profile.json").write_text(
        json.dumps(data_profile, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (reports / "results.md").write_text(render_report(summary), encoding="utf-8")
    return summary


# ------------------------------------------------------------------------- informe
def _row(name: str, m: dict[str, Any]) -> str:
    return (
        f"| {name} | {m['pr_auc']:.3f} | {m['roc_auc']:.3f} | {m['precision']:.3f} | "
        f"{m['recall']:.3f} | {m['f1']:.3f} | {m['alert_rate']:.2%} | "
        f"{m['tp']} / {m['fp']} / {m['fn']} / {m['tn']} |"
    )


def render_report(s: dict[str, Any]) -> str:
    head = (
        "| Modelo | PR-AUC | ROC-AUC | Precisión | Recall | F1 | Alertas | TP / FP / FN / TN |\n"
        "|---|---|---|---|---|---|---|---|\n"
    )
    lines = ["# Resultados de la última ejecución", ""]
    if s["data_source"] == "synthetic":
        lines += [
            "> **Aviso:** los datos son sintéticos. Estas cifras sólo comprueban que el flujo funciona "
            "y no describen el desempeño con transacciones reales.",
            "",
        ]
    lines += ["## Particiones", "", "| Partición | Filas | Fraudes | Tasa de fraude |", "|---|---|---|---|"]
    for k, v in s["splits"].items():
        lines.append(f"| {k} | {v['rows']:,} | {v['frauds']:,} | {v['fraud_rate']:.3%} |")

    pol = s["threshold_policy"]
    lines += [
        "",
        "## Política de umbral",
        "",
        f"Estrategia `{pol['strategy']}` (recall mínimo {pol['min_recall']}; costos FN/FP "
        f"{pol['cost_fn']}/{pol['cost_fp']}), elegida sólo con validación para cada modelo. "
        "Los valores son marcadores de posición hasta acordar el costo real de cada error.",
        "",
        "## Prueba (evaluación única, umbral congelado)",
        "",
        head + _row("Regresión logística", s["results"]["baseline"]["test"]),
        _row("MLP", s["results"]["mlp"]["test"]),
        "",
        "## Validación (usada para calibrar y elegir el umbral)",
        "",
        head + _row("Regresión logística", s["results"]["baseline"]["val"]),
        _row("MLP", s["results"]["mlp"]["val"]),
        "",
        "## Comparación",
        "",
    ]
    b, m = s["results"]["baseline"]["test"]["pr_auc"], s["results"]["mlp"]["test"]["pr_auc"]
    verdict = "supera" if s["mlp_beats_baseline_on_test_pr_auc"] else "no supera"
    lines.append(
        f"El MLP {verdict} a la línea base en PR-AUC de prueba ({m:.3f} frente a {b:.3f}). "
        "Con pocos fraudes en prueba las diferencias pequeñas pueden ser ruido; no se tomó "
        "ninguna decisión de modelado a partir de la prueba."
    )
    t = s["mlp_training"]
    lines += [
        "",
        f"Entrenamiento del MLP: mejor época {t['best_epoch']} de {t['epochs_run']}, "
        f"`pos_weight` = {t['pos_weight']:.1f}.",
        "",
        "## Figuras",
        "",
        *[f"- `figures/{f}`" for f in s["figures"]],
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    """`nexus-train`: entrena, evalúa y guarda el artefacto y los informes."""
    ap = argparse.ArgumentParser(description="Entrena y evalúa los modelos")
    ap.add_argument("--config", default="configs/default.yaml")
    args = ap.parse_args(argv)

    s = run(load_config(args.config))
    print((Path(load_config(args.config)["paths"]["reports_dir"]) / "results.md").read_text(encoding="utf-8"))
    print(f"Artefacto guardado en {s['artifact_dir']}")


if __name__ == "__main__":
    main()
