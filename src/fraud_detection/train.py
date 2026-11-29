"""Entrenamiento y evaluación: línea base (regresión logística) frente a MLP sobre los mismos cortes."""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression

from .artifacts import load_artifact, save_artifact
from .calibration import PlattCalibrator
from .config import load_config
from .data import load_dataset, profile, split_dataset, split_summary, split_validation, validate_frame
from .evaluate import calibration_table, compute_metrics, plot_results, select_threshold
from .features import build_preprocessor
from . import history
from .model import predict_proba, train_mlp
from .tree import build_tree


def set_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def check_writable(*folders: str | Path) -> None:
    """Falla al inicio, y no tras entrenar, si algún archivo de salida no se puede sobrescribir."""
    for folder in folders:
        Path(folder).mkdir(parents=True, exist_ok=True)
        probe = Path(folder) / ".write_test"
        probe.write_text("", encoding="utf-8")
        probe.unlink()
        for file in Path(folder).iterdir():
            if file.is_file():
                with open(file, "ab"):
                    pass


def run(cfg: dict[str, Any]) -> dict[str, Any]:
    seed = cfg["seed"]
    set_seeds(seed)
    label = cfg["data"]["label_column"]
    feats = cfg["features"]
    columns = list(feats["numeric"]) + list(feats["categorical"])
    reports = Path(cfg["paths"]["reports_dir"])
    check_writable(cfg["paths"]["artifacts_dir"], reports, reports / "figures")

    # 1) datos, perfilado y particiones (antes de ajustar cualquier transformación)
    df = validate_frame(load_dataset(cfg), cfg)
    data_profile = profile(df, cfg)
    hist_spec = (cfg.get("tree") or {}).get("history")
    seed_rows = None
    if hist_spec:
        # Sobre toda la línea de tiempo: cada fila sólo ve etiquetas de transacciones con al menos la demora.
        tcol = cfg["tree"]["time_column"]
        keys = history.key_frame(df, hist_spec, set(cfg["tree"]["numeric"]), tcol)
        t_all = df[tcol].to_numpy(np.float64)
        y_all = df[label].to_numpy()
        df = pd.concat([df, history.offline_features(keys, t_all, y_all, hist_spec["delay_days"])], axis=1)
        join = cfg["data"].get("join_key", "TransactionID")
        ids = df[join].astype(str) if join in df else pd.Series(df.index.astype(str))
        seed_rows = (ids.to_numpy(), t_all, keys, y_all)
    train, val, test = split_dataset(df, cfg)
    splits = split_summary({"train": train, "val": val, "test": test}, cfg)
    epoch, calib, thres = split_validation(val, cfg)
    separate = epoch is not val
    del df
    y_tr, y_va, y_te, y_ep, y_ca, y_th = (
        p[label].to_numpy().astype(int) for p in (train, val, test, epoch, calib, thres)
    )
    for name, labels in (
        ("train", y_tr), ("validation", y_va), ("test", y_te),
        ("epoch", y_ep), ("calibration", y_ca), ("threshold", y_th),
    ):
        if labels.sum() == 0 or labels.sum() == len(labels):
            raise ValueError(
                f"La partición {name} necesita ejemplos positivos y negativos; "
                f"obtenidos {int(labels.sum())} positivos de {len(labels)} filas"
            )

    # 2) preprocesamiento ajustado SOLO con entrenamiento
    pre = build_preprocessor(feats["numeric"], feats["categorical"], feats.get("log_transform"), feats.get("clip"))
    X_tr = pre.fit_transform(train[columns])
    X_ep, X_va, X_te = (pre.transform(p[columns]) for p in (epoch, val, test))

    # 3) modelos
    baseline = LogisticRegression(
        class_weight="balanced", max_iter=int(cfg["baseline"]["max_iter"]), random_state=seed
    ).fit(X_tr, y_tr)
    mlp, mlp_info = train_mlp(X_tr, y_tr, X_ep, y_ep, cfg["model"], seed)

    raw = {
        "baseline": (baseline.predict_proba(X_va)[:, 1], baseline.predict_proba(X_te)[:, 1]),
        "mlp": (predict_proba(mlp, X_va), predict_proba(mlp, X_te)),
    }
    del X_tr, X_ep, X_va, X_te
    served = "mlp"
    served_pre, served_model = pre, mlp
    served_numeric = list(feats["numeric"])
    if cfg.get("tree"):
        # Con validación separada, el tramo de época no interviene en calibración ni umbral y puede usarse para ajustar.
        fit_rows = pd.concat([train, epoch]) if separate else train
        y_fit = np.concatenate([y_tr, y_ep]) if separate else y_tr
        tree_pre, tree = build_tree(cfg, seed)
        tree.fit(tree_pre.fit_transform(fit_rows), y_fit)
        del fit_rows
        raw["tree"] = tuple(tree.predict_proba(tree_pre.transform(p))[:, 1] for p in (val, test))
        served = cfg["tree"].get("serve", "tree")
        if served == "tree":
            served_pre, served_model = tree_pre, tree
            served_numeric = list(cfg["tree"]["numeric"])
            time_column = cfg["tree"].get("time_column")
            if time_column and time_column not in served_numeric:
                served_numeric.append(time_column)
    limits = train[served_numeric].agg(["min", "max"])
    ranges = {
        c: [float(limits.at["min", c]), float(limits.at["max", c])]
        for c in served_numeric if np.isfinite(limits.at["min", c])
    }

    # 4) calibración y umbral con validación; prueba con umbral congelado
    t_cfg = cfg["threshold"]
    results: dict[str, Any] = {}
    cal_objs, test_scores, thresholds = {}, {}, {}
    for name, (p_va_raw, p_te_raw) in raw.items():
        n_cal, n_thr = (len(epoch), len(epoch) + len(calib)), len(val) - len(thres)
        in_cal = slice(*n_cal) if separate else slice(None)
        in_thr = slice(n_thr, None) if separate else slice(None)
        cal = PlattCalibrator().fit(p_va_raw[in_cal], y_va[in_cal])
        p_va, p_te = cal.predict(p_va_raw), cal.predict(p_te_raw)
        thr = select_threshold(
            y_va[in_thr], p_va[in_thr], t_cfg["strategy"], t_cfg["min_recall"], t_cfg["cost_fn"], t_cfg["cost_fp"]
        )
        results[name] = {
            "val": compute_metrics(y_va[in_thr], p_va[in_thr], thr),
            "test": compute_metrics(y_te, p_te, thr),
            "calibration_test": calibration_table(y_te, p_te),
        }
        cal_objs[name], test_scores[name], thresholds[name] = cal, p_te, thr

    figures = plot_results(y_te, test_scores, thresholds, mlp_info["history"], reports / "figures")
    data_name = cfg["data"].get("name", cfg["data"]["source"])
    data_is_synthetic = cfg["data"]["source"] == "synthetic"

    # 5) artefacto versionado con el modelo servido
    extra = {
        "data": {
            "source": cfg["data"]["source"],
            "name": data_name,
            "synthetic": data_is_synthetic,
            "splits": splits,
            "split_strategy": cfg["split"]["strategy"],
        },
        "training": {k: v for k, v in mlp_info.items() if k != "history"},
        "ranges": ranges,
        "metrics_val": results[served]["val"],
        "metrics_test": results[served]["test"],
    }
    artifact_dir = save_artifact(
        cfg["paths"]["artifacts_dir"],
        preprocessor=served_pre,
        model=served_model,
        calibrator=cal_objs[served],
        threshold=thresholds[served],
        cfg=cfg,
        extra=extra,
    )
    if seed_rows is not None and served == "tree":
        history.HistoryStore.create(artifact_dir / history.SEED_FILE, hist_spec, *seed_rows)
    del seed_rows

    summary = {
        "model_version": cfg["model_version"],
        "data_source": data_name,
        "data_is_synthetic": data_is_synthetic,
        "splits": splits,
        "threshold_policy": t_cfg,
        "served_model": served,
        "separate_validation": separate,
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
    # reports/model_card.md está versionada y se redacta a mano: no se sobrescribe.
    (reports / "model_card_generated.md").write_text(render_model_card(summary, cfg), encoding="utf-8")
    return summary


# ------------------------------------------------------------------------- informe
def _row(name: str, m: dict[str, Any]) -> str:
    return (
        f"| {name} | {m['pr_auc']:.3f} | {m['roc_auc']:.3f} | {m['precision']:.3f} | "
        f"{m['recall']:.3f} | {m['f1']:.3f} | {m['alert_rate']:.2%} | "
        f"{m['tp']} / {m['fp']} / {m['fn']} / {m['tn']} |"
    )


NAMES = {"baseline": "Regresión logística", "mlp": "MLP", "tree": "Árboles potenciados"}


def _rows(s: dict[str, Any], part: str) -> str:
    return "\n".join(_row(NAMES[name], m[part]) for name, m in s["results"].items())


def render_report(s: dict[str, Any]) -> str:
    head = (
        "| Modelo | PR-AUC | ROC-AUC | Precisión | Recall | F1 | Alertas | TP / FP / FN / TN |\n"
        "|---|---|---|---|---|---|---|---|\n"
    )
    lines = ["# Resultados de la última ejecución", ""]
    if s.get("data_is_synthetic", s["data_source"] == "synthetic"):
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
        "## Prueba (umbral congelado)",
        "",
        head + _rows(s, "test"),
        "",
        "## Validación (usada para calibrar y elegir el umbral)",
        "",
        head + _rows(s, "val"),
        "",
        "## Comparación",
        "",
    ]
    b, m = s["results"]["baseline"]["test"]["pr_auc"], s["results"]["mlp"]["test"]["pr_auc"]
    verdict = "supera" if s["mlp_beats_baseline_on_test_pr_auc"] else "no supera"
    lines.append(
        f"El MLP {verdict} a la línea base en PR-AUC de prueba ({m:.3f} frente a {b:.3f}). "
        "Las diferencias pequeñas pueden ser ruido. Esta ejecución no usa la prueba para elegir época, "
        "calibración ni umbral; si se consultó en ejecuciones anteriores, debe declararse en el informe."
    )
    if "tree" in s["results"]:
        lines.append(f"Modelo servido por la API: {NAMES[s['served_model']]}.")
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


def render_model_card(summary: dict[str, Any], cfg: dict[str, Any]) -> str:
    """Write model notes from the actual dataset/configuration used in this run."""
    data = summary["splits"]
    served = summary["served_model"]
    metrics = summary["results"][served]["test"]
    source = cfg["tree"] if served == "tree" else cfg["features"]
    numeric, categorical = source["numeric"], source["categorical"]
    lines = [
        f"# Model card: Nexus Pay {summary['model_version']}",
        "",
        "## Propósito",
        "",
        "Prototipo académico que estima un puntaje para priorizar la revisión de transacciones. No autoriza ni rechaza pagos.",
        "",
        "## Datos",
        "",
        f"- Fuente configurada: {summary['data_source']}.",
        f"- Estrategia de partición: {cfg['split']['strategy']}.",
        f"- Características: {len(numeric)} numéricas y {len(categorical)} categóricas.",
        f"- Filas de entrenamiento/validación/prueba: {data['train']['rows']:,} / {data['val']['rows']:,} / {data['test']['rows']:,}.",
        f"- Fraude en prueba: {data['test']['frauds']:,} ({data['test']['fraud_rate']:.3%}).",
        "",
        "## Modelo y decisión",
        "",
        (
            "Árboles potenciados por gradiente (scikit-learn), calibrados con Platt; se comparan con una MLP y una regresión logística ponderada."
            if served == "tree"
            else "MLP en PyTorch con capas densas, ReLU, Dropout, ponderación positiva y parada temprana por PR-AUC de validación. Se calibra con Platt y se compara con regresión logística ponderada."
        ),
        f"El umbral de revisión ({metrics['threshold']:.6f}) se eligió con la política `{summary['threshold_policy']['strategy']}` sobre validation.",
        "",
        "## Resultados de prueba",
        "",
        f"PR-AUC {metrics['pr_auc']:.4f}; ROC-AUC {metrics['roc_auc']:.4f}; precisión {metrics['precision']:.4f}; recall {metrics['recall']:.4f}; F1 {metrics['f1']:.4f}; tasa de alertas {metrics['alert_rate']:.3%}.",
        "",
        "## Límites de uso",
        "",
    ]
    if summary["data_is_synthetic"]:
        lines.append("Los datos son sintéticos. Estas métricas sólo verifican el flujo y no representan capacidad sobre transacciones reales.")
    else:
        lines.append("Los resultados aplican únicamente a la muestra histórica y a las features incluidas. No demuestran generalización a transacciones actuales ni a un entorno bancario real.")
    lines += [
        (
            "El conjunto de prueba se evaluó con el umbral congelado. Época, calibración y umbral usan tramos temporales distintos de validation."
            if summary["separate_validation"]
            else "El conjunto de prueba se evaluó con el umbral congelado, pero la selección de época, calibración y umbral comparten validation; esa reutilización puede hacer que el umbral sea optimista."
        ),
        "La API requiere las características definidas en el manifiesto. En IEEE-CIS/Vesta, varias columnas son features derivadas del proveedor y no se calculan desde datos crudos por este servicio.",
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    """`nexus-train`: entrena, evalúa y guarda el artefacto y los informes."""
    ap = argparse.ArgumentParser(description="Entrena y evalúa los modelos")
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--skip-if-exists", action="store_true", help="No entrena si ya hay un artefacto que carga")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    if args.skip_if_exists:
        try:
            found = load_artifact(cfg["paths"]["artifacts_dir"]).version
            if found != str(cfg["model_version"]):
                raise ValueError(f"versión {found}")
        except Exception as exc:  # noqa: BLE001 - ausente, incompleto o incompatible: se entrena
            print(f"Sin artefacto utilizable ({type(exc).__name__}: {exc}): se entrena.")
        else:
            print("Ya existe un artefacto utilizable: no se vuelve a entrenar.")
            return
    s = run(cfg)
    print((Path(cfg["paths"]["reports_dir"]) / "results.md").read_text(encoding="utf-8"))
    print(f"Artefacto guardado en {s['artifact_dir']}")


if __name__ == "__main__":
    main()
