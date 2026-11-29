"""Empaquetado del modelo: preprocesador + red + calibrador + umbral + manifiesto, como una unidad."""
from __future__ import annotations

import json
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
import torch
from threadpoolctl import threadpool_limits

from . import history
from .config import input_columns
from .model import MLP, predict_proba
from .schema import SCHEMA_VERSION

MANIFEST = "manifest.json"
PREPROCESSOR = "preprocessor.joblib"
CALIBRATOR = "calibrator.joblib"
WEIGHTS = "model.pt"
TREE = "model.joblib"


class ArtifactError(RuntimeError):
    """El artefacto falta, está incompleto o es incompatible con el código actual."""


class Predictor:
    """Aplica exactamente las mismas transformaciones que el entrenamiento."""

    def __init__(self, preprocessor, model, calibrator, manifest: dict[str, Any]):
        self.preprocessor = preprocessor
        self.model = model
        self.calibrator = calibrator
        self.manifest = manifest
        self.threshold = float(manifest["threshold"])
        self.version = str(manifest["model_version"])
        self.feature_columns = list(manifest["features"]["columns"])
        self.ranges = manifest.get("ranges", {})
        self.history = manifest.get("history")

    def history_keys(self, df: pd.DataFrame) -> pd.DataFrame:
        h = self.history
        return history.key_frame(df, h, set(h["numeric_parts"]), h["time_column"])

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        columns = self.feature_columns
        if self.history:
            # Sin historial calculado (pruebas, benchmark): se trata como cliente nuevo.
            missing = {c: v for c, v in history.empty_features(self.history).items() if c not in df}
            df = df.assign(**missing) if missing else df
            columns = columns + history.columns(self.history)
        X = self.preprocessor.transform(df[columns])
        if isinstance(self.model, MLP):
            raw = predict_proba(self.model, X)
        else:
            # Para pocas filas, coordinar muchos hilos cuesta más que el cálculo.
            with threadpool_limits(1 if len(X) < 256 else None):
                raw = self.model.predict_proba(X)[:, 1]
        return self.calibrator.predict(raw)

    def out_of_range(self, values: dict[str, Any]) -> list[str]:
        """Numéricas muy lejos de lo visto al entrenar (10 amplitudes del rango, y al menos 100 unidades)."""
        found = []
        for name, (low, high) in self.ranges.items():
            value = values.get(name)
            margin = max(10 * (high - low), 100.0)  # el mínimo evita marcar columnas casi constantes
            if value is not None and not (low - margin <= value <= high + margin):
                found.append(name)
        return found

    def decide(self, probability: float) -> str:
        return "review" if probability >= self.threshold else "legitimate"


def save_artifact(
    out_dir: str | Path,
    *,
    preprocessor,
    model,
    calibrator,
    threshold: float,
    cfg: dict[str, Any],
    extra: dict[str, Any],
) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    joblib.dump(preprocessor, out / PREPROCESSOR)
    joblib.dump(calibrator, out / CALIBRATOR)
    if isinstance(model, MLP):
        model_type = "mlp"
        numeric, categorical = list(cfg["features"]["numeric"]), list(cfg["features"]["categorical"])
        arch = {
            "n_inputs": int(model.net[0].in_features),
            "hidden": list(cfg["model"]["hidden"]),
            "dropout": float(cfg["model"]["dropout"]),
        }
        torch.save({"state_dict": model.state_dict(), "arch": arch}, out / WEIGHTS)
        (out / TREE).unlink(missing_ok=True)
    else:
        model_type = "tree"
        numeric, categorical = input_columns(cfg)
        if cfg["tree"].get("time_column"):
            numeric = [*numeric, cfg["tree"]["time_column"]]
        arch = dict(cfg["tree"]["params"])
        spec = cfg["tree"].get("history")
        if spec:
            parts = history.raw_columns(spec)
            history_manifest = {
                "delay_days": float(spec["delay_days"]),
                "keys": {k: list(v) for k, v in spec["keys"].items()},
                "time_column": cfg["tree"]["time_column"],
                "numeric_parts": sorted(parts & set(numeric)),
                "seed": history.SEED_FILE,
            }
        joblib.dump(model, out / TREE)
        (out / WEIGHTS).unlink(missing_ok=True)

    manifest = {
        "model_version": cfg["model_version"],
        "model_type": model_type,
        "schema_version": SCHEMA_VERSION,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "seed": cfg["seed"],
        "threshold": float(threshold),
        "threshold_strategy": cfg["threshold"],
        "calibration": "platt (ajustada sólo con validación)",
        "features": {
            "numeric": numeric,
            "categorical": categorical,
            "log_transform": list(cfg["features"].get("log_transform", [])),
            "clip": cfg["features"].get("clip"),
            "columns": numeric + categorical,
        },
        "architecture": arch,
        **({"history": history_manifest} if model_type == "tree" and cfg["tree"].get("history") else {}),
        "libraries": {"torch": torch.__version__.split("+")[0], "scikit-learn": sklearn.__version__},
        **extra,
    }
    (out / MANIFEST).write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return out


def load_artifact(path: str | Path) -> Predictor:
    path = Path(path)
    mpath = path / MANIFEST
    if not mpath.is_file():
        raise ArtifactError(f"No se encontró {MANIFEST} en {path}")
    manifest = json.loads(mpath.read_text(encoding="utf-8"))

    if manifest.get("schema_version") != SCHEMA_VERSION:
        raise ArtifactError(
            f"Versión de esquema incompatible: artefacto={manifest.get('schema_version')!r}, "
            f"código={SCHEMA_VERSION!r}"
        )
    features = manifest.get("features", {})
    numeric = features.get("numeric", [])
    categorical = features.get("categorical", [])
    columns = features.get("columns", [])
    if (
        not isinstance(numeric, list)
        or not isinstance(categorical, list)
        or not isinstance(columns, list)
        or columns != numeric + categorical
        or not columns
        or not all(isinstance(column, str) for column in columns)
        or len(columns) != len(set(columns))
    ):
        raise ArtifactError("El manifiesto contiene un esquema de características inválido")

    for lib, current in (("scikit-learn", sklearn.__version__), ("torch", torch.__version__.split("+")[0])):
        saved = manifest.get("libraries", {}).get(lib)
        if saved and saved.split(".")[:2] != current.split(".")[:2]:
            warnings.warn(
                f"El artefacto se creó con {lib} {saved} y se carga con {current}; "
                "reentrenar si aparecen diferencias.",
                stacklevel=2,
            )

    is_tree = manifest.get("model_type", "mlp") == "tree"
    for name in (PREPROCESSOR, CALIBRATOR, TREE if is_tree else WEIGHTS):
        if not (path / name).is_file():
            raise ArtifactError(f"Falta el archivo {name} en {path}")

    if is_tree and manifest.get("history") and not (path / manifest["history"]["seed"]).is_file():
        raise ArtifactError(f"Falta la base de historial {manifest['history']['seed']} en {path}")
    preprocessor = joblib.load(path / PREPROCESSOR)
    calibrator = joblib.load(path / CALIBRATOR)
    if is_tree:
        return Predictor(preprocessor, joblib.load(path / TREE), calibrator, manifest)
    blob = torch.load(path / WEIGHTS, map_location="cpu", weights_only=True)
    arch = blob["arch"]
    model = MLP(arch["n_inputs"], arch["hidden"], arch["dropout"])
    model.load_state_dict(blob["state_dict"])
    model.eval()
    return Predictor(preprocessor, model, calibrator, manifest)
