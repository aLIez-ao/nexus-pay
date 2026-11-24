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

from .model import MLP, predict_proba
from .schema import SCHEMA_VERSION

MANIFEST = "manifest.json"
PREPROCESSOR = "preprocessor.joblib"
CALIBRATOR = "calibrator.joblib"
WEIGHTS = "model.pt"


class ArtifactError(RuntimeError):
    """El artefacto falta, está incompleto o es incompatible con el código actual."""


class Predictor:
    """Aplica exactamente las mismas transformaciones que el entrenamiento."""

    def __init__(self, preprocessor, model: MLP, calibrator, manifest: dict[str, Any]):
        self.preprocessor = preprocessor
        self.model = model
        self.calibrator = calibrator
        self.manifest = manifest
        self.threshold = float(manifest["threshold"])
        self.version = str(manifest["model_version"])
        self.feature_columns = list(manifest["features"]["columns"])

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        X = self.preprocessor.transform(df[self.feature_columns])
        return self.calibrator.predict(predict_proba(self.model, X))

    def decide(self, probability: float) -> str:
        return "review" if probability >= self.threshold else "legitimate"


def save_artifact(
    out_dir: str | Path,
    *,
    preprocessor,
    model: MLP,
    calibrator,
    threshold: float,
    cfg: dict[str, Any],
    extra: dict[str, Any],
) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    joblib.dump(preprocessor, out / PREPROCESSOR)
    joblib.dump(calibrator, out / CALIBRATOR)
    arch = {
        "n_inputs": int(model.net[0].in_features),
        "hidden": list(cfg["model"]["hidden"]),
        "dropout": float(cfg["model"]["dropout"]),
    }
    torch.save({"state_dict": model.state_dict(), "arch": arch}, out / WEIGHTS)

    manifest = {
        "model_version": cfg["model_version"],
        "schema_version": SCHEMA_VERSION,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "seed": cfg["seed"],
        "threshold": float(threshold),
        "threshold_strategy": cfg["threshold"],
        "calibration": "platt (ajustada sólo con validación)",
        "features": {
            "numeric": list(cfg["features"]["numeric"]),
            "categorical": list(cfg["features"]["categorical"]),
            "log_transform": list(cfg["features"].get("log_transform", [])),
            "clip": cfg["features"].get("clip"),
            "columns": list(cfg["features"]["numeric"]) + list(cfg["features"]["categorical"]),
        },
        "architecture": arch,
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

    for name in (PREPROCESSOR, CALIBRATOR, WEIGHTS):
        if not (path / name).is_file():
            raise ArtifactError(f"Falta el archivo {name} en {path}")

    preprocessor = joblib.load(path / PREPROCESSOR)
    calibrator = joblib.load(path / CALIBRATOR)
    blob = torch.load(path / WEIGHTS, map_location="cpu", weights_only=True)
    arch = blob["arch"]
    model = MLP(arch["n_inputs"], arch["hidden"], arch["dropout"])
    model.load_state_dict(blob["state_dict"])
    model.eval()
    return Predictor(preprocessor, model, calibrator, manifest)
