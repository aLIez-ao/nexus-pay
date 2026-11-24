"""Preprocesamiento: se ajusta sólo con entrenamiento y se guarda junto al modelo."""
from __future__ import annotations

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler


def _as_float32(values):
    """Reduce the dense training matrix footprint for wide transaction tables."""
    return np.asarray(values, dtype=np.float32)


def _clip(values, limit):
    """Acota valores ya estandarizados para que un extremo no domine el puntaje."""
    return np.clip(values, -limit, limit)


def build_preprocessor(
    numeric: list[str],
    categorical: list[str],
    log_transform: list[str] | None = None,
    clip: float | None = None,
) -> ColumnTransformer:
    """`clip`: máximo de desviaciones estándar de las numéricas tras escalar (None = sin cota)."""
    if clip is not None and not (np.isfinite(clip) and clip > 0):
        raise ValueError("features.clip debe ser un número positivo o null")
    tail = [("float32", FunctionTransformer(_as_float32, validate=False, feature_names_out="one-to-one"))]
    if clip is not None:
        tail.insert(
            0, ("clip", FunctionTransformer(_clip, kw_args={"limit": float(clip)}, feature_names_out="one-to-one"))
        )

    log_cols = [c for c in (log_transform or []) if c in numeric]
    plain_cols = [c for c in numeric if c not in log_cols]

    transformers = []
    if plain_cols:
        transformers.append(
            (
                "num",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                        *tail,
                    ]
                ),
                plain_cols,
            )
        )
    if log_cols:
        transformers.append(
            (
                "log",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        ("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
                        ("scaler", StandardScaler()),
                        *tail,
                    ]
                ),
                log_cols,
            )
        )
    if categorical:
        transformers.append(
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float32)),
                    ]
                ),
                categorical,
            )
        )
    return ColumnTransformer(transformers, remainder="drop", verbose_feature_names_out=False)
