"""Preprocesamiento: se ajusta sólo con entrenamiento y se guarda junto al modelo."""
from __future__ import annotations

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler


def build_preprocessor(
    numeric: list[str], categorical: list[str], log_transform: list[str] | None = None
) -> ColumnTransformer:
    log_cols = [c for c in (log_transform or []) if c in numeric]
    plain_cols = [c for c in numeric if c not in log_cols]

    transformers = []
    if plain_cols:
        transformers.append(
            (
                "num",
                Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]),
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
                        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                categorical,
            )
        )
    return ColumnTransformer(transformers, remainder="drop", verbose_feature_names_out=False)
