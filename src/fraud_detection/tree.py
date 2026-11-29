"""Árboles potenciados y sus variables: se ajustan sólo con entrenamiento y no guardan estado entre peticiones."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import HistGradientBoostingClassifier

from .history import columns as history_columns

MISSING = "NA"


class TreeFeatures(TransformerMixin, BaseEstimator):
    """Columnas crudas (categorías como códigos) más variables derivadas de la propia fila y frecuencias.

    Las categorías se numeran por frecuencia en entrenamiento; una categoría nueva queda como ausente.
    """

    def __init__(
        self,
        numeric: list[str],
        categorical: list[str],
        time_column: str | None = None,
        amount: str | None = None,
        same: list[str] | None = None,
        groups: list[list[str]] | None = None,
        normalized_days: list[str] | None = None,
        passthrough: list[str] | None = None,
    ):
        self.numeric = numeric
        self.categorical = categorical
        self.time_column = time_column
        self.amount = amount
        self.same = same
        self.groups = groups
        self.normalized_days = normalized_days
        self.passthrough = passthrough

    def _number(self, df: pd.DataFrame, column: str) -> np.ndarray:
        return pd.to_numeric(df[column], errors="coerce").to_numpy(dtype=np.float64, na_value=np.nan)

    def _text(self, df: pd.DataFrame, column: str) -> pd.Series:
        if column in self.numeric:  # misma representación venga de CSV (float32) o de JSON (int)
            values = pd.Series(self._number(df, column).astype(np.float32), index=df.index)
        else:
            values = df[column]
        present = values.notna()
        return values.astype(object).where(present, MISSING).astype(str)

    def _key(self, df: pd.DataFrame, columns: list[str]) -> pd.Series:
        key = self._text(df, columns[0])
        for column in columns[1:]:
            key = key + "_" + self._text(df, column)
        return key

    def fit(self, X: pd.DataFrame, y=None) -> "TreeFeatures":
        self.categories_ = {c: X[c].dropna().astype(str).value_counts().index for c in self.categorical}
        self.group_stats_ = []
        amount = pd.Series(self._number(X, self.amount), index=X.index) if self.amount else None
        for columns in self.groups or []:
            key = self._key(X, columns)
            stats = {"count": key.value_counts()}
            if amount is not None:
                grouped = amount.groupby(key).agg(["mean", "std"])
                stats["mean"], stats["std"] = grouped["mean"], grouped["std"]
            self.group_stats_.append(stats)
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        block = X[self.numeric]
        if (block.dtypes == object).any():  # una petición JSON con null: None se vuelve NaN
            block = block.to_numpy(dtype=object)
        numbers = np.asarray(block, dtype=np.float32)
        out = [numbers]
        missing = np.isnan(numbers).sum(axis=1)
        for column in self.categorical:
            values = X[column]
            codes = self.categories_[column].get_indexer(values.astype(object).where(values.notna(), None))
            codes = codes.astype(np.float32)
            codes[codes < 0] = np.nan
            out.append(codes)
            missing = missing + values.isna().to_numpy()
        if self.time_column:
            seconds = self._number(X, self.time_column)
            out += [np.floor(seconds / 3600) % 24, np.floor(seconds / 86400) % 7]
            # Día menos un contador de días: fecha del evento de origen, estable para un mismo cliente.
            out += [np.floor(seconds / 86400) - self._number(X, c).astype(np.float32) for c in getattr(self, "normalized_days", None) or []]
        if self.amount:
            out.append(self._number(X, self.amount).astype(np.float32) % 1)
        if self.same:
            a, b = (X[c] for c in self.same)
            out.append((a.notna() & b.notna() & (a.astype(object) == b.astype(object))).to_numpy())
        out.append(missing)
        amount = self._number(X, self.amount) if self.amount else None
        for columns, stats in zip(self.groups or [], self.group_stats_):
            key = self._key(X, columns)
            out.append(key.map(stats["count"]).fillna(0).to_numpy(dtype=np.float64))
            if amount is not None:
                mean = key.map(stats["mean"]).to_numpy(dtype=np.float64)
                with np.errstate(divide="ignore", invalid="ignore"):
                    ratio = amount / mean
                out += [np.where(np.isfinite(ratio), ratio, np.nan), key.map(stats["std"]).to_numpy(dtype=np.float64)]
        out += [self._number(X, c) for c in getattr(self, "passthrough", None) or []]  # historial ya calculado fuera
        return np.column_stack([np.asarray(c, dtype=np.float32) for c in out])


def build_tree(cfg: dict[str, Any], seed: int) -> tuple[TreeFeatures, HistGradientBoostingClassifier]:
    spec = cfg["tree"]
    history = spec.get("history")
    features = TreeFeatures(
        spec["numeric"],
        spec["categorical"],
        spec.get("time_column"),
        spec.get("amount"),
        spec.get("same"),
        spec.get("groups"),
        spec.get("normalized_days"),
        history_columns(history) if history else None,
    )
    # Sin parada temprana interna: partiría los datos al azar y mezclaría pasado con futuro.
    return features, HistGradientBoostingClassifier(**spec["params"], early_stopping=False, random_state=seed)
