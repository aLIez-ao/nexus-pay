"""Fraudes ya confirmados de un mismo cliente aproximado, conocidos sólo tras una demora.

Un fraude previo cuenta para la transacción `i` sólo si ocurrió al menos `delay_days` antes
(`t_j + demora <= t_i`), como un contracargo que tarda en confirmarse. Al entrenar se calcula de forma
vectorizada con las etiquetas del dataset; en la API, con una base SQLite que guarda cada transacción
evaluada y las confirmaciones que envía el banco. Ambas rutas deben dar el mismo valor.
"""
from __future__ import annotations

import os
import sqlite3
import threading
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

MISSING = "NA"
SEED_FILE = "history.sqlite"
STATS = ("known", "frauds", "rate")


def columns(spec: dict[str, Any]) -> list[str]:
    """Nombres de las variables de historial, en el orden en que entran al modelo."""
    return [f"hist_{name}_{stat}" for name in spec["keys"] for stat in STATS]


def raw_columns(spec: dict[str, Any]) -> set[str]:
    """Columnas de entrada que necesitan las llaves (una columna `D1n` necesita `D1`)."""
    return {spec_part(part)[0] for parts in spec["keys"].values() for part in parts}


def spec_part(part: str) -> tuple[str, bool]:
    """`D1n` es el día de la transacción menos `D1`: la fecha, estable por cliente, del evento de origen."""
    if part.endswith("n") and part[:-1].startswith("D") and part[1:-1].isdigit():
        return part[:-1], True
    return part, False


def _numbers(values: pd.Series) -> np.ndarray:
    return pd.to_numeric(values, errors="coerce").to_numpy(dtype=np.float64, na_value=np.nan)


def _text(values: pd.Series, numeric: bool) -> pd.Series:
    """Misma representación venga el valor de un CSV (float32) o de JSON (int o float)."""
    if numeric:
        values = pd.Series(_numbers(values).astype(np.float32), index=values.index)
    present = values.notna()
    return values.astype(object).where(present, MISSING).astype(str)


def key_frame(df: pd.DataFrame, spec: dict[str, Any], numeric: set[str], time_column: str) -> pd.DataFrame:
    day = np.floor(_numbers(df[time_column]) / 86400)
    out = {}
    for name, parts in spec["keys"].items():
        key = None
        for part in parts:
            column, normalized = spec_part(part)
            if normalized:
                text = _text(pd.Series(day - _numbers(df[column]).astype(np.float32), index=df.index), True)
            else:
                text = _text(df[column], column in numeric)
            key = text if key is None else key + "_" + text
        out[name] = key
    return pd.DataFrame(out, index=df.index)


def _stats(name: str, known: np.ndarray, frauds: np.ndarray) -> dict[str, np.ndarray]:
    known = np.asarray(known, dtype=np.float64)
    frauds = np.asarray(frauds, dtype=np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        rate = np.where(known > 0, frauds / known, np.nan)
    return {f"hist_{name}_known": known, f"hist_{name}_frauds": frauds, f"hist_{name}_rate": rate}


def offline_features(keys: pd.DataFrame, t: np.ndarray, y: np.ndarray, delay_days: float) -> pd.DataFrame:
    """Para cada fila, transacciones y fraudes del mismo grupo con `t_j <= t_i - demora`."""
    if delay_days <= 0:
        raise ValueError("history.delay_days debe ser positivo")
    t = np.asarray(t, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    delay = float(delay_days) * 86400
    out: dict[str, np.ndarray] = {}
    for name in keys.columns:
        code = pd.factorize(keys[name])[0].astype(np.float64)
        order = np.lexsort((t, code))
        # Una sola clave ordenable por (grupo, tiempo); la escala separa grupos sin perder precisión.
        offset = t - t.min()
        scale = float(offset.max()) + delay + 1.0
        v = code[order] * scale + offset[order]
        start = np.searchsorted(v, code[order] * scale, "left")
        known_end = np.maximum(np.searchsorted(v, v - delay, "right"), start)
        cumulative = np.concatenate([[0.0], np.cumsum(y[order])])
        stats = _stats(name, known_end - start, cumulative[known_end] - cumulative[start])
        inverse = np.empty_like(order)
        inverse[order] = np.arange(len(order))
        out.update({k: v[inverse] for k, v in stats.items()})
    return pd.DataFrame(out, index=keys.index).astype(np.float32)


def empty_features(spec: dict[str, Any]) -> dict[str, float]:
    """Cliente sin historial: lo mismo que ve el modelo para la primera transacción de un grupo."""
    return {c: (np.nan if c.endswith("_rate") else 0.0) for c in columns(spec)}


class HistoryStore:
    """Base SQLite compartida por los procesos de la API (modo WAL)."""

    def __init__(self, path: str | Path, spec: dict[str, Any]):
        self.path = Path(path)
        self.names = list(spec["keys"])
        self.delay = float(spec["delay_days"]) * 86400
        self._local = threading.local()
        if not self.path.is_file():
            raise FileNotFoundError(self.path)

    @staticmethod
    def create(path: str | Path, spec: dict[str, Any], ids, t, keys: pd.DataFrame, y) -> Path:
        """Crea la base inicial con transacciones ya etiquetadas."""
        path = Path(path)
        path.unlink(missing_ok=True)
        names = list(spec["keys"])
        con = sqlite3.connect(path)
        try:
            cols = ", ".join(f"k{i} TEXT NOT NULL" for i in range(len(names)))
            con.execute(f"CREATE TABLE tx (id TEXT PRIMARY KEY, t REAL NOT NULL, fraud INTEGER NOT NULL, {cols})")
            rows = zip(
                (str(i) for i in ids),
                np.asarray(t, dtype=np.float64).tolist(),
                np.asarray(y, dtype=np.int64).tolist(),
                *(keys[n].tolist() for n in names),
            )
            marks = ", ".join("?" * (3 + len(names)))
            con.executemany(f"INSERT INTO tx VALUES ({marks})", rows)
            for i in range(len(names)):
                con.execute(f"CREATE INDEX ix_k{i} ON tx (k{i}, t)")
            con.commit()
            con.execute("VACUUM")
        finally:
            con.close()
        return path

    @classmethod
    def open(cls, path: str | Path, spec: dict[str, Any], seed: str | Path) -> "HistoryStore":
        """Abre la base de trabajo; si no existe, la inicia con una copia de la base del artefacto."""
        path = Path(path)
        if not path.is_file():
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
            src = sqlite3.connect(seed)
            dst = sqlite3.connect(tmp)
            try:
                src.backup(dst)
            finally:
                src.close()
                dst.close()
            try:
                os.link(tmp, path)  # atómico y sin sobrescribir si otro proceso se adelantó
            except FileExistsError:
                pass
            finally:
                tmp.unlink(missing_ok=True)
        return cls(path, spec)

    def _con(self) -> sqlite3.Connection:
        con = getattr(self._local, "con", None)
        if con is None:
            con = sqlite3.connect(self.path, timeout=30, isolation_level=None)
            con.execute("PRAGMA journal_mode=WAL")
            con.execute("PRAGMA busy_timeout=30000")
            self._local.con = con
        return con

    def features(self, keys: dict[str, str], t: float | None) -> dict[str, float]:
        if t is None or not np.isfinite(t):
            return {}
        out: dict[str, float] = {}
        con = self._con()
        for i, name in enumerate(self.names):
            known, frauds = con.execute(
                f"SELECT COUNT(*), COALESCE(SUM(fraud), 0) FROM tx WHERE k{i} = ? AND t <= ?",
                (keys[name], float(t) - self.delay),
            ).fetchone()
            out.update({k: float(v[0]) for k, v in _stats(name, [known], [frauds]).items()})
        return out

    def record(self, tx_id: str, t: float, keys: dict[str, str]) -> bool:
        """Guarda una transacción evaluada como no confirmada; un identificador repetido no la duplica."""
        marks = ", ".join("?" * (3 + len(self.names)))
        cur = self._con().execute(
            f"INSERT OR IGNORE INTO tx VALUES ({marks})", (tx_id, float(t), 0, *(keys[n] for n in self.names))
        )
        return cur.rowcount == 1

    def label(self, tx_id: str, fraud: bool) -> bool:
        cur = self._con().execute("UPDATE tx SET fraud = ? WHERE id = ?", (int(fraud), tx_id))
        return cur.rowcount == 1
