"""Carga, validación, perfilado y partición de datos."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .config import input_columns, load_config
from .schema import COUNTRIES, TERMINAL_TYPES


# --------------------------------------------------------------------------- datos
def generate_synthetic(n_rows: int = 200_000, fraud_rate: float = 0.005, seed: int = 42) -> pd.DataFrame:
    """Genera transacciones sintéticas con fraude raro y distribuciones que se traslapan.

    Sólo sirve para probar el flujo completo sin datos reales. Los resultados sobre estos
    datos NO describen el desempeño que tendría el modelo con transacciones bancarias reales.
    """
    rng = np.random.default_rng(seed)
    n = n_rows
    fraud = rng.random(n) < fraud_rate
    legit = ~fraud

    timestamp = np.sort(rng.uniform(0, 30 * 86_400, n))

    avg_amount = rng.lognormal(4.2, 0.6, n)
    ratio = np.where(fraud, rng.lognormal(0.9, 0.9, n), rng.lognormal(0.0, 0.6, n))
    amount = np.clip(np.round(avg_amount * ratio, 2), 0.5, 1_000_000)

    elapsed = np.where(fraud, rng.exponential(1_800, n), rng.exponential(21_600, n))
    n_tx = np.where(fraud, rng.poisson(5.0, n), rng.poisson(2.0, n))

    far = rng.random(n) < 0.5
    distance = np.where(fraud & far, rng.exponential(400, n), rng.exponential(15, n))
    distance = np.clip(distance, 0, 20_000)

    day_hour = np.mod(np.round(rng.normal(14, 4, n)), 24)
    night = fraud & (rng.random(n) < 0.4)
    hour = np.where(night, rng.integers(0, 6, n), day_hour).astype(int)

    def draw(categories, p_legit, p_fraud):
        idx_l = rng.choice(len(categories), size=n, p=p_legit)
        idx_f = rng.choice(len(categories), size=n, p=p_fraud)
        return np.asarray(categories, dtype=object)[np.where(fraud, idx_f, idx_l)]

    terminal = draw(TERMINAL_TYPES, [0.45, 0.08, 0.22, 0.25], [0.12, 0.08, 0.75, 0.05])
    country = draw(COUNTRIES, [0.93, 0.05, 0.02], [0.60, 0.15, 0.25])

    _ = legit  # (solo por claridad al leer)
    return pd.DataFrame(
        {
            "timestamp": timestamp,
            "amount": amount,
            "elapsed_seconds": elapsed,
            "n_tx_24h": n_tx.astype(int),
            "avg_amount_30d": avg_amount,
            "distance_from_home_km": distance,
            "hour_of_day": hour,
            "terminal_type": terminal,
            "country": country,
            "is_fraud": fraud.astype(int),
        }
    )


def _read_csv(path: str, usecols: list[str], numeric: list[str]) -> pd.DataFrame:
    """Lee las numéricas directamente como float32 (la mitad de memoria que float64)."""
    try:
        return pd.read_csv(path, usecols=usecols, dtype={c: np.float32 for c in numeric if c in usecols})
    except ValueError:  # hay texto en una numérica: validate_frame indica en cuál columna
        return pd.read_csv(path, usecols=usecols)


def load_dataset(cfg: dict[str, Any]) -> pd.DataFrame:
    d = cfg["data"]
    if d["source"] == "synthetic":
        return generate_synthetic(d["n_rows"], d["fraud_rate"], cfg["seed"])
    if d["source"] == "csv":
        if not d.get("csv_path"):
            raise ValueError("data.csv_path es obligatorio cuando data.source = csv")
        numeric, categorical = input_columns(cfg)
        feature_columns = [*numeric, *categorical]
        required = set(feature_columns) | {d["label_column"]}
        if d.get("time_column"):
            required.add(d["time_column"])
        transaction_header = list(pd.read_csv(d["csv_path"], nrows=0).columns)
        identity_path = d.get("identity_csv_path")
        if identity_path:
            key = d.get("join_key", "TransactionID")
            identity_header = list(pd.read_csv(identity_path, nrows=0).columns)
            if key not in transaction_header or key not in identity_header:
                raise ValueError(f"La columna de unión {key!r} debe existir en ambas tablas")
            transaction_names, identity_names = set(transaction_header), set(identity_header)
            missing = required - transaction_names - identity_names
            if missing:
                raise ValueError(f"Faltan columnas requeridas en las tablas CSV: {sorted(missing)}")
            transaction_usecols = [c for c in transaction_header if c in required or c == key]
            identity_required = (required - transaction_names) | {key}
            identity_usecols = [c for c in identity_header if c in identity_required]
            transactions = _read_csv(d["csv_path"], transaction_usecols, numeric)
            identity = _read_csv(identity_path, identity_usecols, numeric)
            for name, frame in (("transacciones", transactions), ("identidad", identity)):
                if frame[key].duplicated().any():
                    raise ValueError(f"La columna de unión {key!r} contiene duplicados en {name}")
            merged = transactions.merge(identity, on=key, how="left", validate="one_to_one")
            keep_key = key in required or bool((cfg.get("tree") or {}).get("history"))  # identifica la base de historial
            return merged if keep_key else merged.drop(columns=[key])
        missing = required - set(transaction_header)
        if missing:
            raise ValueError(f"Faltan columnas requeridas en el CSV: {sorted(missing)}")
        usecols = [c for c in transaction_header if c in required]
        return _read_csv(d["csv_path"], usecols, numeric)
    raise ValueError(f"data.source desconocido: {d['source']!r}")


def validate_frame(df: pd.DataFrame, cfg: dict[str, Any]) -> pd.DataFrame:
    label = cfg["data"]["label_column"]
    tcol = cfg["data"].get("time_column")
    numeric, categorical = input_columns(cfg)
    needed = [label, *numeric, *categorical]
    if cfg["split"]["strategy"] == "temporal":
        if not tcol:
            raise ValueError("split.strategy = temporal requiere data.time_column")
        needed.append(tcol)
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise ValueError(f"Faltan columnas en el dataset: {missing}")
    feature_columns = [*numeric, *categorical]
    if label in feature_columns:
        raise ValueError("La etiqueta no puede aparecer entre las características")
    if len(feature_columns) != len(set(feature_columns)):
        raise ValueError("Hay columnas repetidas entre las características")
    df = df.copy(deep=False)  # no modifica el original: cada columna se reemplaza, no se escribe en sitio
    labels = pd.to_numeric(df[label], errors="coerce")
    if (df[label].notna() & labels.isna()).any():
        raise ValueError(f"La columna de etiqueta {label!r} contiene valores no numéricos")
    if labels.isna().any():
        raise ValueError("La columna de etiqueta contiene valores nulos")
    if not set(labels.unique()) <= {0, 1}:
        raise ValueError("La etiqueta debe ser binaria (0/1)")
    if labels.sum() < 10:
        raise ValueError("Hay muy pocos casos positivos para entrenar y evaluar")
    df[label] = labels.astype(np.int8)
    numeric_columns = list(dict.fromkeys([*numeric, *([tcol] if tcol else [])]))
    updated = {}
    for column in numeric_columns:
        converted = pd.to_numeric(df[column], errors="coerce")
        invalid = df[column].notna() & converted.isna()
        if invalid.any():
            raise ValueError(f"La columna numérica {column!r} contiene valores no numéricos")
        if np.isinf(converted.to_numpy(dtype=np.float64, na_value=np.nan)).any():
            converted = converted.replace([np.inf, -np.inf], np.nan)
        if column in numeric:
            converted = converted.astype(np.float32)
        updated[column] = converted
    others = [c for c in df.columns if c not in updated]
    df = pd.concat([df[others], pd.DataFrame(updated, index=df.index)], axis=1)[list(df.columns)]
    if tcol and df[tcol].isna().any():
        raise ValueError(f"La columna temporal {tcol!r} contiene valores nulos o no numéricos")
    for column in cfg["features"].get("log_transform", []):
        if column not in cfg["features"]["numeric"]:
            raise ValueError(f"La columna log_transform {column!r} no está en features.numeric")
        if (df[column].dropna() < 0).any():
            raise ValueError(f"La columna {column!r} tiene valores negativos incompatibles con log1p")
    return df


def profile(df: pd.DataFrame, cfg: dict[str, Any]) -> dict[str, Any]:
    """Perfilado básico de calidad (Fase 1)."""
    label = cfg["data"]["label_column"]
    cats = cfg["features"]["categorical"]
    return {
        "rows": int(len(df)),
        "columns": list(df.columns),
        "dtypes": {c: str(t) for c, t in df.dtypes.items()},
        "missing_by_column": {c: int(v) for c, v in df.isna().sum().items() if v},
        "duplicated_rows": int(df.duplicated().sum()),
        "fraud_rate": float(df[label].mean()),
        "numeric_summary": df[cfg["features"]["numeric"]].describe().round(4).to_dict(),
        "categorical_cardinality": {c: int(df[c].nunique()) for c in cats},
    }


# ------------------------------------------------------------------------ particiones
def split_dataset(df: pd.DataFrame, cfg: dict[str, Any]):
    """Devuelve (train, val, test) sin mezclar el futuro con el pasado en modo temporal."""
    s = cfg["split"]
    label = cfg["data"]["label_column"]
    tr, va = s["train_frac"], s["val_frac"]
    if tr <= 0 or va <= 0 or tr + va >= 1:
        raise ValueError("train_frac y val_frac deben ser positivos y sumar menos de 1")

    if s["strategy"] == "temporal":
        time_column = cfg["data"]["time_column"]
        df = df.sort_values(time_column, kind="stable").reset_index(drop=True)
        # Keep all rows with the same timestamp in one partition.
        group_sizes = df.groupby(time_column, sort=True, dropna=False).size().to_numpy()
        group_ends = np.cumsum(group_sizes)
        i_group = min(int(np.searchsorted(group_ends, len(df) * tr, side="left")), len(group_ends) - 2)
        j_group = min(
            int(np.searchsorted(group_ends, len(df) * (tr + va), side="left")), len(group_ends) - 1
        )
        i = int(group_ends[i_group])
        j = int(group_ends[max(i_group + 1, j_group)])
        if i <= 0 or j <= i or j >= len(df):
            raise ValueError("La partición temporal no produjo tres segmentos no vacíos")
        return df.iloc[:i].copy(), df.iloc[i:j].copy(), df.iloc[j:].copy()

    if s["strategy"] == "stratified":
        seed = cfg["seed"]
        train, rest = train_test_split(df, train_size=tr, stratify=df[label], random_state=seed)
        val, test = train_test_split(
            rest, train_size=va / (1 - tr), stratify=rest[label], random_state=seed
        )
        return train.copy(), val.copy(), test.copy()

    raise ValueError(f"split.strategy desconocido: {s['strategy']!r}")


def split_validation(val: pd.DataFrame, cfg: dict[str, Any]):
    """Devuelve (época, calibración, umbral): tercios temporales consecutivos, o la misma validación tres veces."""
    if not cfg["split"].get("split_validation"):
        return val, val, val
    a, b = len(val) // 3, 2 * len(val) // 3
    return val.iloc[:a], val.iloc[a:b], val.iloc[b:]


def split_summary(parts: dict[str, pd.DataFrame], cfg: dict[str, Any]) -> dict[str, Any]:
    label = cfg["data"]["label_column"]
    tcol = cfg["data"].get("time_column")
    out = {}
    for name, part in parts.items():
        info = {
            "rows": int(len(part)),
            "frauds": int(part[label].sum()),
            "fraud_rate": float(part[label].mean()),
        }
        if tcol and tcol in part:
            info["time_min"] = float(part[tcol].min())
            info["time_max"] = float(part[tcol].max())
        out[name] = info
    return out


# ------------------------------------------------------------------------------- CLI
def main(argv: list[str] | None = None) -> None:
    """`nexus-prepare`: genera/valida los datos y escribe las particiones reproducibles."""
    ap = argparse.ArgumentParser(description="Prepara datos y particiones train/val/test")
    ap.add_argument("--config", default="configs/default.yaml")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    df = validate_frame(load_dataset(cfg), cfg)
    train, val, test = split_dataset(df, cfg)
    parts = {"train": train, "val": val, "test": test}

    out = Path(cfg["paths"]["processed_dir"])
    out.mkdir(parents=True, exist_ok=True)
    for name, part in parts.items():
        part.to_csv(out / f"{name}.csv", index=False)
    meta = {"profile": profile(df, cfg), "splits": split_summary(parts, cfg), "seed": cfg["seed"]}
    (out / "split_manifest.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    for name, info in meta["splits"].items():
        print(f"{name:>5}: {info['rows']:>8} filas, {info['frauds']:>5} fraudes ({info['fraud_rate']:.3%})")
    print(f"Particiones escritas en {out}/")


if __name__ == "__main__":
    main()
