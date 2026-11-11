"""Carga, validación, perfilado y partición de datos."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .config import load_config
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


def load_dataset(cfg: dict[str, Any]) -> pd.DataFrame:
    d = cfg["data"]
    if d["source"] == "synthetic":
        return generate_synthetic(d["n_rows"], d["fraud_rate"], cfg["seed"])
    if d["source"] == "csv":
        if not d.get("csv_path"):
            raise ValueError("data.csv_path es obligatorio cuando data.source = csv")
        return pd.read_csv(d["csv_path"])
    raise ValueError(f"data.source desconocido: {d['source']!r}")


def validate_frame(df: pd.DataFrame, cfg: dict[str, Any]) -> pd.DataFrame:
    label = cfg["data"]["label_column"]
    tcol = cfg["data"].get("time_column")
    needed = [label, *cfg["features"]["numeric"], *cfg["features"]["categorical"]]
    if cfg["split"]["strategy"] == "temporal":
        if not tcol:
            raise ValueError("split.strategy = temporal requiere data.time_column")
        needed.append(tcol)
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise ValueError(f"Faltan columnas en el dataset: {missing}")
    if df[label].isna().any():
        raise ValueError("La columna de etiqueta contiene valores nulos")
    if not set(df[label].unique()) <= {0, 1}:
        raise ValueError("La etiqueta debe ser binaria (0/1)")
    if df[label].sum() < 10:
        raise ValueError("Hay muy pocos casos positivos para entrenar y evaluar")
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
        df = df.sort_values(cfg["data"]["time_column"], kind="stable").reset_index(drop=True)
        i, j = int(len(df) * tr), int(len(df) * (tr + va))
        return df.iloc[:i].copy(), df.iloc[i:j].copy(), df.iloc[j:].copy()

    if s["strategy"] == "stratified":
        seed = cfg["seed"]
        train, rest = train_test_split(df, train_size=tr, stratify=df[label], random_state=seed)
        val, test = train_test_split(
            rest, train_size=va / (1 - tr), stratify=rest[label], random_state=seed
        )
        return train.copy(), val.copy(), test.copy()

    raise ValueError(f"split.strategy desconocido: {s['strategy']!r}")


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
