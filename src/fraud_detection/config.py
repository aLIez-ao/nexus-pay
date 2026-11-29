"""Carga de configuración YAML."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def load_config(path: str | Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    if not isinstance(cfg, dict):
        raise ValueError(f"Configuración inválida en {path}")
    features = cfg.get("features", {})
    numeric = list(features.get("numeric", []))
    for item in features.get("numeric_ranges", []):
        prefix, start, end = item.get("prefix"), item.get("start"), item.get("end")
        if not isinstance(prefix, str) or not prefix or not isinstance(start, int) or not isinstance(end, int):
            raise ValueError(f"Rango numérico inválido en {path}: {item!r}")
        if start < 0 or end < start:
            raise ValueError(f"Límites de rango numérico inválidos en {path}: {item!r}")
        numeric.extend(f"{prefix}{number}" for number in range(start, end + 1))
    if len(numeric) != len(set(numeric)):
        raise ValueError(f"features.numeric contiene columnas duplicadas en {path}")
    features["numeric"] = numeric
    features.setdefault("categorical", [])
    cfg["features"] = features
    if cfg.get("tree"):
        tree = cfg["tree"]
        for kind in ("numeric", "categorical"):
            tree[kind] = [*features[kind], *tree.get(f"extra_{kind}", [])]
        columns = tree["numeric"] + tree["categorical"]
        if len(columns) != len(set(columns)):
            raise ValueError(f"tree contiene columnas duplicadas en {path}")
        spec = tree.get("history")
        if spec:
            from .history import raw_columns

            if not tree.get("time_column"):
                raise ValueError(f"tree.history requiere tree.time_column en {path}")
            if not spec.get("keys") or float(spec.get("delay_days", 0)) <= 0:
                raise ValueError(f"tree.history necesita keys y delay_days positivo en {path}")
            missing = raw_columns(spec) - set(columns)
            if missing:
                raise ValueError(f"Las llaves de tree.history usan columnas que no son entradas: {sorted(missing)}")
    return cfg


def input_columns(cfg: dict[str, Any]) -> tuple[list[str], list[str]]:
    """Columnas numéricas y categóricas que necesita algún modelo de la configuración."""
    source = cfg.get("tree") or cfg["features"]
    return list(source["numeric"]), list(source["categorical"])
