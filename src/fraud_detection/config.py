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
    return cfg
