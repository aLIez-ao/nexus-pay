from pathlib import Path

import pytest

from fraud_detection import train
from fraud_detection.config import load_config

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def base_cfg():
    return load_config(ROOT / "configs" / "default.yaml")


@pytest.fixture(scope="session")
def trained(tmp_path_factory, base_cfg):
    """Entrena un modelo diminuto sobre datos sintéticos, en un directorio temporal."""
    root = tmp_path_factory.mktemp("run")
    cfg = {k: (dict(v) if isinstance(v, dict) else v) for k, v in base_cfg.items()}
    cfg["data"].update(n_rows=12_000, fraud_rate=0.03)
    cfg["model"].update(max_epochs=4, hidden=[16, 8], patience=2)
    cfg["paths"] = {
        "artifacts_dir": str(root / "artifact"),
        "reports_dir": str(root / "reports"),
        "processed_dir": str(root / "processed"),
    }
    summary = train.run(cfg)
    return cfg, summary
