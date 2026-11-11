import json
import shutil

import numpy as np
import pytest

from fraud_detection.artifacts import MANIFEST, ArtifactError, load_artifact
from fraud_detection.data import generate_synthetic


def test_artifact_roundtrip_is_deterministic(trained):
    cfg, _ = trained
    p1 = load_artifact(cfg["paths"]["artifacts_dir"])
    p2 = load_artifact(cfg["paths"]["artifacts_dir"])
    df = generate_synthetic(200, 0.1, seed=11).drop(columns=["timestamp", "is_fraud"])
    a, b = p1.predict_proba(df), p2.predict_proba(df)
    np.testing.assert_allclose(a, b)
    assert ((a >= 0) & (a <= 1)).all()


def test_manifest_contents(trained):
    cfg, _ = trained
    m = json.loads((__import__("pathlib").Path(cfg["paths"]["artifacts_dir"]) / MANIFEST).read_text())
    for key in ("model_version", "schema_version", "threshold", "features", "libraries", "metrics_test", "seed"):
        assert key in m
    assert m["data"]["synthetic"] is True


def test_missing_artifact_raises(tmp_path):
    with pytest.raises(ArtifactError):
        load_artifact(tmp_path)


def test_incompatible_schema_is_rejected(trained, tmp_path):
    cfg, _ = trained
    copy = tmp_path / "art"
    shutil.copytree(cfg["paths"]["artifacts_dir"], copy)
    m = json.loads((copy / MANIFEST).read_text())
    m["schema_version"] = "999"
    (copy / MANIFEST).write_text(json.dumps(m))
    with pytest.raises(ArtifactError, match="esquema"):
        load_artifact(copy)


def test_decision_uses_stored_threshold(trained):
    cfg, _ = trained
    p = load_artifact(cfg["paths"]["artifacts_dir"])
    assert p.decide(p.threshold) == "review"
    assert p.decide(max(p.threshold - 1e-6, 0.0)) == "legitimate" or p.threshold == 0.0


def test_training_summary_has_both_models(trained):
    _, s = trained
    assert {"baseline", "mlp"} <= set(s["results"])
    for r in s["results"].values():
        assert r["test"]["n_fraud"] > 0
    assert isinstance(s["mlp_beats_baseline_on_test_pr_auc"], bool)
