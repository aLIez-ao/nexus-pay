"""Ruta completa de un CSV con identidad, árboles y validación separada."""
import copy
import json

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from fraud_detection import train
from fraud_detection.api import MAX_BODY_BYTES, create_app
from fraud_detection.artifacts import MANIFEST, load_artifact
from fraud_detection.config import load_config
from fraud_detection.data import generate_synthetic, load_dataset, split_dataset, split_validation, validate_frame
from fraud_detection.tree import TreeFeatures

CONFIG = """
model_version: t
seed: 1
paths: {{artifacts_dir: '{root}/a', reports_dir: '{root}/r', processed_dir: '{root}/p'}}
data: {{source: csv, csv_path: '{root}/tx.csv', identity_csv_path: '{root}/id.csv', join_key: key,
       label_column: is_fraud, time_column: timestamp}}
split: {{strategy: temporal, train_frac: 0.7, val_frac: 0.15, split_validation: true}}
features:
  numeric: [amount, elapsed_seconds]
  numeric_ranges: [{{prefix: n, start: 1, end: 1}}]
  categorical: [country]
  log_transform: [amount]
  clip: 20
tree:
  serve: tree
  extra_numeric: [card]
  extra_categorical: [device]
  time_column: timestamp
  amount: amount
  same: [country, device]
  groups: [[card], [card, device]]
  params: {{max_iter: 20, max_leaf_nodes: 7}}
baseline: {{max_iter: 200}}
model: {{hidden: [8], dropout: 0.1, learning_rate: 0.01, weight_decay: 0.0, batch_size: 256, max_epochs: 2,
        patience: 1, pos_weight: auto}}
threshold: {{strategy: min_recall, min_recall: 0.5, cost_fn: 10.0, cost_fp: 1.0}}
"""
ROW = {"amount": 50, "elapsed_seconds": 10.5, "n1": 2, "card": 7, "timestamp": 90000, "country": "MX", "device": None}


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    root = tmp_path_factory.mktemp("csv")
    df = generate_synthetic(9000, 0.06, seed=3).rename(columns={"n_tx_24h": "n1"})
    df["key"] = np.arange(len(df))
    df["card"] = df["key"] % 50
    df.drop(columns=["hour_of_day", "terminal_type"]).to_csv(root / "tx.csv", index=False)
    df.loc[df.key % 3 == 0, ["key"]].assign(device="ios").to_csv(root / "id.csv", index=False)
    (root / "c.yaml").write_text(CONFIG.format(root=root.as_posix()), encoding="utf-8")
    cfg = load_config(root / "c.yaml")
    return cfg, train.run(copy.deepcopy(cfg))


@pytest.fixture(scope="module")
def client(run):
    with TestClient(create_app(run[0]["paths"]["artifacts_dir"])) as c:
        yield c


def test_join_keeps_every_transaction_and_uses_float32(run):
    df = validate_frame(load_dataset(run[0]), run[0])
    assert len(df) == 9000 and df["device"].notna().sum() == 3000 and "key" not in df
    assert df["card"].dtype == np.float32


def test_text_in_numeric_column_names_the_column(run, tmp_path):
    cfg = copy.deepcopy(run[0])
    bad = pd.read_csv(cfg["data"]["csv_path"]).astype({"card": object})
    bad.loc[0, "card"] = "x"
    cfg["data"]["csv_path"] = str(tmp_path / "bad.csv")
    bad.to_csv(cfg["data"]["csv_path"], index=False)
    with pytest.raises(ValueError, match="card"):
        validate_frame(load_dataset(cfg), cfg)


def test_validation_parts_are_ordered_and_disjoint(run):
    cfg, _ = run
    _, val, _ = split_dataset(validate_frame(load_dataset(cfg), cfg), cfg)
    parts = split_validation(val, cfg)
    assert sum(map(len, parts)) == len(val)
    assert parts[0].timestamp.max() <= parts[1].timestamp.min() and parts[1].timestamp.max() <= parts[2].timestamp.min()


def test_tree_is_served_and_matches_offline(run, client):
    cfg, summary = run
    assert summary["served_model"] == "tree" and set(summary["results"]) == {"baseline", "mlp", "tree"}
    offline = load_artifact(cfg["paths"]["artifacts_dir"]).predict_proba(pd.DataFrame([ROW]))[0]
    r = client.post("/predict", json=ROW)
    assert r.status_code == 200 and r.json()["fraud_probability"] == pytest.approx(offline)
    assert r.json()["out_of_range"] == []


def test_same_row_scores_equal_from_csv_and_json(run):
    """El tipo de dato no debe cambiar las frecuencias por tarjeta (7 frente a 7.0)."""
    cfg, _ = run
    p = load_artifact(cfg["paths"]["artifacts_dir"])
    df = validate_frame(load_dataset(cfg), cfg).head(20)[p.feature_columns]
    for i, row in enumerate(json.loads(df.to_json(orient="records", double_precision=15))):
        row["card"] = int(row["card"])
        np.testing.assert_allclose(
            p.preprocessor.transform(pd.DataFrame([row])), p.preprocessor.transform(df.iloc[[i]]), rtol=1e-5
        )


def test_all_null_row_is_scored(client):
    assert client.post("/predict", json=dict.fromkeys(ROW)).status_code == 200


def test_new_category_and_group_do_not_break():
    df = pd.DataFrame({"a": [1.0, 2.0], "c": ["x", "y"]})
    t = TreeFeatures(["a"], ["c"], groups=[["a", "c"]], amount="a").fit(df)
    out = t.transform(pd.DataFrame({"a": [9.0], "c": ["z"]}))
    assert np.isnan(out[0, 1]) and not np.isinf(out).any()


def test_far_out_of_range_goes_to_review(client):
    r = client.post("/predict", json={**ROW, "card": 1e9})
    assert r.status_code == 200 and r.json()["out_of_range"] == ["card"] and r.json()["decision"] == "review"


@pytest.mark.parametrize("value", ["7", True])
def test_wrong_types_are_rejected(client, value):
    assert client.post("/predict", json={**ROW, "card": value}).status_code == 422


def test_hostile_bodies(client):
    assert client.post("/predict", content="[" * 200_000).status_code == 422
    assert client.post("/predict", content=b" " * (MAX_BODY_BYTES + 1)).status_code == 413
    assert client.post("/predict", content=(b" " * 65536 for _ in range(8))).status_code == 413


def test_api_key(run, monkeypatch):
    monkeypatch.setenv("NEXUSPAY_API_KEY", "llave-ñ")
    with TestClient(create_app(run[0]["paths"]["artifacts_dir"])) as c:
        assert c.get("/health").status_code == 200
        assert c.post("/predict", json=ROW).status_code == 401
        assert c.post("/predict", json=ROW, headers={"X-API-Key": "mala"}).status_code == 401
        monkeypatch.setenv("NEXUSPAY_API_KEY", "prueba")
    with TestClient(create_app(run[0]["paths"]["artifacts_dir"])) as c:
        assert c.post("/predict", json=ROW, headers={"X-API-Key": "prueba"}).status_code == 200


def test_bad_schema_is_reported_by_health(run, tmp_path):
    import shutil

    art = tmp_path / "a"
    shutil.copytree(run[0]["paths"]["artifacts_dir"], art)
    m = json.loads((art / MANIFEST).read_text(encoding="utf-8"))
    m["features"]["numeric"][0] = m["features"]["columns"][0] = "no-valido"
    (art / MANIFEST).write_text(json.dumps(m), encoding="utf-8")
    with TestClient(create_app(art)) as c:
        assert c.get("/health").status_code == 503 and c.post("/predict", json=ROW).status_code == 503


def test_skip_if_exists(run, tmp_path, monkeypatch, capsys):
    import yaml

    path = tmp_path / "c.yaml"
    cfg = copy.deepcopy(run[0])
    cfg.pop("tree")
    cfg["features"].pop("numeric_ranges")
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    monkeypatch.setattr(train, "run", lambda *_: pytest.fail("no debía entrenar"))
    train.main(["--config", str(path), "--skip-if-exists"])
    assert "no se vuelve a entrenar" in capsys.readouterr().out
