"""Historial de fraudes confirmados: misma cifra al entrenar y en la API, y confirmación por /feedback."""
import copy

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from test_tree import CONFIG, ROW

from fraud_detection import history, train
from fraud_detection.api import create_app
from fraud_detection.artifacts import load_artifact
from fraud_detection.config import load_config
from fraud_detection.data import generate_synthetic, load_dataset, validate_frame

SPEC = {"delay_days": 1, "keys": {"card": ["card"], "card_dev": ["card", "device"]}}
HISTORY = """  history:
    delay_days: 1
    keys: {card: [card], card_dev: [card, device]}
"""


def brute(keys, t, y, delay_days):
    out = []
    for i in range(len(t)):
        row = {}
        for name in keys.columns:
            seen = (keys[name] == keys[name].iloc[i]).to_numpy() & (t <= t[i] - delay_days * 86400)
            row[f"hist_{name}_known"] = seen.sum()
            row[f"hist_{name}_frauds"] = y[seen].sum()
            row[f"hist_{name}_rate"] = y[seen].mean() if seen.any() else np.nan
        out.append(row)
    return pd.DataFrame(out)


def test_offline_matches_brute_force():
    rng = np.random.default_rng(0)
    n = 400
    df = pd.DataFrame({"card": rng.integers(0, 15, n).astype(np.float32), "device": rng.choice(["a", "b", None], n),
                       "timestamp": rng.uniform(0, 10 * 86400, n).round(-3)})
    y = (rng.random(n) < 0.2).astype(int)
    keys = history.key_frame(df, SPEC, {"card", "timestamp"}, "timestamp")
    got = history.offline_features(keys, df.timestamp.to_numpy(), y, 1)
    pd.testing.assert_frame_equal(got, brute(keys, df.timestamp.to_numpy(), y, 1).astype(np.float32), check_dtype=False)


def test_normalized_day_part_and_json_text():
    df = pd.DataFrame({"D1": [np.float32(3.0)], "card": [np.float32(7.0)], "TransactionDT": [86400 * 5 + 10]})
    spec = {"delay_days": 30, "keys": {"uid": ["card", "D1n"]}}
    from_csv = history.key_frame(df, spec, {"card", "D1", "TransactionDT"}, "TransactionDT")
    from_json = history.key_frame(pd.DataFrame([{"D1": 3, "card": 7, "TransactionDT": 432010}]), spec,
                                  {"card", "D1", "TransactionDT"}, "TransactionDT")
    assert from_csv.uid[0] == from_json.uid[0] == "7.0_2.0"
    assert history.raw_columns(spec) == {"card", "D1"}


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    root = tmp_path_factory.mktemp("hist")
    df = generate_synthetic(9000, 0.06, seed=3).rename(columns={"n_tx_24h": "n1"})
    df["key"] = np.arange(len(df))
    df["card"] = df["key"] % 50
    df.drop(columns=["hour_of_day", "terminal_type"]).to_csv(root / "tx.csv", index=False)
    df.loc[df.key % 3 == 0, ["key"]].assign(device="ios").to_csv(root / "id.csv", index=False)
    text = CONFIG.format(root=root.as_posix()).replace("  params:", HISTORY + "  params:")
    (root / "c.yaml").write_text(text, encoding="utf-8")
    cfg = load_config(root / "c.yaml")
    return cfg, train.run(copy.deepcopy(cfg))


@pytest.fixture()
def client(run, tmp_path, monkeypatch):
    monkeypatch.setenv("NEXUSPAY_HISTORY_DIR", str(tmp_path / "live"))
    with TestClient(create_app(run[0]["paths"]["artifacts_dir"])) as c:
        yield c


def test_seed_store_matches_training_features(run, tmp_path):
    cfg, _ = run
    p = load_artifact(cfg["paths"]["artifacts_dir"])
    store = history.HistoryStore.open(tmp_path / "h.sqlite", p.history, cfg["paths"]["artifacts_dir"] + "/history.sqlite")
    df = validate_frame(load_dataset(cfg), cfg)
    keys = p.history_keys(df)
    offline = history.offline_features(keys, df.timestamp.to_numpy(), df.is_fraud.to_numpy(), 1)
    for i in np.linspace(0, len(df) - 1, 40).astype(int):
        online = store.features(keys.iloc[i].to_dict(), float(df.timestamp.iloc[i]))
        np.testing.assert_allclose(pd.Series(online)[offline.columns].to_numpy(dtype=float), offline.iloc[i].to_numpy(dtype=float), rtol=1e-6)
    assert offline.hist_card_frauds.max() > 0


def test_predict_returns_id_and_feedback_counts_after_delay(client, run):
    t0 = 40 * 86400  # después de todo el dataset sintético
    first = client.post("/predict", json={**ROW, "card": 999, "timestamp": t0, "transaction_id": "A-1"})
    assert first.status_code == 200 and first.json()["transaction_id"] == "A-1"
    store = client.app.state.history
    keys = {"card": "999.0", "card_dev": "999.0_NA"}
    assert store.features(keys, t0 + 2 * 86400)["hist_card_known"] == 1
    assert store.features(keys, t0 + 2 * 86400)["hist_card_frauds"] == 0
    r = client.post("/feedback", json={"transaction_id": "A-1", "is_fraud": True})
    assert r.status_code == 200
    assert store.features(keys, t0 + 2 * 86400)["hist_card_frauds"] == 1
    assert store.features(keys, t0 + 3600)["hist_card_known"] == 0  # antes de la demora no se conoce
    second = client.post("/predict", json={**ROW, "card": 999, "timestamp": t0 + 2 * 86400})
    assert second.status_code == 200 and len(second.json()["transaction_id"]) == 32


def test_feedback_errors(client):
    assert client.post("/feedback", json={"transaction_id": "nada", "is_fraud": True}).status_code == 404
    assert client.post("/feedback", json={"transaction_id": "x", "is_fraud": "si"}).status_code == 422
    assert client.post("/feedback", json={"transaction_id": "x", "is_fraud": True, "extra": 1}).status_code == 422
    assert client.post("/predict", json={**ROW, "transaction_id": ""}).status_code == 422


def test_feedback_needs_api_key(run, tmp_path, monkeypatch):
    monkeypatch.setenv("NEXUSPAY_HISTORY_DIR", str(tmp_path))
    monkeypatch.setenv("NEXUSPAY_API_KEY", "k")
    with TestClient(create_app(run[0]["paths"]["artifacts_dir"])) as c:
        assert c.post("/feedback", json={"transaction_id": "1", "is_fraud": True}).status_code == 401


def test_model_without_history_rejects_feedback(trained):
    cfg, _ = trained
    with TestClient(create_app(cfg["paths"]["artifacts_dir"])) as c:
        assert c.post("/feedback", json={"transaction_id": "1", "is_fraud": True}).status_code == 409
        assert "transaction_id" not in c.post("/predict", json=__import__("test_api").VALID).json()


def test_offline_predictor_without_history_columns(run):
    p = load_artifact(run[0]["paths"]["artifacts_dir"])
    assert 0 <= p.predict_proba(pd.DataFrame([ROW]))[0] <= 1
