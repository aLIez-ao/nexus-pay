import json

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from fraud_detection import train
from fraud_detection.api import create_app
from fraud_detection.artifacts import load_artifact
from fraud_detection.schema import Transaction

VALID = Transaction.model_config["json_schema_extra"]["example"]


@pytest.fixture(scope="module")
def client(trained):
    cfg, _ = trained
    with TestClient(create_app(cfg["paths"]["artifacts_dir"])) as c:
        yield c


def test_health_ok(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_predict_valid_request(client):
    r = client.post("/predict", json=VALID)
    assert r.status_code == 200
    body = r.json()
    assert set(body) == {"fraud_probability", "decision", "model_version", "out_of_range"}
    assert 0 <= body["fraud_probability"] <= 1
    assert body["decision"] in {"legitimate", "review"}


def test_predict_matches_offline_pipeline(trained, client):
    cfg, _ = trained
    predictor = load_artifact(cfg["paths"]["artifacts_dir"])
    offline = float(predictor.predict_proba(pd.DataFrame([VALID]))[0])
    body = client.post("/predict", json=VALID).json()
    assert body["fraud_probability"] == pytest.approx(offline)
    assert body["decision"] == predictor.decide(offline)


@pytest.mark.parametrize(
    "change, field",
    [
        ({"amount": -5}, "amount"),
        ({"amount": "mucho"}, "amount"),
        ({"hour_of_day": 25}, "hour_of_day"),
        ({"terminal_type": "fax"}, "terminal_type"),
        ({"country": "FR"}, "country"),
        ({"n_tx_24h": 1.5}, "n_tx_24h"),
    ],
)
def test_invalid_values_get_readable_422(client, change, field):
    r = client.post("/predict", json={**VALID, **change})
    assert r.status_code == 422
    detail = r.json()["detail"]
    assert any(d["field"] == field for d in detail)
    assert all({"field", "message"} <= set(d) for d in detail)


def test_missing_field_is_422(client):
    payload = {k: v for k, v in VALID.items() if k != "country"}
    r = client.post("/predict", json=payload)
    assert r.status_code == 422
    assert any(d["field"] == "country" for d in r.json()["detail"])


def test_extra_field_is_rejected(client):
    assert client.post("/predict", json={**VALID, "card_number": "x"}).status_code == 422


def test_error_does_not_echo_input(client):
    r = client.post("/predict", json={**VALID, "amount": "SECRETO-123"})
    assert "SECRETO-123" not in r.text


def test_service_unavailable_without_artifact(tmp_path):
    with TestClient(create_app(tmp_path / "nada")) as c:
        assert c.get("/health").status_code == 503
        assert c.post("/predict", json=VALID).status_code == 503


@pytest.mark.parametrize("literal", ["Infinity", "-Infinity", "NaN", "1e400", "1e300"])
@pytest.mark.parametrize("field", ["amount", "elapsed_seconds", "avg_amount_30d", "distance_from_home_km"])
def test_non_finite_or_huge_values_get_422(client, field, literal):
    body = json.dumps({**VALID, field: "@"}).replace('"@"', literal)
    r = client.post("/predict", content=body, headers={"content-type": "application/json"})
    assert r.status_code == 422
    assert any(d["field"] == field for d in r.json()["detail"])


@pytest.fixture(scope="module")
def dynamic_client(trained, tmp_path_factory):
    """API con un esquema distinto del predeterminado, construido desde el manifiesto."""
    cfg, _ = trained
    root = tmp_path_factory.mktemp("dynamic")
    cfg = {
        **cfg,
        "features": {**cfg["features"], "numeric": ["amount", "elapsed_seconds", "n_tx_24h", "avg_amount_30d",
                                                     "distance_from_home_km"]},
        "paths": {"artifacts_dir": str(root / "artifact"), "reports_dir": str(root / "reports")},
    }
    train.run(cfg)
    with TestClient(create_app(cfg["paths"]["artifacts_dir"])) as c:
        yield c


DYNAMIC_VALID = {k: v for k, v in VALID.items() if k != "hour_of_day"}


@pytest.mark.parametrize("change", [{"amount": -5}, {"amount": 1e300}, {"n_tx_24h": 1e300}, {"n_tx_24h": -1e300}])
def test_dynamic_schema_rejects_out_of_range(dynamic_client, change):
    r = dynamic_client.post("/predict", json={**DYNAMIC_VALID, **change})
    assert r.status_code == 422
    assert {d["field"] for d in r.json()["detail"]} == set(change)


@pytest.mark.parametrize("change", [{}, {"amount": 0}, {"amount": None}, {"n_tx_24h": -1}, {"n_tx_24h": 1e12}])
def test_dynamic_schema_accepts_valid_values(dynamic_client, change):
    r = dynamic_client.post("/predict", json={**DYNAMIC_VALID, **change})
    assert r.status_code == 200 and 0 <= r.json()["fraud_probability"] <= 1


def test_training_keeps_manual_model_card(trained, tmp_path):
    cfg, _ = trained
    card = tmp_path / "model_card.md"
    card.write_text("manual", encoding="utf-8")
    train.run({**cfg, "paths": {"artifacts_dir": str(tmp_path / "a"), "reports_dir": str(tmp_path)}})
    assert card.read_text(encoding="utf-8") == "manual"
    assert (tmp_path / "model_card_generated.md").is_file()
