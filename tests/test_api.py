import pandas as pd
import pytest
from fastapi.testclient import TestClient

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
    assert set(body) == {"fraud_probability", "decision", "model_version"}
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
