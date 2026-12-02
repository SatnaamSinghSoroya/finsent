# test_app.py
# run with: FAKE_MODEL=1 pytest -q

import os
os.environ["FAKE_MODEL"] = "1"

from fastapi.testclient import TestClient
from app import app

client = TestClient(app)


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_predict_shape():
    r = client.post("/predict", json={"headlines": ["Apple beats earnings", "Ford cut to sell"]})
    assert r.status_code == 200
    results = r.json()["results"]
    assert len(results) == 2
    for x in results:
        assert x["label"] in ["bearish", "bullish", "neutral"]
        assert -1 <= x["score"] <= 1


def test_empty_list_rejected():
    r = client.post("/predict", json={"headlines": []})
    assert r.status_code == 422  # pydantic blocks it before it hits the model


def test_api_key_required_when_set(monkeypatch):
    import app as app_module
    monkeypatch.setattr(app_module, "API_KEY", "secret123")
    body = {"headlines": ["Apple beats earnings"]}
    assert client.post("/predict", json=body).status_code == 401
    assert client.post("/predict", json=body, headers={"x-api-key": "wrong"}).status_code == 401
    assert client.post("/predict", json=body, headers={"x-api-key": "secret123"}).status_code == 200
