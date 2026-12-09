from pathlib import Path

import pytest

from app import create_app

MODELS = Path(__file__).resolve().parent.parent / "models"


@pytest.fixture()
def client():
    app = create_app()
    app.config["TESTING"] = True
    with app.test_client() as client:
        yield client


def test_health(client):
    res = client.get("/api/health")
    assert res.status_code == 200
    body = res.get_json()
    assert "status" in body
    assert "models_loaded" in body


def test_pages_render(client):
    for path in ("/", "/dashboard", "/predict", "/results", "/model-comparison", "/about"):
        res = client.get(path)
        assert res.status_code == 200


def test_predict_rejects_invalid(client):
    res = client.post("/api/predict", json={"cement": 100})
    assert res.status_code == 400
    assert "error" in res.get_json()


@pytest.mark.skipif(not (MODELS / "random_forest.pkl").exists(), reason="Train models first")
def test_predict_and_compare(client):
    payload = {
        "cement": 350,
        "slag": 0,
        "fly_ash": 0,
        "water": 190,
        "superplasticizer": 0,
        "coarse_aggregate": 1000,
        "fine_aggregate": 800,
        "age": 28,
        "model": "random_forest",
    }
    res = client.post("/api/predict", json=payload)
    assert res.status_code == 200
    body = res.get_json()
    assert body["predicted_strength_mpa"] > 0
    assert "Laboratory" in body["disclaimer"]
    cmp_res = client.post("/api/compare", json=payload)
    assert cmp_res.status_code == 200
    preds = cmp_res.get_json()["predictions"]
    assert len(preds) >= 1
    dash = client.get("/api/dashboard")
    assert dash.status_code == 200
    assert dash.get_json()["n_records"] >= 1000
