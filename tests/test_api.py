from fastapi.testclient import TestClient

from src.api import main


class DummyModel:
    def predict(self, df):
        return [12.5]


def make_client(monkeypatch, tmp_path):
    monkeypatch.setattr(main.mlflow.pyfunc, "load_model", lambda p: DummyModel())
    monkeypatch.setattr(main, "LOG_FILE", tmp_path / "predictions.jsonl")
    return TestClient(main.app)


PAYLOAD = {"trip_distance": 3.2, "PULocationID": 161, "DOLocationID": 236,
           "hour": 18, "dayofweek": 4}


def test_health(monkeypatch, tmp_path):
    with make_client(monkeypatch, tmp_path) as client:
        r = client.get("/health")
        assert r.status_code == 200
        assert r.json()["model_loaded"] is True


def test_predict_and_logging(monkeypatch, tmp_path):
    with make_client(monkeypatch, tmp_path) as client:
        r = client.post("/predict", json=PAYLOAD)
        assert r.status_code == 200
        assert r.json()["duration_min"] == 12.5
    assert (tmp_path / "predictions.jsonl").read_text().count("\n") == 1


def test_invalid_payload(monkeypatch, tmp_path):
    with make_client(monkeypatch, tmp_path) as client:
        r = client.post("/predict", json={**PAYLOAD, "trip_distance": -1})
        assert r.status_code == 422