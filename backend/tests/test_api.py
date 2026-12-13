import csv
import threading

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from backend import main


@pytest.fixture
def client(tmp_path, monkeypatch):
    history = tmp_path / "prediction_history.csv"
    monkeypatch.setattr(main, "HISTORY_FILE", history)
    monkeypatch.setattr(main, "category_model", None)
    monkeypatch.setattr(main, "priority_model", None)
    return TestClient(main.app)


def test_health_and_readiness(client):
    assert client.get("/api/health").json() == {"status": "ok", "models_loaded": False, "ready": False, "model_error": "Prediction models unavailable; see server logs."}
    assert client.get("/api/ready").status_code == 503
    main.category_model = object()
    main.priority_model = object()
    assert client.get("/api/ready").json()["status"] == "ready"


def test_prediction_validation_and_model_unavailable(client):
    assert client.post("/api/predict", json={"complaint_text": ""}).status_code == 422
    assert client.post("/api/predict", json={"complaint_text": "short complaint text"}).status_code == 503
    main.category_model = object()
    main.priority_model = object()
    assert client.post("/api/predict", json={"complaint_text": "x" * 3001}).status_code == 422


class FakeModel:
    def __init__(self, label):
        self.label = label

    def predict(self, values):
        return [self.label]


def test_prediction_saves_history_and_keeps_response_contract(client, monkeypatch):
    monkeypatch.setattr(main, "category_model", FakeModel("Road"))
    monkeypatch.setattr(main, "priority_model", FakeModel("High"))
    response = client.post("/api/predict", json={"complaint_text": "There is a major pothole near school"})
    assert response.status_code == 200
    payload = response.json()
    assert {"id", "complaint_text", "category", "priority", "department", "created_at", "suggested_action", "is_in_scope", "explanation"} <= payload.keys()
    assert payload["category"] == "Road"
    assert client.get("/api/analytics/overview").json()["total_complaints"] == 1
    assert client.get(f"/api/complaints/{payload['id']}").json()["priority"] == "High"
    assert client.get("/api/complaints/unknown").status_code == 404


def test_history_empty_filters_and_csv_export(client, monkeypatch, tmp_path):
    assert client.get("/api/complaints").json() == {"items": []}
    monkeypatch.setattr(main, "HISTORY_FILE", tmp_path / "missing.csv")
    main.append_history({"id": "1", "complaint_text": '=HYPERLINK("x")', "category": "Road", "priority": "High", "department": "Road", "created_at": "2026-01-01T00:00:00Z"})
    assert len(client.get("/api/complaints?limit=1").json()["items"]) == 1
    response = client.get("/api/complaints/export.csv?category=Road")
    assert response.status_code == 200
    assert "text/csv" in response.headers["content-type"]
    row = next(csv.DictReader(response.text.splitlines()))
    assert row["complaint_text"].startswith("'=HYPERLINK")
    assert len(list(csv.DictReader(client.get("/api/complaints/export.csv?category=Water").text.splitlines()))) == 0


def test_atomic_history_append_under_threads(client, tmp_path, monkeypatch):
    monkeypatch.setattr(main, "HISTORY_FILE", tmp_path / "history.csv")
    threads = [threading.Thread(target=main.append_history, args=({"id": str(i), "created_at": str(i)},)) for i in range(20)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(main.read_history()) == 20


def test_malformed_history_is_not_overwritten(client, tmp_path, monkeypatch):
    path = tmp_path / "broken.csv"
    path.write_text('"unfinished,quote\n', encoding="utf-8")
    monkeypatch.setattr(main, "HISTORY_FILE", path)
    with pytest.raises(RuntimeError):
        main.append_history({"id": "new"})
    assert path.read_text(encoding="utf-8") == '"unfinished,quote\n'


def test_dataset_and_metrics_are_read_from_project_files(client):
    dataset = client.get("/api/dataset/summary").json()
    assert dataset["total_records"] == len(pd.read_csv(main.DATA_FILE))
    performance = client.get("/api/models/performance").json()
    final = pd.read_csv(main.FINAL_EVALUATION_FILE)
    assert performance["category"]["accuracy"] == pytest.approx(float(final.loc[final.Task == "Category", "Accuracy"].iloc[0]))
    assert performance["category"]["testing_records"] == 309
    assert client.get("/api/models/confusion-matrix").json()["category"]["sample_count"] == 309


def test_missing_dataset_and_model_metrics(client, monkeypatch, tmp_path):
    monkeypatch.setattr(main, "DATA_FILE", tmp_path / "absent.csv")
    monkeypatch.setattr(main, "FINAL_EVALUATION_FILE", tmp_path / "absent-final.csv")
    monkeypatch.setattr(main, "COMPARISON_FILE", tmp_path / "absent-comparison.csv")
    assert client.get("/api/dataset/summary").status_code == 404
    assert client.get("/api/models/performance").json() == {"category": {}, "priority": {}, "comparison": []}


def test_prediction_endpoint_returns_503_when_models_missing(client):
    response = client.post("/api/predict", json={"complaint_text": "There is a major pothole near school"})
    assert response.status_code == 503
