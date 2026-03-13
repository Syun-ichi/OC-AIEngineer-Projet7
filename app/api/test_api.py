from __future__ import annotations

import importlib
import numpy as np
import pytest
from fastapi.testclient import TestClient


class DummyModel:
    """Tiny stand-in for a Keras model with a .predict() method."""
    model_version = "test-model"

    def __init__(self, probability: float = 0.9):
        self._p = float(probability)

    def predict(self, input_batch, verbose: int = 0):
        return np.array([[self._p]], dtype=np.float32)


@pytest.fixture()
def client(monkeypatch):
    """
    Provides a TestClient with model-loading and preprocessing patched so tests are fast and stable.

    NOTE: Tests are launched from app/api, so we import as 'main' (not 'app.api.main').
    """

    main = importlib.import_module("main")

    monkeypatch.setattr(
        main.Path,
        "glob",
        lambda self, pattern: [self / "dummy.keras"],
        raising=True,
    )

    monkeypatch.setattr(
        main.tf.keras.models,
        "load_model",
        lambda _path: DummyModel(probability=0.9),
        raising=True,
    )

    class DummyPreprocessor:
        def __init__(self, remove_stopwords: bool = True, stem: bool = False):
            pass

        def preprocess(self, text: str) -> str:
            return text

    monkeypatch.setattr(main, "TextPreprocessor", DummyPreprocessor, raising=True)

    with TestClient(main.app) as c:
        yield c


def test_root(client: TestClient):
    r = client.get("/")
    assert r.status_code == 200
    data = r.json()
    assert "message" in data
    assert "version" in data


def test_health(client: TestClient):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "healthy"}


def test_predict_success(client: TestClient):
    r = client.post("/predict", json={"text": "I love this airline!"})
    assert r.status_code == 200

    data = r.json()
    assert data["sentiment"] in {"positive", "negative"}
    assert 0.0 <= data["probability"] <= 1.0
    assert isinstance(data["model_version"], str)

    assert data["sentiment"] == "positive"
    assert data["probability"] > 0.5


def test_predict_model_not_loaded(monkeypatch):
    main = importlib.import_module("main")

    # Ensure lifespan doesn't load anything successfully, and force model None
    monkeypatch.setattr(main.Path, "glob", lambda self, pattern: [], raising=True)
    monkeypatch.setattr(main, "model", None, raising=True)

    with TestClient(main.app) as client:
        r = client.post("/predict", json={"text": "Test"})
        assert r.status_code == 503
        detail = r.json()["detail"].lower()
        assert "modèle" in detail or "modele" in detail


def test_feedback_correct(client: TestClient):
    r = client.post(
        "/feedback",
        json={"text": "Nice flight", "prediction": "positive", "correct": True},
    )
    assert r.status_code == 200
    assert r.json()["status"] == "success"


def test_feedback_incorrect(client: TestClient):
    r = client.post(
        "/feedback",
        json={"text": "Worst flight", "prediction": "positive", "correct": False},
    )
    assert r.status_code == 200
    assert r.json()["status"] == "success"