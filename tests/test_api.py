"""
Tests pour l'API FastAPI.
"""
import pytest
from fastapi.testclient import TestClient
from app.api.main import app

client = TestClient(app)


def test_root():
    """Test l'endpoint root."""
    response = client.get("/")
    assert response.status_code == 200
    assert "message" in response.json()


def test_health():
    """Test l'endpoint health."""
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


def test_predict_empty_text():
    """Test la prédiction avec texte vide."""
    response = client.post("/predict", json={"text": ""})
    assert response.status_code == 422  # Validation error


def test_predict_valid_text():
    """Test la prédiction avec texte valide."""
    response = client.post(
        "/predict",
        json={"text": "I love this airline!"}
    )
    
    # Peut être 503 si le modèle n'est pas chargé, ou 200 si chargé
    assert response.status_code in [200, 503]
    
    if response.status_code == 200:
        data = response.json()
        assert "sentiment" in data
        assert "probability" in data
        assert "model_version" in data
        assert data["sentiment"] in ["positive", "negative"]


def test_feedback():
    """Test l'endpoint feedback."""
    response = client.post(
        "/feedback",
        json={
            "text": "I love this airline!",
            "prediction": "positive",
            "correct": True
        }
    )
    
    assert response.status_code == 200
    assert response.json()["status"] == "success"

