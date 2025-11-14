"""
Schémas Pydantic pour l'API.
"""
from pydantic import BaseModel, Field
from typing import Optional


class TweetInput(BaseModel):
    """Schéma pour l'entrée d'un tweet."""
    text: str = Field(..., description="Texte du tweet à analyser", min_length=1, max_length=500)
    
    class Config:
        json_schema_extra = {
            "example": {
                "text": "I love this airline! Great service!"
            }
        }


class PredictionOutput(BaseModel):
    """Schéma pour la sortie de prédiction."""
    sentiment: str = Field(..., description="Sentiment prédit: 'positive' ou 'negative'")
    probability: float = Field(..., description="Probabilité de sentiment positif (0-1)", ge=0.0, le=1.0)
    model_version: str = Field(..., description="Version du modèle utilisé")
    
    class Config:
        json_schema_extra = {
            "example": {
                "sentiment": "positive",
                "probability": 0.85,
                "model_version": "v1.0"
            }
        }


class FeedbackInput(BaseModel):
    """Schéma pour le feedback utilisateur."""
    text: str = Field(..., description="Texte du tweet")
    prediction: str = Field(..., description="Prédiction faite par le modèle")
    correct: bool = Field(..., description="True si la prédiction était correcte, False sinon")
    
    class Config:
        json_schema_extra = {
            "example": {
                "text": "I love this airline!",
                "prediction": "positive",
                "correct": False
            }
        }

