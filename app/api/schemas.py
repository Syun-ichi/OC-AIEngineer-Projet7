"""
Schémas Pydantic pour l'API.
"""
from pydantic import BaseModel, Field, ConfigDict


class TweetInput(BaseModel):
    """Schéma pour l'entrée d'un tweet."""
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "text": "I love this airline! Great service!"
            }
        }
    )

    text: str = Field(
        ...,
        description="Texte du tweet à analyser",
        min_length=1,
        max_length=500
        )


class PredictionOutput(BaseModel):
    """Schéma pour la sortie de prédiction."""
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "sentiment": "positive",
                "probability": 0.85,
                "model_version": "v1.0"
            }
        }
    )

    sentiment: str = Field(
        ...,
        description="Sentiment prédit: 'positive' ou 'negative'"
        )
    probability: float = Field(
        ...,
        description="Probabilité de sentiment positif (0-1)",
        ge=0.0,
        le=1.0
        )
    model_version: str = Field(..., description="Version du modèle utilisé")


class FeedbackInput(BaseModel):
    """Schéma pour le feedback utilisateur."""
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "text": "I love this airline!",
                "prediction": "positive",
                "correct": False
            }
        }
    )

    text: str = Field(..., description="Texte du tweet")
    prediction: str = Field(..., description="Prédiction faite par le modèle")
    correct: bool = Field(
        ...,
        description="True si la prédiction était correcte, False sinon"
        )


class FeedbackResponse(BaseModel):
    """Réponse après enregistrement du feedback."""
    message: str = Field(..., description="Message de confirmation")
    status: str = Field(..., description="'success' ou 'error'")
