"""
API FastAPI pour la prédiction de sentiment.
"""
import logging
import numpy as np
import tensorflow as tf
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

# --- 1. Importation Azure OpenTelemetry (La méthode moderne) ---
from azure.monitor.opentelemetry import configure_azure_monitor

from textprocessor import TextPreprocessor
from schemas import TweetInput, PredictionOutput, FeedbackInput

import os

# Réduire les logs TensorFlow (GPU/CUDA, oneDNN, AVX) avant l'import de tf
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")  # 0=all, 1=INFO, 2=WARNING, 3=ERROR
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")   # Forcer CPU si pas de GPU

# Configuration du Logging standard
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# --- 2. Configuration Application Insights ---
# Doit être exécuté AVANT la création de l'application FastAPI
APP_INSIGHTS_CONNECTION_STRING = os.getenv(
    "APPLICATIONINSIGHTS_CONNECTION_STRING",
    "").strip()

if APP_INSIGHTS_CONNECTION_STRING:
    try:
        configure_azure_monitor(
            connection_string=APP_INSIGHTS_CONNECTION_STRING,
            # logger_name permet de capturer les logs Python
            logger_name=__name__,
        )
        logger.info("Azure Application Insights configuré avec succès.")
    except Exception as e:
        logger.warning(f"Impossible d'initialiser Azure App Insights: {e}")
else:
    logger.warning("Aucune Connection String Azure trouvée. Le monitoring est désactivé.")


# Variable globale pour le modèle
model = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Charge le modèle au démarrage
    global model
    try:
        print("Chargement du modèle...")
        dir_path = Path(__file__).parent / 'model'
        keras_models = [f for f in dir_path.glob('*.keras')]

        model = tf.keras.models.load_model(keras_models[0])

        print("Modèle chargé avec succès.")
    except Exception as e:
        print(f"Erreur lors du chargement du modèle: {e}")

    yield

    # Code à exécuter à l'arrêt (nettoyage si nécessaire)
    print("Arrêt de l'API.")

# Application FastAPI
app = FastAPI(
    title="Air Paradis - Sentiment Analysis API",
    description="API pour la prédiction de sentiment de tweets",
    version="1.0.0",
    lifespan=lifespan
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # En production, spécifier les domaines autorisés
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
async def root():
    """Endpoint de santé."""
    return {
        "message": "Air Paradis - Sentiment Analysis API",
        "version": "1.0.0"
    }


@app.get("/health")
async def health():
    """Endpoint de santé pour les checks."""
    return {"status": "healthy"}


@app.post("/predict", response_model=PredictionOutput)
async def predict(tweet: TweetInput):
    """
    Prédit le sentiment d'un tweet.

    Args:
        tweet: TweetInput avec le texte

    Returns:
        PredictionOutput avec le sentiment et la probabilité
    """
    if model is None:
        logger.warning(
            "Tentative de prédiction alors que le modèle n'est pas chargé")
        raise HTTPException(
            status_code=503,
            detail="Service temporairement indisponible: le modèle n'a pas pu être chargé au démarrage. Vérifiez les logs pour plus de détails."
        )

    preprocessor = TextPreprocessor(remove_stopwords=True, stem=False)
    text = preprocessor.preprocess(tweet.text)
    # Le modèle Keras attend un batch : shape (1,) ou (1, 1), pas un scalaire ()
    input_batch = tf.convert_to_tensor([[text]], dtype=tf.string)

    try:
        # --- 3. Suppression des spans manuels ---
        # OpenTelemetry capture déjà cette requête HTTP et sa durée.
        # Si tu veux tracer l'inférence spécifiquement, le logger suffit souvent,
        # ou on peut créer un span manuel via 'opentelemetry.trace' (plus rare en usage simple).
        
        # Simulation prédiction (à remplacer par model.predict réel)
        output = model.predict(input_batch, verbose=0)
        
        out = np.array(output)
        if out.ndim == 1:
            probability = float(out[0])
        elif out.shape[-1] == 1:
            probability = float(out[0, 0])
        else:
            probability = float(out[0, 1])
            
        sentiment = "positive" if probability > 0.5 else "negative"
        model_version = getattr(model, "model_version", f"tf_{tf.__version__}")

        # --- 4. Logging Enrichi (Custom Dimensions) ---
        # Au lieu de juste logger le texte, on passe un dictionnaire 'extra'.
        # Ces données apparaîtront dans la colonne "customDimensions" sur Azure.
        logger.info(
            f"Prédiction effectuée: {sentiment}",
            extra={
                "custom_dimensions": {
                    "tweet_text_snippet": text[:50],
                    "prediction_score": probability,
                    "model_version": model_version
                }
            }
        )

        return PredictionOutput(
            sentiment=sentiment,
            probability=probability,
            model_version=model_version
        )

    except Exception as e:
        # L'exception sera automatiquement capturée par App Insights comme un "Failure"
        logger.error(f"Erreur lors de la prédiction: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/feedback")
async def feedback(feedback_data: FeedbackInput):
    """
    Enregistre le feedback.
    """
    # Si la prédiction était fausse, on loggue un avertissement ou une info structurée
    if not feedback_data.correct:
        logger.warning(
            "Feedback Utilisateur: Prédiction Incorrecte",
            extra={
                "custom_dimensions": {
                    "event_type": "feedback_incorrect",
                    "original_text": feedback_data.text[:100],
                    "predicted_sentiment": feedback_data.prediction
                }
            }
        )
    else:
        logger.info("Feedback Utilisateur: Prédiction Correcte")

    return {"message": "Feedback enregistré", "status": "success"}


if __name__ == "__main__":
    import uvicorn

    port = int(os.getenv("API_PORT", 8000))
    uvicorn.run(app, host="0.0.0.0", port=port)
