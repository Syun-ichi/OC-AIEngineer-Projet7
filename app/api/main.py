"""
API FastAPI pour la prédiction de sentiment.
"""
import numpy as np
import tensorflow as tf
from fastapi import FastAPI, HTTPException
from contextlib import asynccontextmanager
import logging
import os
from api.textprocessor import TextPreprocessor
from fastapi.middleware.cors import CORSMiddleware

from api.schemas import TweetInput, PredictionOutput, FeedbackInput

# Azure Application Insights
HAS_APP_INSIGHTS = False
tracer = None

try:
    from opencensus.ext.azure.log_exporter import AzureLogHandler
    from opencensus.trace import config_integration
    from opencensus.ext.azure.trace_exporter import AzureExporter
    from opencensus.trace.tracer import Tracer
    from opencensus.trace.samplers import ProbabilitySampler

    APP_INSIGHTS_CONNECTION_STRING = os.getenv(
        "APPLICATIONINSIGHTS_CONNECTION_STRING", "").strip()
    HAS_APP_INSIGHTS = bool(APP_INSIGHTS_CONNECTION_STRING)

    if HAS_APP_INSIGHTS:
        try:
            # Essayer d'initialiser les intégrations (peuvent échouer si les modules ne sont pas disponibles)
            try:
                config_integration.trace_integrations(['logging', 'requests'])
            except Exception:
                # Les intégrations logging/requests peuvent ne pas être disponibles
                # Ce n'est pas critique, on continue sans elles
                pass

            # Logger
            logger = logging.getLogger(__name__)
            logger.addHandler(AzureLogHandler(
                connection_string=APP_INSIGHTS_CONNECTION_STRING))

            # Tracer
            exporter = AzureExporter(
                connection_string=APP_INSIGHTS_CONNECTION_STRING)
            tracer = Tracer(exporter=exporter, sampler=ProbabilitySampler(1.0))
        except Exception as e:
            # Si l'initialisation échoue (connection string invalide, etc.), on continue sans App Insights
            HAS_APP_INSIGHTS = False
            tracer = None
            logging.warning(
                f"Impossible d'initialiser Azure Application Insights: {e}. L'application continuera sans monitoring.")
except ImportError:
    # opencensus n'est pas installé ou les modules ne sont pas disponibles
    HAS_APP_INSIGHTS = False
    tracer = None

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

model = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Charge le modèle au démarrage
    global model
    try:
        # Remplacez par le chemin de votre modèle (.h5 ou .keras)
        # Si vous n'avez pas de modèle, on charge un modèle factice ici pour l'exemple
        # model = tf.keras.models.load_model('mon_modele.keras')
        print("Chargement du modèle...")

        # Simulation d'un modèle pour l'exemple (à supprimer si vous chargez un vrai fichier)
        model = tf.keras.models.load_model('/app/api/model/fasttext.keras')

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
        if HAS_APP_INSIGHTS and tracer:
            with tracer.span(name="predict"):
                output = model.predict(input_batch, verbose=0)
        else:
            output = model.predict(input_batch, verbose=0)

        # Extraire la probabilité selon la forme de sortie (1,), (1,1) ou (1,2)
        out = np.array(output)
        if out.ndim == 1:
            probability = float(out[0])
        elif out.shape[-1] == 1:
            probability = float(out[0, 0])
        else:
            probability = float(out[0, 1])
        sentiment = "positive" if probability > 0.5 else "negative"
        model_version = getattr(model, "model_version", f"tf_{tf.__version__}")

        logger.info(
            "Prédiction: %s (probabilité: %.2f) pour: %s...",
            sentiment, probability, text[:50] if len(text) > 50 else text)

        return PredictionOutput(
            sentiment=sentiment,
            probability=probability,
            model_version=model_version
        )

    except ValueError as e:
        logger.error(
            f"Erreur de validation lors de la prédiction: {e}", exc_info=True)
        raise HTTPException(
            status_code=503, detail=f"Modèle non disponible: {str(e)}")
    except Exception as e:
        logger.error(f"Erreur lors de la prédiction: {e}", exc_info=True)
        import traceback
        error_detail = f"Erreur lors de la prédiction: {str(e)}"
        logger.error(f"Traceback complet: {traceback.format_exc()}")
        raise HTTPException(status_code=500, detail=error_detail)


@app.post("/feedback")
async def feedback(feedback_data: FeedbackInput):
    """
    Enregistre le feedback utilisateur pour le monitoring.

    Args:
        feedback_data: FeedbackInput avec les informations

    Returns:
        Confirmation
    """
    if HAS_APP_INSIGHTS:
        # Logger le feedback (seulement si la prédiction était incorrecte)
        if not feedback_data.correct:
            logger.warning(
                f"Prédiction incorrecte: texte='{feedback_data.text[:100]}', "
                f"prédiction='{feedback_data.prediction}'"
            )

            # Envoyer une trace custom à Application Insights
            if tracer:
                with tracer.span(name="feedback_incorrect"):
                    # Données envoyées automatiquement à App Insights
                    pass

    return {"message": "Feedback enregistré", "status": "success"}


if __name__ == "__main__":
    import uvicorn

    port = int(os.getenv("API_PORT", 8000))
    uvicorn.run(app, host="0.0.0.0", port=port)
