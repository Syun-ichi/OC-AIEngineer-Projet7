"""
API FastAPI pour la prédiction de sentiment.
"""
import logging
import os
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager

from app.api.schemas import TweetInput, PredictionOutput, FeedbackInput
from app.api.models import get_model_loader

# Azure Application Insights
try:
    from opencensus.ext.azure.log_exporter import AzureLogHandler
    from opencensus.trace import config_integration
    from opencensus.ext.azure.trace_exporter import AzureExporter
    from opencensus.trace.tracer import Tracer
    from opencensus.trace.samplers import ProbabilitySampler
    
    APP_INSIGHTS_CONNECTION_STRING = os.getenv("APPLICATIONINSIGHTS_CONNECTION_STRING")
    HAS_APP_INSIGHTS = APP_INSIGHTS_CONNECTION_STRING is not None
    
    if HAS_APP_INSIGHTS:
        config_integration.trace_integrations(['logging', 'requests'])
        
        # Logger
        logger = logging.getLogger(__name__)
        logger.addHandler(AzureLogHandler(connection_string=APP_INSIGHTS_CONNECTION_STRING))
        
        # Tracer
        exporter = AzureExporter(connection_string=APP_INSIGHTS_CONNECTION_STRING)
        tracer = Tracer(exporter=exporter, sampler=ProbabilitySampler(1.0))
except ImportError:
    HAS_APP_INSIGHTS = False
    tracer = None
    logger = logging.getLogger(__name__)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# Variables globales pour le modèle
model_loader = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Gestion du cycle de vie de l'application."""
    global model_loader
    
    # Startup
    logger.info("Chargement du modèle...")
    model_type = os.getenv("MODEL_TYPE", "advanced")
    model_loader = get_model_loader(model_type=model_type)
    logger.info(f"Modèle chargé: {model_loader.model_version}")
    
    yield
    
    # Shutdown
    logger.info("Arrêt de l'API...")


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
        "version": "1.0.0",
        "model_version": model_loader.model_version if model_loader else "not_loaded"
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
    global model_loader
    
    if model_loader is None:
        raise HTTPException(status_code=503, detail="Modèle non chargé")
    
    try:
        if HAS_APP_INSIGHTS and tracer:
            with tracer.span(name="predict"):
                sentiment, probability = model_loader.predict(tweet.text)
        else:
            sentiment, probability = model_loader.predict(tweet.text)
        
        logger.info(f"Prédiction: {sentiment} (probabilité: {probability:.2f}) pour: {tweet.text[:50]}...")
        
        return PredictionOutput(
            sentiment=sentiment,
            probability=probability,
            model_version=model_loader.model_version
        )
    
    except Exception as e:
        logger.error(f"Erreur lors de la prédiction: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Erreur lors de la prédiction: {str(e)}")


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
                    # Les données seront automatiquement envoyées à App Insights
                    pass
    
    return {"message": "Feedback enregistré", "status": "success"}


if __name__ == "__main__":
    import uvicorn
    
    port = int(os.getenv("API_PORT", 8000))
    uvicorn.run(app, host="0.0.0.0", port=port)

