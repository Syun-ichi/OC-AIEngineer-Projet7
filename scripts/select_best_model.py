#!/usr/bin/env python
"""
Script pour sélectionner le meilleur modèle et l'enregistrer dans MLflow Registry.
"""
import sys
from pathlib import Path
import logging
import mlflow
from mlflow.tracking import MlflowClient

sys.path.insert(0, str(Path(__file__).parent.parent))

from mlflow_config import MLFLOW_EXPERIMENT_NAME

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def select_best_model():
    """Sélectionne le meilleur modèle basé sur F1-score et l'enregistre."""
    mlflow.set_tracking_uri("http://localhost:5000")
    
    client = MlflowClient()
    
    # Récupérer l'expérience
    experiment = mlflow.get_experiment_by_name(MLFLOW_EXPERIMENT_NAME)
    if experiment is None:
        logger.error(f"Expérience {MLFLOW_EXPERIMENT_NAME} non trouvée")
        return
    
    # Récupérer tous les runs
    runs = client.search_runs(
        experiment_ids=[experiment.experiment_id],
        order_by=["metrics.f1 DESC"]
    )
    
    if not runs:
        logger.error("Aucun run trouvé")
        return
    
    # Le meilleur run est le premier (trié par F1)
    best_run = runs[0]
    
    logger.info(f"Meilleur modèle trouvé: Run {best_run.info.run_id}")
    logger.info(f"F1-score: {best_run.data.metrics.get('f1', 'N/A')}")
    logger.info(f"Modèle: {best_run.data.tags.get('mlflow.runName', 'N/A')}")
    
    # Récupérer le modèle enregistré
    model_name = "SentimentClassifier_Advanced"  # Ou déterminer automatiquement
    
    # Enregistrer dans le Model Registry
    try:
        # Créer le modèle s'il n'existe pas
        try:
            client.create_registered_model(model_name)
        except:
            pass  # Le modèle existe déjà
        
        # Créer une nouvelle version
        model_version = client.create_model_version(
            name=model_name,
            source=best_run.info.artifact_uri + "/model",
            run_id=best_run.info.run_id
        )
        
        logger.info(f"Nouvelle version créée: {model_version.version}")
        
        # Transition vers Production
        client.(
=======
        # Définir l'alias "production" pour cette version
        client.set_registered_model_alias(
>>>>>>> Incoming (Background Agent changes)
            name=model_name,
            version=model_version.version,
            stage="Production"
        )
        
        logger.info(f"Modèle {model_name} version {model_version.version} promu en Production")
        
    except Exception as e:
        logger.error(f"Erreur lors de l'enregistrement: {e}", exc_info=True)


if __name__ == "__main__":
    select_best_model()

