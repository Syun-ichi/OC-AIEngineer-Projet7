"""
Configuration MLflow pour le projet.
"""
import os
from pathlib import Path
import mlflow

# Configuration par défaut pour MLflow local
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
MLFLOW_EXPERIMENT_NAME = "air_paradis_sentiment"

# Initialiser MLflow
mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

# Créer ou récupérer l'expérience
try:
    experiment = mlflow.get_experiment_by_name(MLFLOW_EXPERIMENT_NAME)
    if experiment is None:
        experiment_id = mlflow.create_experiment(MLFLOW_EXPERIMENT_NAME)
    else:
        experiment_id = experiment.experiment_id
except Exception:
    # Si le serveur MLflow n'est pas disponible, utiliser le tracking local
    mlflow.set_tracking_uri("file://" + str(Path(__file__).parent / "mlruns"))
    try:
        experiment = mlflow.get_experiment_by_name(MLFLOW_EXPERIMENT_NAME)
        if experiment is None:
            experiment_id = mlflow.create_experiment(MLFLOW_EXPERIMENT_NAME)
        else:
            experiment_id = experiment.experiment_id
    except Exception:
        experiment_id = "0"

def get_experiment_id():
    """Retourne l'ID de l'expérience MLflow."""
    return experiment_id

def start_run(run_name: str = None):
    """Démarre un run MLflow."""
    # Terminer tout run actif avant d'en démarrer un nouveau
    try:
        if mlflow.active_run() is not None:
            mlflow.end_run()
    except Exception:
        pass  # Ignorer les erreurs lors de la vérification/terminaison
    
    try:
        return mlflow.start_run(experiment_id=experiment_id, run_name=run_name)
    except Exception:
        # Fallback si le serveur n'est pas accessible
        return mlflow.start_run(run_name=run_name)

