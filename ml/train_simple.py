"""
Script d'entraînement pour le modèle simple: TF-IDF + Régression Logistique.
"""
import sys
from pathlib import Path
import pandas as pd
import numpy as np
import logging
import joblib

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV
import mlflow
import mlflow.sklearn

# Ajouter le répertoire racine au path
sys.path.insert(0, str(Path(__file__).parent.parent))

from ml.metrics import compute_metrics, print_classification_report, get_confusion_matrix
from mlflow_config import start_run, MLFLOW_EXPERIMENT_NAME

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def load_data():
    """Charge les données train et validation."""
    data_dir = Path(__file__).parent.parent / "data" / "processed"
    
    train_df = pd.read_csv(data_dir / "train.csv")
    val_df = pd.read_csv(data_dir / "val.csv")
    
    logger.info(f"Train: {len(train_df)} échantillons")
    logger.info(f"Validation: {len(val_df)} échantillons")
    
    return train_df, val_df


def train_model(train_df: pd.DataFrame, val_df: pd.DataFrame):
    """
    Entraîne le modèle simple avec GridSearchCV.
    
    Returns:
        Meilleur modèle et métriques
    """
    logger.info("=== Entraînement du modèle simple ===")
    
    # Préparer les données
    X_train = train_df['text_processed'].values
    y_train = train_df['sentiment'].values
    X_val = val_df['text_processed'].values
    y_val = val_df['sentiment'].values
    
    # Pipeline
    pipeline = Pipeline([
        ('tfidf', TfidfVectorizer()),
        ('lr', LogisticRegression(max_iter=1000, random_state=42))
    ])
    
    # Grille de paramètres
    param_grid = {
        'tfidf__max_features': [5000, 10000, 20000],
        'tfidf__ngram_range': [(1, 1), (1, 2)],
        'lr__C': [0.1, 1.0, 10.0],
    }
    
    logger.info("Recherche des meilleurs hyperparamètres...")
    grid_search = GridSearchCV(
        pipeline,
        param_grid,
        cv=3,
        scoring='f1',
        n_jobs=-1,
        verbose=1
    )
    
    grid_search.fit(X_train, y_train)
    
    logger.info(f"Meilleurs paramètres: {grid_search.best_params_}")
    
    # Prédictions sur validation
    y_val_pred = grid_search.predict(X_val)
    y_val_proba = grid_search.predict_proba(X_val)[:, 1]
    
    # Métriques
    metrics = compute_metrics(y_val, y_val_pred, y_val_proba)
    
    logger.info("Métriques de validation:")
    for key, value in metrics.items():
        logger.info(f"  {key}: {value:.4f}")
    
    print_classification_report(y_val, y_val_pred)
    
    return grid_search.best_estimator_, metrics


def log_to_mlflow(model, metrics, params, val_df: pd.DataFrame):
    """Log les résultats dans MLflow."""
    with start_run(run_name="simple_model_tfidf_lr"):
        # Log des paramètres
        mlflow.log_params(params)
        
        # Log des métriques
        mlflow.log_metrics(metrics)
        
        # Créer un exemple d'entrée pour la signature du modèle
        # Pour sklearn avec TfidfVectorizer, l'input_example doit être un array de strings
        input_example = val_df['text_processed'].head(5).values
        
        # Log du modèle avec input_example pour inférer la signature
        mlflow.sklearn.log_model(
            model,
            name="model",
            registered_model_name="SentimentClassifier_Simple",
            input_example=input_example
        )
        
        logger.info("Modèle loggé dans MLflow")


def main():
    """Point d'entrée principal."""
    try:
        # Charger les données
        train_df, val_df = load_data()
        
        # Entraîner
        model, metrics = train_model(train_df, val_df)
        
        # Extraire les paramètres du modèle
        params = {
            'max_features': model.named_steps['tfidf'].max_features,
            'ngram_range': str(model.named_steps['tfidf'].ngram_range),
            'C': model.named_steps['lr'].C,
        }
        
        # Logger dans MLflow
        log_to_mlflow(model, metrics, params, val_df)
        
        # Sauvegarder localement aussi
        model_dir = Path(__file__).parent.parent / "models"
        model_dir.mkdir(exist_ok=True)
        joblib.dump(model, model_dir / "simple_model.pkl")
        logger.info(f"Modèle sauvegardé dans {model_dir / 'simple_model.pkl'}")
        
    except Exception as e:
        logger.error(f"Erreur lors de l'entraînement: {e}", exc_info=True)
        raise


if __name__ == "__main__":
    main()

