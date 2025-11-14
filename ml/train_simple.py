"""
Script d'entraînement pour le modèle simple: TF-IDF + Régression Logistique.
"""
import sys
from pathlib import Path
import pandas as pd
import numpy as np
import logging
import joblib
import time
import matplotlib
matplotlib.use('Agg')  # Backend non-interactif pour éviter les problèmes
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_curve, auc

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
import tempfile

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
    
    return grid_search.best_estimator_, metrics, y_val, y_val_pred, y_val_proba


def plot_confusion_matrix(y_true, y_pred, output_path: str):
    """Génère et sauvegarde une matrice de confusion."""
    cm = get_confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['Negative', 'Positive'],
                yticklabels=['Negative', 'Positive'])
    plt.title('Matrice de confusion')
    plt.ylabel('Vraie classe')
    plt.xlabel('Classe prédite')
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    logger.info(f"Matrice de confusion sauvegardée: {output_path}")


def plot_roc_curve(y_true, y_proba, output_path: str):
    """Génère et sauvegarde une courbe ROC."""
    fpr, tpr, _ = roc_curve(y_true, y_proba)
    roc_auc = auc(fpr, tpr)
    
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2, 
             label=f'ROC curve (AUC = {roc_auc:.4f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('Taux de faux positifs')
    plt.ylabel('Taux de vrais positifs')
    plt.title('Courbe ROC')
    plt.legend(loc="lower right")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    logger.info(f"Courbe ROC sauvegardée: {output_path}")


def save_classification_report(y_true, y_pred, output_path: str):
    """Sauvegarde le rapport de classification dans un fichier texte."""
    from sklearn.metrics import classification_report
    
    report = classification_report(y_true, y_pred, 
                                   target_names=['Negative', 'Positive'])
    
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write("Rapport de classification\n")
        f.write("=" * 50 + "\n\n")
        f.write(report)
    
    logger.info(f"Rapport de classification sauvegardé: {output_path}")


def log_to_mlflow(model, metrics, params, val_df: pd.DataFrame, 
                  y_val, y_val_pred, y_val_proba, elapsed_time=None):
    """Log les résultats dans MLflow."""
    with start_run(run_name="simple_model_tfidf_lr"):
        # Log des paramètres
        mlflow.log_params(params)
        
        # Logger la durée d'exécution si fournie
        if elapsed_time is not None:
            mlflow.log_metric("training_duration_seconds", elapsed_time)
            mlflow.log_metric("training_duration_minutes", elapsed_time / 60)
            logger.info(f"Durée totale d'exécution: {elapsed_time:.2f} secondes ({elapsed_time/60:.2f} minutes)")
        
        # Log des métriques
        mlflow.log_metrics(metrics)
        
        # Créer un répertoire temporaire pour les artifacts
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            
            # Générer et sauvegarder la matrice de confusion
            cm_path = temp_path / "confusion_matrix.png"
            plot_confusion_matrix(y_val, y_val_pred, str(cm_path))
            mlflow.log_artifact(str(cm_path), "plots")
            
            # Générer et sauvegarder la courbe ROC
            if y_val_proba is not None:
                roc_path = temp_path / "roc_curve.png"
                plot_roc_curve(y_val, y_val_proba, str(roc_path))
                mlflow.log_artifact(str(roc_path), "plots")
            
            # Sauvegarder le rapport de classification
            report_path = temp_path / "classification_report.txt"
            save_classification_report(y_val, y_val_pred, str(report_path))
            mlflow.log_artifact(str(report_path), "reports")
        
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
        
        logger.info("Modèle et artifacts loggés dans MLflow")


def main():
    """Point d'entrée principal."""
    start_time = time.time()  # Mesurer le temps de début
    
    try:
        # Charger les données
        train_df, val_df = load_data()
        
        # Entraîner
        model, metrics, y_val, y_val_pred, y_val_proba = train_model(train_df, val_df)
        
        # Extraire les paramètres du modèle
        params = {
            'max_features': model.named_steps['tfidf'].max_features,
            'ngram_range': str(model.named_steps['tfidf'].ngram_range),
            'C': model.named_steps['lr'].C,
        }
        
        # Calculer la durée d'exécution
        elapsed_time = time.time() - start_time
        
        # Logger dans MLflow (avec artifacts)
        log_to_mlflow(model, metrics, params, val_df, y_val, y_val_pred, y_val_proba, elapsed_time)
        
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

