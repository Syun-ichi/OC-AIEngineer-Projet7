"""
Module pour les métriques d'évaluation.
"""
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)
import logging

logger = logging.getLogger(__name__)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_proba: np.ndarray = None) -> dict:
    """
    Calcule les métriques de classification.
    
    Args:
        y_true: Labels réels
        y_pred: Labels prédits
        y_proba: Probabilités prédites (optionnel pour ROC-AUC)
    
    Returns:
        Dictionnaire de métriques
    """
    metrics = {
        'accuracy': float(accuracy_score(y_true, y_pred)),
        'precision': float(precision_score(y_true, y_pred, average='binary', zero_division=0)),
        'recall': float(recall_score(y_true, y_pred, average='binary', zero_division=0)),
        'f1': float(f1_score(y_true, y_pred, average='binary', zero_division=0)),
    }
    
    if y_proba is not None:
        try:
            metrics['roc_auc'] = float(roc_auc_score(y_true, y_proba))
        except ValueError as e:
            logger.warning(f"Impossible de calculer ROC-AUC: {e}")
            metrics['roc_auc'] = 0.0
    
    return metrics


def print_classification_report(y_true: np.ndarray, y_pred: np.ndarray):
    """
    Affiche le rapport de classification.
    
    Args:
        y_true: Labels réels
        y_pred: Labels prédits
    """
    report = classification_report(y_true, y_pred, target_names=['Negative', 'Positive'])
    print(report)


def get_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """
    Calcule la matrice de confusion.
    
    Args:
        y_true: Labels réels
        y_pred: Labels prédits
    
    Returns:
        Matrice de confusion 2x2
    """
    return confusion_matrix(y_true, y_pred)

