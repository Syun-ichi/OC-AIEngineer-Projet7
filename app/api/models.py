"""
Module pour charger et utiliser les modèles ML.
"""
import logging
from pathlib import Path
from typing import Optional, Tuple
import joblib
import numpy as np

# Pour le modèle simple
from sklearn.pipeline import Pipeline

# Pour le modèle avancé (Keras)
try:
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras.preprocessing.sequence import pad_sequences
    HAS_TF = True
except ImportError:
    HAS_TF = False

from ml.preprocess import TextPreprocessor

logger = logging.getLogger(__name__)


class ModelLoader:
    """Classe pour charger et utiliser les modèles."""
    
    def __init__(self, model_type: str = "simple", model_path: Optional[str] = None):
        """
        Initialise le chargeur de modèle.
        
        Args:
            model_type: Type de modèle ('simple' ou 'advanced')
            model_path: Chemin vers le modèle (optionnel, cherche dans models/)
        """
        self.model_type = model_type
        self.model = None
        self.preprocessor = None
        self.tokenizer = None
        self.model_version = "unknown"
        
        if model_path:
            self.load_model(model_path)
        else:
            self.load_default_model()
    
    def load_default_model(self):
        """Charge le modèle par défaut."""
        models_dir = Path(__file__).parent.parent.parent / "models"
        
        if self.model_type == "simple":
            model_path = models_dir / "simple_model.pkl"
            if model_path.exists():
                self.load_model(str(model_path))
            else:
                logger.warning(f"Modèle simple non trouvé: {model_path}")
        elif self.model_type == "advanced":
            # Chercher le modèle et tokenizer (peut être avec différents embeddings)
            possible_models = [
                ("advanced_model.h5", "tokenizer_glove.pkl"),
                ("advanced_model.h5", "tokenizer_fasttext.pkl"),
            ]
            
            found = False
            for model_file, tokenizer_file in possible_models:
                model_path = models_dir / model_file
                tokenizer_path = models_dir / tokenizer_file
                
                if model_path.exists() and tokenizer_path.exists():
                    self.load_model(str(model_path))
                    self.load_tokenizer(str(tokenizer_path))
                    found = True
                    break
            
            if not found:
                logger.warning(f"Modèle avancé ou tokenizer non trouvé dans {models_dir}")
        else:
            raise ValueError(f"Type de modèle inconnu: {self.model_type}")
    
    def load_model(self, model_path: str):
        """Charge un modèle depuis un fichier."""
        logger.info(f"Chargement du modèle depuis {model_path}")
        
        if self.model_type == "simple":
            self.model = joblib.load(model_path)
            self.model_version = "simple_v1.0"
            logger.info("Modèle simple chargé")
        
        elif self.model_type == "advanced" and HAS_TF:
            self.model = keras.models.load_model(model_path)
            self.model_version = "advanced_v1.0"
            logger.info("Modèle avancé chargé")
        else:
            raise ValueError(f"Impossible de charger le modèle: {model_path}")
    
    def load_tokenizer(self, tokenizer_path: str):
        """Charge le tokenizer pour le modèle avancé."""
        self.tokenizer = joblib.load(tokenizer_path)
        logger.info(f"Tokenizer chargé depuis {tokenizer_path}")
    
    def predict(self, text: str) -> Tuple[str, float]:
        """
        Prédit le sentiment d'un tweet.
        
        Args:
            text: Texte du tweet
        
        Returns:
            Tuple (sentiment, probability)
        """
        if self.model is None:
            raise ValueError("Modèle non chargé")
        
        if self.model_type == "simple":
            # Le modèle simple inclut déjà le preprocessing dans le pipeline
            pred_proba = self.model.predict_proba([text])[0]
            probability = pred_proba[1]  # Probabilité de classe positive
            sentiment = "positive" if pred_proba[1] > 0.5 else "negative"
        
        elif self.model_type == "advanced":
            # Préprocessing manuel pour le modèle avancé
            if self.preprocessor is None:
                self.preprocessor = TextPreprocessor(remove_stopwords=True, stem=False)
            
            processed_text = self.preprocessor.preprocess(text)
            
            if self.tokenizer is None:
                raise ValueError("Tokenizer non chargé pour le modèle avancé")
            
            # Tokenization et padding
            sequence = self.tokenizer.texts_to_sequences([processed_text])
            sequence = pad_sequences(sequence, maxlen=100, padding='post', truncating='post')
            
            # Prédiction
            pred_proba = self.model.predict(sequence, verbose=0)[0][0]
            probability = float(pred_proba)
            sentiment = "positive" if probability > 0.5 else "negative"
        
        else:
            raise ValueError(f"Type de modèle non supporté: {self.model_type}")
        
        return sentiment, probability


# Instance globale du modèle (chargée au démarrage)
_model_loader: Optional[ModelLoader] = None


def get_model_loader(model_type: str = "advanced") -> ModelLoader:
    """
    Obtient l'instance du chargeur de modèle (singleton).
    
    Args:
        model_type: Type de modèle à charger
    
    Returns:
        ModelLoader instance
    """
    global _model_loader
    
    if _model_loader is None or _model_loader.model_type != model_type:
        _model_loader = ModelLoader(model_type=model_type)
    
    return _model_loader

