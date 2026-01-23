"""
Module pour charger et utiliser le modèle TFLite.
"""
import logging
import os
from pathlib import Path
from typing import Optional, Tuple
import numpy as np

# Pour TensorFlow Lite
try:
    import tflite_runtime.interpreter as tflite
    HAS_TFLITE = True
except ImportError:
    try:
        # Fallback: utiliser tensorflow.lite si tensorflow-lite-runtime n'est pas disponible
        from tensorflow import lite as tflite
        HAS_TFLITE = True
    except ImportError:
        HAS_TFLITE = False

import re

logger = logging.getLogger(__name__)


class ModelLoader:
    """Classe pour charger et utiliser le modèle TFLite."""
    
    def __init__(self, model_path: Optional[str] = None):
        """
        Initialise le chargeur de modèle TFLite.
        
        Args:
            model_path: Chemin vers le modèle (optionnel, cherche dans le répertoire racine)
        """
        logger.info("Initialisation de ModelLoader pour TFLite")
        self.interpreter = None
        self.input_details = None
        self.output_details = None
        self.model_version = "tflite_v1.0"
        
        # Répertoires de recherche
        self.root_dir = Path(__file__).parent.parent.parent
        self.models_dir = self.root_dir / "models"
        
        if model_path:
            logger.info(f"Chargement du modèle depuis le chemin spécifié: {model_path}")
            self.load_model(model_path)
        else:
            logger.info("Chargement du modèle par défaut...")
            self.load_default_model()
    
    def find_file(self, filename: str, dirs: list) -> Optional[Path]:
        """Cherche un fichier dans une liste de répertoires."""
        for directory in dirs:
            if directory.exists():
                file_path = directory / filename
                if file_path.exists():
                    return file_path
        return None
    
    def load_default_model(self):
        """Charge le modèle TFLite par défaut."""
        logger.info("Recherche du modèle TFLite...")
        
        # Liste des répertoires à chercher
        search_dirs = [self.root_dir, self.models_dir]
        
        # Chercher le modèle TFLite
        tflite_path = self.find_file("text_classifier.tflite", search_dirs)
        if tflite_path:
            logger.info(f"Modèle TFLite trouvé: {tflite_path}")
            self.load_model(str(tflite_path))
            logger.info("Le modèle TFLite inclut TextVectorization (tokenizer intégré)")
        else:
            logger.warning("Modèle TFLite (text_classifier.tflite) non trouvé")
            logger.warning("Fichiers disponibles dans les répertoires:")
            for directory in search_dirs:
                if directory.exists():
                    logger.warning(f"  {directory}:")
                    for file in directory.iterdir():
                        if file.is_file():
                            logger.warning(f"    - {file.name}")
            logger.warning("L'application démarrera sans modèle. Les prédictions ne seront pas disponibles.")
    
    
    def load_model(self, model_path: str):
        """Charge le modèle TFLite depuis un fichier."""
        logger.info(f"Chargement du modèle TFLite depuis {model_path}")
        
        if not HAS_TFLITE:
            raise ValueError("TensorFlow Lite n'est pas disponible. Installez tensorflow-lite-runtime.")
        
        # Charger l'interpréteur TFLite
        try:
            # Essayer de charger depuis le chemin du fichier
            self.interpreter = tflite.Interpreter(model_path=model_path)
        except Exception as e:
            # Si ça échoue, essayer de charger en mémoire
            try:
                with open(model_path, 'rb') as f:
                    tflite_model = f.read()
                self.interpreter = tflite.Interpreter(model_content=tflite_model)
            except Exception as e2:
                raise ValueError(f"Impossible de charger le modèle TFLite: {e2}")
        
        # Allouer les tensors
        self.interpreter.allocate_tensors()
        
        # Obtenir les détails des tensors d'entrée et de sortie
        self.input_details = self.interpreter.get_input_details()
        self.output_details = self.interpreter.get_output_details()
        
        logger.info(f"Modèle TFLite chargé (version: {self.model_version})")
        logger.info(f"Input shape: {self.input_details[0]['shape']}, dtype: {self.input_details[0]['dtype']}")
        logger.info(f"Output shape: {self.output_details[0]['shape']}, dtype: {self.output_details[0]['dtype']}")
    
    @staticmethod
    def clean_text(text: str) -> str:
        """
        Nettoie un texte de tweet (sans NLTK, juste regex).
        Le modèle TFLite fait la tokenization, donc on fait juste un nettoyage basique.
        
        Args:
            text: Texte brut
        
        Returns:
            Texte nettoyé
        """
        if not isinstance(text, str):
            return ""
        
        # Convertir en minuscules
        text = text.lower()
        
        # Supprimer les URLs
        text = re.sub(r'http\S+|www\.\S+|https\S+', '', text, flags=re.MULTILINE)
        
        # Supprimer les mentions (@username)
        text = re.sub(r'@\w+', '', text)
        
        # Supprimer les hashtags (garder le texte après #)
        text = re.sub(r'#(\w+)', r'\1', text)
        
        # Remplacer les répétitions de caractères (ex: "coooool" -> "cool")
        text = re.sub(r'(.)\1{2,}', r'\1', text)
        
        # Supprimer les caractères non-alphanumériques sauf espaces
        text = re.sub(r'[^a-zA-Z0-9\s]', '', text)
        
        # Supprimer les espaces multiples
        text = re.sub(r'\s+', ' ', text)
        
        # Supprimer les espaces en début/fin
        text = text.strip()
        
        return text
    
    def predict(self, text: str) -> Tuple[str, float]:
        """
        Prédit le sentiment d'un tweet.
        
        Args:
            text: Texte du tweet (brut, le modèle TFLite fait la tokenization)
        
        Returns:
            Tuple (sentiment, probability)
        """
        if self.interpreter is None:
            raise ValueError("Modèle TFLite non chargé")
        
        # Le modèle TFLite inclut TextVectorization, donc on peut passer le texte brut
        # Optionnel: nettoyage basique (URLs, mentions, etc.) - pas de tokenization nécessaire
        processed_text = self.clean_text(text)
        
        # Le modèle TFLite attend des strings avec shape (1, 1) ou (1,)
        # Convertir en numpy array de strings
        input_text = np.array([processed_text], dtype=str)
        
        # S'assurer que la forme correspond à ce que le modèle attend
        # Le modèle attend généralement (1, 1) pour tf.string
        if len(input_text.shape) == 1:
            input_text = input_text.reshape(1, 1)
        
        # Prédiction avec TFLite
        input_index = self.input_details[0]['index']
        output_index = self.output_details[0]['index']
        
        # Définir les données d'entrée (string)
        self.interpreter.set_tensor(input_index, input_text)
        
        # Lancer l'inférence
        self.interpreter.invoke()
        
        # Obtenir le résultat
        output_data = self.interpreter.get_tensor(output_index)
        probability = float(output_data[0][0])
        sentiment = "positive" if probability > 0.5 else "negative"
        
        return sentiment, probability


# Instance globale du modèle (chargée au démarrage)
_model_loader: Optional[ModelLoader] = None


def get_model_loader() -> ModelLoader:
    """
    Obtient l'instance du chargeur de modèle (singleton).
    
    Returns:
        ModelLoader instance
    """
    global _model_loader
    
    if _model_loader is None:
        _model_loader = ModelLoader()
    
    return _model_loader
