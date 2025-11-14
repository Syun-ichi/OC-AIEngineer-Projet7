"""
Module pour charger et utiliser les modèles ML.
"""
import logging
import json
import os
import shutil
import tempfile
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

# MLflow
try:
    import mlflow
    from mlflow.tracking import MlflowClient
    HAS_MLFLOW = True
except ImportError as e:
    HAS_MLFLOW = False
    logger.warning("MLflow non disponible, error: " + str(e))

# Configuration MLflow depuis les variables d'environnement
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
MLFLOW_EXPERIMENT_NAME = os.getenv("MLFLOW_EXPERIMENT_NAME", "air_paradis_sentiment")
# Option pour désactiver la vérification MLflow au démarrage (utile si MLflow n'est pas accessible)
MLFLOW_CHECK_DISABLED = os.getenv("MLFLOW_CHECK_DISABLED", "false").lower() == "true"

class ModelLoader:
    """Classe pour charger et utiliser les modèles avec vérification MLflow."""
    
    # Mapping des types de modèles vers les noms dans MLflow Registry
    MODEL_REGISTRY_NAMES = {
        "simple": "SentimentClassifier_Simple",
        "advanced": "SentimentClassifier_Advanced",
        "bert": "SentimentClassifier_BERT"
    }
    
    def __init__(self, model_type: str = "simple", model_path: Optional[str] = None):
        """
        Initialise le chargeur de modèle.
        
        Args:
            model_type: Type de modèle ('simple', 'advanced' ou 'bert')
            model_path: Chemin vers le modèle (optionnel, cherche dans models/)
        """
        logger.info(f"Initialisation de ModelLoader avec type: {model_type}")
        self.model_type = model_type
        self.model = None
        self.preprocessor = None
        self.tokenizer = None
        self.model_version = "unknown"
        # Répertoire API pour les modèles (priorité)
        self.api_model_dir = Path(__file__).parent / "model"
        # Répertoire racine pour les modèles (fallback)
        self.models_dir = Path(__file__).parent.parent.parent / "models"
        self.version_file = self.models_dir / f"{model_type}_version.json"
        logger.info(f"Répertoire API pour modèles: {self.api_model_dir}")
        logger.info(f"Répertoire des modèles (fallback): {self.models_dir}")
        
        if model_path:
            logger.info(f"Chargement du modèle depuis le chemin spécifié: {model_path}")
            self.load_model(model_path)
        else:
            logger.info("Chargement du modèle par défaut...")
            self.load_default_model()
    
    def get_latest_mlflow_version(self) -> Optional[dict]:
        """
        Récupère la dernière version du modèle depuis MLflow Registry.
        
        Returns:
            Dict avec 'version', 'run_id', 'source' ou None si erreur
        """
        if not HAS_MLFLOW:
            logger.warning("MLflow non disponible, impossible de vérifier la version")
            return None
        
        try:
            # Configurer MLflow
            logger.info(f"Configuration MLflow avec URI: {MLFLOW_TRACKING_URI}")
            mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
            
            # Vérifier rapidement si MLflow est accessible
            try:
                import requests
                # Extraire l'URL de base depuis MLFLOW_TRACKING_URI
                if MLFLOW_TRACKING_URI.startswith("http"):
                    health_url = MLFLOW_TRACKING_URI.rstrip("/") + "/health"
                    logger.info(f"Vérification de la santé MLflow: {health_url}")
                    response = requests.get(health_url, timeout=5)
                    if response.status_code != 200:
                        logger.warning(f"MLflow ne répond pas correctement (status: {response.status_code})")
                        return None
                else:
                    # Pour les URI de type file://, on ne peut pas vérifier la santé
                    logger.info("URI MLflow de type fichier, pas de vérification de santé")
            except requests.exceptions.RequestException as e:
                logger.warning(f"MLflow n'est pas accessible: {e}")
                return None
            except ImportError:
                # requests n'est pas disponible, on continue quand même
                logger.warning("Module requests non disponible, pas de vérification de santé MLflow")
            
            logger.info("Création du client MLflow...")
            client = MlflowClient()
            
            model_name = self.MODEL_REGISTRY_NAMES.get(self.model_type)
            if not model_name:
                logger.warning(f"Type de modèle {self.model_type} non mappé dans MLflow")
                return None
            
            logger.info(f"Recherche des versions pour le modèle: {model_name}")
            # Récupérer la dernière version (utiliser la nouvelle API sans stages)
            try:
                # Récupérer toutes les versions et prendre la plus récente
                all_versions = client.search_model_versions(f"name='{model_name}'")
                if not all_versions:
                    logger.info(f"Aucune version trouvée pour {model_name} dans MLflow")
                    return None
                
                # Trier par version (numéro) et prendre la plus récente
                # Les versions sont des strings numériques, on les convertit en int pour le tri
                version_info = max(all_versions, key=lambda v: int(v.version))
                logger.info(f"Version la plus récente trouvée: {version_info.version}")
                
                return {
                    'version': version_info.version,
                    'run_id': version_info.run_id,
                    'source': version_info.source
                }
            except Exception as e:
                logger.warning(f"Erreur lors de la récupération de la version MLflow: {e}")
                return None
                
        except Exception as e:
            logger.warning(f"Erreur de connexion à MLflow: {e}")
            return None
    
    def get_local_version(self) -> Optional[str]:
        """
        Récupère la version locale du modèle depuis le fichier de version.
        
        Returns:
            Version locale ou None si pas de fichier
        """
        if self.version_file.exists():
            try:
                with open(self.version_file, 'r') as f:
                    version_data = json.load(f)
                    return version_data.get('version')
            except Exception as e:
                logger.warning(f"Erreur lors de la lecture du fichier de version: {e}")
        return None
    
    def save_local_version(self, version: str, run_id: str = None):
        """Sauvegarde la version locale du modèle."""
        try:
            # S'assurer que le répertoire existe
            self.models_dir.mkdir(parents=True, exist_ok=True)
            
            version_data = {
                'version': version,
                'run_id': run_id,
                'model_type': self.model_type
            }
            with open(self.version_file, 'w') as f:
                json.dump(version_data, f, indent=2)
            logger.info(f"Version locale sauvegardée: {version}")
        except Exception as e:
            logger.warning(f"Erreur lors de la sauvegarde de la version: {e}")
    
    def download_model_from_mlflow(self, version_info: dict) -> bool:
        """
        Télécharge le modèle depuis MLflow.
        
        Args:
            version_info: Dict avec 'version', 'run_id', 'source'
        
        Returns:
            True si succès, False sinon
        """
        if not HAS_MLFLOW:
            return False
        
        try:
            mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
            model_name = self.MODEL_REGISTRY_NAMES.get(self.model_type)
            
            logger.info(f"Téléchargement du modèle {model_name} version {version_info['version']} depuis MLflow...")
            
            # Essayer d'abord de charger le modèle directement depuis MLflow (plus rapide et évite les problèmes de téléchargement)
            model_uri = f"models:/{model_name}/{version_info['version']}"
            
            # Essayer de charger directement depuis MLflow selon le type
            # Note: Même le chargement "direct" peut nécessiter de télécharger les artefacts
            try:
                logger.info("Tentative de chargement direct depuis MLflow...")
                if self.model_type == "advanced" and HAS_TF:
                    # Pour les modèles Keras
                    model = mlflow.keras.load_model(model_uri)
                    logger.info("Modèle Keras chargé directement depuis MLflow")
                elif self.model_type == "simple":
                    # Pour les modèles sklearn
                    model = mlflow.sklearn.load_model(model_uri)
                    logger.info("Modèle sklearn chargé directement depuis MLflow")
                else:
                    raise ValueError(f"Type de modèle non supporté pour chargement direct: {self.model_type}")
                
                # Garder le modèle en mémoire
                self.model = model
                self.model_version = f"{self.model_type}_v{version_info['version']}"
                # Sauvegarder la version si possible
                try:
                    self.save_local_version(version_info['version'], version_info.get('run_id'))
                except:
                    pass
                return True
            except Exception as e:
                error_msg = str(e)
                # Si l'erreur indique un problème avec les artefacts (500, timeout, etc.)
                if "500" in error_msg or "artifacts" in error_msg.lower() or "download" in error_msg.lower():
                    logger.error(f"Les artefacts MLflow ne sont pas accessibles: {error_msg}")
                    logger.warning("Les artefacts MLflow semblent inaccessibles (erreurs 500).")
                    logger.warning("L'application utilisera le modèle local s'il est disponible.")
                    logger.warning("Pour désactiver complètement la vérification MLflow, définissez MLFLOW_CHECK_DISABLED=true")
                    return False
                else:
                    logger.warning(f"Impossible de charger directement depuis MLflow: {e}")
                    logger.info("Tentative de téléchargement des artefacts...")
            
            # Si le chargement direct échoue, essayer de télécharger les artefacts
            # Utiliser un répertoire temporaire pour le téléchargement (le système de fichiers peut être en lecture seule)
            with tempfile.TemporaryDirectory() as temp_dir:
                try:
                    # Télécharger le modèle dans le répertoire temporaire avec timeout
                    local_path = mlflow.artifacts.download_artifacts(
                        artifact_uri=model_uri,
                        dst_path=temp_dir
                    )
                except Exception as download_error:
                    logger.error(f"Erreur lors du téléchargement des artefacts depuis MLflow: {download_error}")
                    logger.warning("Le téléchargement des artefacts a échoué. Vérifiez que MLflow est accessible et que les artefacts sont disponibles.")
                    return False
                
                logger.info(f"Modèle téléchargé dans {local_path}")
                
                # Déplacer le modèle au bon endroit selon le type
                # Note: Si models_dir est en lecture seule, on ne peut pas sauvegarder
                # Dans ce cas, on charge le modèle directement depuis le répertoire temporaire
                if self.model_type == "simple":
                    # Pour sklearn, le modèle est dans un sous-dossier
                    model_files = list(Path(local_path).rglob("*.pkl"))
                    if model_files:
                        # Essayer de sauvegarder dans models_dir, sinon utiliser directement
                        try:
                            target_path = self.models_dir / "simple_model.pkl"
                            shutil.copy2(model_files[0], target_path)
                            logger.info(f"Modèle simple copié vers {target_path}")
                        except (OSError, PermissionError) as e:
                            logger.warning(f"Impossible d'écrire dans {self.models_dir}: {e}")
                            logger.info("Le modèle sera chargé depuis le répertoire temporaire")
                            # Charger directement depuis le répertoire temporaire
                            self.model = joblib.load(model_files[0])
                            self.model_version = f"simple_v{version_info['version']}"
                            return True
                    else:
                        logger.error("Aucun fichier .pkl trouvé dans le modèle téléchargé")
                        return False
                
                elif self.model_type == "advanced":
                    # Pour Keras, le modèle peut être dans un sous-dossier ou directement
                    # MLflow sauvegarde les modèles Keras dans un dossier avec plusieurs fichiers
                    if HAS_TF:
                        # Essayer de charger depuis le chemin téléchargé
                        try:
                            model = keras.models.load_model(local_path)
                            # Essayer de sauvegarder dans models_dir
                            try:
                                target_path = self.models_dir / "advanced_model.h5"
                                model.save(str(target_path))
                                logger.info(f"Modèle avancé sauvegardé vers {target_path}")
                            except (OSError, PermissionError) as e:
                                logger.warning(f"Impossible d'écrire dans {self.models_dir}: {e}")
                                logger.info("Le modèle sera chargé depuis le répertoire temporaire")
                                # Garder le modèle en mémoire
                                self.model = model
                                self.model_version = f"advanced_v{version_info['version']}"
                                # Sauvegarder la version si possible
                                try:
                                    self.save_local_version(version_info['version'], version_info.get('run_id'))
                                except:
                                    pass  # Ignorer si on ne peut pas sauvegarder
                                return True
                        except Exception as e:
                            logger.error(f"Erreur lors du chargement du modèle Keras: {e}")
                            return False
                        
                        # Essayer de trouver le tokenizer dans les artefacts
                        # (le tokenizer est généralement sauvegardé séparément)
                        # Pour l'instant, on garde le tokenizer local s'il existe
                        tokenizer_glove = self.models_dir / "tokenizer_glove.pkl"
                        tokenizer_fasttext = self.models_dir / "tokenizer_fasttext.pkl"
                        if not tokenizer_glove.exists() and not tokenizer_fasttext.exists():
                            logger.warning("Tokenizer non trouvé, vous devrez peut-être le télécharger séparément")
                    else:
                        logger.error("TensorFlow non disponible pour charger le modèle avancé")
                        return False
                
                # Sauvegarder la version si possible
                try:
                    self.save_local_version(version_info['version'], version_info.get('run_id'))
                except (OSError, PermissionError):
                    logger.warning("Impossible de sauvegarder la version locale (système de fichiers en lecture seule)")
            
            return True
            
        except Exception as e:
            logger.error(f"Erreur lors du téléchargement du modèle depuis MLflow: {e}", exc_info=True)
            return False
    
    def check_and_update_model(self):
        """
        Vérifie si une nouvelle version est disponible sur MLflow et la télécharge si nécessaire.
        Retourne True si le modèle a été chargé en mémoire, False sinon.
        """
        logger.info("Début de la vérification MLflow...")
        try:
            # Essayer de vérifier MLflow (avec gestion d'erreur pour éviter les blocages)
            latest_version_info = None
            try:
                logger.info(f"Connexion à MLflow: {MLFLOW_TRACKING_URI}")
                latest_version_info = self.get_latest_mlflow_version()
                if latest_version_info:
                    logger.info(f"Version MLflow trouvée: {latest_version_info['version']}")
                else:
                    logger.info("Aucune version trouvée dans MLflow")
            except Exception as e:
                logger.warning(f"Erreur lors de la vérification MLflow: {e}")
                return False
            
            if not latest_version_info:
                logger.info("Impossible de vérifier la version MLflow, utilisation du modèle local")
                return False
            
            latest_version = latest_version_info['version']
            local_version = self.get_local_version()
            
            if local_version and local_version == latest_version:
                logger.info(f"Modèle local à jour (version {local_version})")
                return False
            
            if local_version:
                logger.info(f"Nouvelle version disponible: {latest_version} (local: {local_version})")
            else:
                logger.info(f"Téléchargement de la version {latest_version} depuis MLflow")
            
            # Télécharger la nouvelle version
            try:
                if self.download_model_from_mlflow(latest_version_info):
                    logger.info(f"Modèle mis à jour vers la version {latest_version}")
                    # Si le modèle a été chargé en mémoire, retourner True
                    return self.model is not None
                else:
                    logger.warning("Échec du téléchargement depuis MLflow")
                    logger.info("L'application utilisera le modèle local s'il est disponible")
                    return False
            except Exception as download_error:
                error_msg = str(download_error)
                if "500" in error_msg or "artifacts" in error_msg.lower():
                    logger.error("Les artefacts MLflow ne sont pas accessibles (erreurs 500)")
                    logger.warning("Vérifiez la configuration de MinIO/S3 et que les artefacts sont bien stockés")
                    logger.info("L'application utilisera le modèle local s'il est disponible")
                return False
        except Exception as e:
            logger.warning(f"Erreur lors de la vérification MLflow: {e}")
            return False
    
    def load_default_model(self):
        """Charge le modèle par défaut avec vérification MLflow."""
        logger.info("Début du chargement du modèle par défaut...")
        # Vérifier et mettre à jour depuis MLflow si nécessaire (sauf si désactivé)
        # Si le modèle a été chargé en mémoire, on n'a pas besoin de le recharger
        if not MLFLOW_CHECK_DISABLED:
            logger.info("Vérification MLflow activée")
            try:
                model_loaded_in_memory = self.check_and_update_model()
                logger.info(f"Vérification MLflow terminée, modèle en mémoire: {model_loaded_in_memory}")
                
                # Si le modèle a été chargé en mémoire, on est prêt
                if model_loaded_in_memory and self.model is not None:
                    logger.info("Modèle chargé depuis MLflow en mémoire")
                    return
            except Exception as e:
                logger.warning(f"Erreur lors de la vérification MLflow, utilisation du modèle local: {e}")
                # Continuer avec le chargement local
        else:
            logger.info("Vérification MLflow désactivée (MLFLOW_CHECK_DISABLED=true)")
        
        # Sinon, charger depuis le disque
        # Chercher d'abord dans app/api/model/, puis dans models/
        logger.info(f"Recherche du modèle local pour type: {self.model_type}")
        
        # Fonction helper pour chercher un fichier dans plusieurs répertoires
        def find_file(filename: str, dirs: list) -> Optional[Path]:
            """Cherche un fichier dans une liste de répertoires."""
            for directory in dirs:
                if directory.exists():
                    file_path = directory / filename
                    if file_path.exists():
                        return file_path
            return None
        
        # Liste des répertoires à chercher (priorité: API, puis racine)
        search_dirs = [self.api_model_dir, self.models_dir]
        
        if self.model_type == "simple":
            model_path = find_file("simple_model.pkl", search_dirs)
            if model_path:
                logger.info(f"Modèle simple trouvé: {model_path}")
                self.load_model(str(model_path))
                # Charger les métadonnées si disponibles
                metadata_path = self.api_model_dir / "model_metadata.json"
                if metadata_path.exists():
                    try:
                        with open(metadata_path, 'r') as f:
                            metadata = json.load(f)
                            if metadata.get('model_type') == 'simple':
                                self.model_version = f"simple_v{metadata.get('model_version', 'unknown')}"
                    except Exception as e:
                        logger.warning(f"Erreur lors de la lecture des métadonnées: {e}")
                # Mettre à jour la version si elle n'est pas définie
                if self.model_version == "unknown":
                    local_version = self.get_local_version()
                    if local_version:
                        self.model_version = f"simple_v{local_version}"
            else:
                logger.warning("Modèle simple non trouvé dans app/api/model/ ni dans models/")
                logger.warning("L'application démarrera sans modèle. Les prédictions ne seront pas disponibles.")
        elif self.model_type == "advanced":
            # Chercher le modèle et tokenizer (peut être avec différents embeddings)
            possible_models = [
                ("advanced_model.h5", "tokenizer_glove.pkl"),
                ("advanced_model.h5", "tokenizer_fasttext.pkl"),
            ]
            
            # Vérifier aussi pour SavedModel dans app/api/model/
            saved_model_dir = self.api_model_dir / "advanced_model"
            if saved_model_dir.exists() and (saved_model_dir / "saved_model.pb").exists():
                logger.info(f"Modèle SavedModel trouvé: {saved_model_dir}")
                self.load_model(str(saved_model_dir))
                # Chercher le tokenizer
                tokenizer_path = find_file("tokenizer_glove.pkl", search_dirs) or find_file("tokenizer_fasttext.pkl", search_dirs)
                if tokenizer_path:
                    self.load_tokenizer(str(tokenizer_path))
                # Charger les métadonnées
                metadata_path = self.api_model_dir / "model_metadata.json"
                if metadata_path.exists():
                    try:
                        with open(metadata_path, 'r') as f:
                            metadata = json.load(f)
                            if metadata.get('model_type') == 'advanced':
                                self.model_version = f"advanced_v{metadata.get('model_version', 'unknown')}"
                    except Exception as e:
                        logger.warning(f"Erreur lors de la lecture des métadonnées: {e}")
                return
            
            found = False
            for model_file, tokenizer_file in possible_models:
                model_path = find_file(model_file, search_dirs)
                tokenizer_path = find_file(tokenizer_file, search_dirs)
                
                if model_path and tokenizer_path:
                    logger.info(f"Modèle avancé trouvé: {model_path} avec tokenizer: {tokenizer_path}")
                    self.load_model(str(model_path))
                    self.load_tokenizer(str(tokenizer_path))
                    # Charger les métadonnées si disponibles
                    metadata_path = self.api_model_dir / "model_metadata.json"
                    if metadata_path.exists():
                        try:
                            with open(metadata_path, 'r') as f:
                                metadata = json.load(f)
                                if metadata.get('model_type') == 'advanced':
                                    self.model_version = f"advanced_v{metadata.get('model_version', 'unknown')}"
                        except Exception as e:
                            logger.warning(f"Erreur lors de la lecture des métadonnées: {e}")
                    # Mettre à jour la version si elle n'est pas définie
                    if self.model_version == "unknown":
                        local_version = self.get_local_version()
                        if local_version:
                            self.model_version = f"advanced_v{local_version}"
                    found = True
                    break
                elif model_path:
                    logger.warning(f"Modèle trouvé mais tokenizer manquant: {tokenizer_file}")
                elif tokenizer_path:
                    logger.warning(f"Tokenizer trouvé mais modèle manquant: {model_file}")
            
            if not found:
                logger.warning("Modèle avancé ou tokenizer non trouvé dans app/api/model/ ni dans models/")
                logger.warning("Fichiers disponibles dans les répertoires:")
                for directory in search_dirs:
                    if directory.exists():
                        logger.warning(f"  {directory}:")
                        for file in directory.iterdir():
                            logger.warning(f"    - {file.name}")
                logger.warning("L'application démarrera sans modèle. Les prédictions ne seront pas disponibles.")
        else:
            raise ValueError(f"Type de modèle inconnu: {self.model_type}")
    
    def load_model(self, model_path: str):
        """Charge un modèle depuis un fichier."""
        logger.info(f"Chargement du modèle depuis {model_path}")
        
        if self.model_type == "simple":
            self.model = joblib.load(model_path)
            local_version = self.get_local_version()
            self.model_version = f"simple_v{local_version}" if local_version else "simple_v1.0"
            logger.info(f"Modèle simple chargé (version: {self.model_version})")
        
        elif self.model_type == "advanced" and HAS_TF:
            self.model = keras.models.load_model(model_path)
            local_version = self.get_local_version()
            self.model_version = f"advanced_v{local_version}" if local_version else "advanced_v1.0"
            logger.info(f"Modèle avancé chargé (version: {self.model_version})")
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

