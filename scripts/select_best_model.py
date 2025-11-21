#!/usr/bin/env python
"""
Script pour sélectionner le meilleur modèle et l'enregistrer dans MLflow Registry.
"""
import sys
from pathlib import Path
import logging
import shutil
import tempfile
import mlflow
from mlflow.tracking import MlflowClient
import mlflow.artifacts

sys.path.insert(0, str(Path(__file__).parent.parent))

from mlflow_config import MLFLOW_EXPERIMENT_NAME

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def determine_model_type(model_name: str, run_tags: dict) -> str:
    """
    Détermine le type de modèle depuis le nom ou les tags.
    
    Returns:
        'simple', 'advanced' ou 'bert'
    """
    model_name_lower = model_name.lower()
    
    if 'simple' in model_name_lower:
        return 'simple'
    elif 'bert' in model_name_lower:
        return 'bert'
    elif 'advanced' in model_name_lower:
        return 'advanced'
    
    # Essayer de déterminer depuis les tags
    run_name = run_tags.get('mlflow.runName', '').lower()
    if 'simple' in run_name:
        return 'simple'
    elif 'bert' in run_name:
        return 'bert'
    elif 'advanced' in run_name:
        return 'advanced'
    
    # Par défaut, on assume 'advanced'
    logger.warning(f"Impossible de déterminer le type de modèle, utilisation de 'advanced' par défaut")
    return 'advanced'


def copy_model_to_api(model_name: str, model_version: str, model_type: str, run_tags: dict, run_id: str = None, artifact_uri: str = None):
    """
    Télécharge le modèle depuis MLflow et le copie dans app/api/model/.
    
    Args:
        model_name: Nom du modèle dans MLflow Registry
        model_version: Version du modèle
        model_type: Type de modèle ('simple', 'advanced', 'bert')
        run_tags: Tags du run pour déterminer l'embedding type si nécessaire
        run_id: ID du run (optionnel, pour utiliser l'URI du run directement)
        artifact_uri: URI des artefacts du run (optionnel)
    """
    try:
        # Chemin de destination dans l'API
        api_model_dir = Path(__file__).parent.parent / "app" / "api" / "model"
        api_model_dir.mkdir(parents=True, exist_ok=True)
        logger.info(f"Répertoire API pour modèles: {api_model_dir}")
        
        # Méthode 1: Essayer de charger le modèle en mémoire puis le sauvegarder
        model_uri = f"models:/{model_name}/{model_version}"
        logger.info(f"Tentative de chargement du modèle depuis: {model_uri}")
        
        try:
            if model_type == "simple":
                import joblib
                model = mlflow.sklearn.load_model(model_uri)
                target_path = api_model_dir / "simple_model.pkl"
                joblib.dump(model, target_path)
                logger.info(f"Modèle simple chargé en mémoire et sauvegardé vers: {target_path}")
            elif model_type in ["advanced", "bert"]:
                try:
                    import tensorflow as tf
                    from tensorflow import keras
                    model = mlflow.keras.load_model(model_uri)
                    target_path = api_model_dir / "advanced_model.h5"
                    model.save(str(target_path))
                    logger.info(f"Modèle Keras chargé en mémoire et sauvegardé vers: {target_path}")
                except ImportError:
                    logger.warning("TensorFlow non disponible, passage à la méthode de téléchargement")
                    raise
            else:
                raise ValueError(f"Type de modèle non supporté: {model_type}")
            
            # Si on arrive ici, le modèle a été chargé avec succès
            downloaded_path = None  # Pas besoin de télécharger
            model_loaded_in_memory = True
            
        except Exception as load_error:
            model_loaded_in_memory = False
            logger.warning(f"Impossible de charger le modèle en mémoire: {load_error}")
            logger.info("Tentative de téléchargement des artefacts...")
            
            # Méthode 2: Essayer d'accéder directement aux fichiers locaux si l'URI est un chemin de fichier
            downloaded_path = None
            if artifact_uri:
                # Vérifier si l'URI est un chemin de fichier local
                local_path = None
                if artifact_uri.startswith("file://"):
                    local_path = Path(artifact_uri.replace("file://", ""))
                elif artifact_uri.startswith("/") or (len(artifact_uri) > 2 and artifact_uri[1] == ":"):
                    # Chemin absolu Windows (C:) ou Unix (/)
                    local_path = Path(artifact_uri)
                
                if local_path and local_path.exists():
                    model_local_path = local_path / "model"
                    if model_local_path.exists():
                        logger.info(f"Accès direct aux fichiers locaux: {model_local_path}")
                        downloaded_path = str(model_local_path)
                    else:
                        logger.warning(f"Le répertoire modèle n'existe pas: {model_local_path}")
            
            # Méthode 3: Essayer de télécharger depuis l'URI du run via MLflow
            if downloaded_path is None and run_id and artifact_uri:
                try:
                    run_model_uri = f"{artifact_uri}/model"
                    logger.info(f"Tentative de téléchargement depuis l'URI du run: {run_model_uri}")
                    with tempfile.TemporaryDirectory() as temp_dir:
                        temp_path = Path(temp_dir)
                        downloaded_path = mlflow.artifacts.download_artifacts(
                            artifact_uri=run_model_uri,
                            dst_path=str(temp_path)
                        )
                        logger.info(f"Modèle téléchargé depuis l'URI du run dans: {downloaded_path}")
                except Exception as run_error:
                    logger.warning(f"Impossible de télécharger depuis l'URI du run: {run_error}")
            
            # Méthode 4: Essayer depuis le Model Registry (peut échouer avec erreur 500)
            if downloaded_path is None:
                try:
                    with tempfile.TemporaryDirectory() as temp_dir:
                        temp_path = Path(temp_dir)
                        downloaded_path = mlflow.artifacts.download_artifacts(
                            artifact_uri=model_uri,
                            dst_path=str(temp_path)
                        )
                        logger.info(f"Modèle téléchargé depuis Model Registry dans: {downloaded_path}")
                except Exception as registry_error:
                    logger.error(f"Impossible de télécharger depuis le Model Registry: {registry_error}")
                    # Dernière tentative: chercher dans mlruns/ localement
                    logger.info("Tentative de recherche dans le répertoire mlruns/ local...")
                    mlruns_dir = Path(__file__).parent.parent / "mlruns"
                    if mlruns_dir.exists() and run_id:
                        # Chercher le run dans mlruns/
                        for exp_dir in mlruns_dir.iterdir():
                            if exp_dir.is_dir() and exp_dir.name.isdigit():
                                run_dir = exp_dir / run_id
                                if run_dir.exists():
                                    model_dir = run_dir / "artifacts" / "model"
                                    if model_dir.exists():
                                        downloaded_path = str(model_dir)
                                        logger.info(f"Modèle trouvé localement dans: {downloaded_path}")
                                        break
                    
                    if downloaded_path is None:
                        raise Exception(f"Toutes les méthodes de téléchargement ont échoué. Dernière erreur: {registry_error}")
        
        # Copier le tokenizer si nécessaire (pour les modèles advanced/bert)
        embedding_type = None
        run_name = run_tags.get('mlflow.runName', '').lower()
        if 'glove' in run_name:
            embedding_type = 'glove'
        elif 'fasttext' in run_name:
            embedding_type = 'fasttext'
        
        if model_type in ["advanced", "bert"] and embedding_type:
            # Chercher le tokenizer dans les artefacts du run
            # Le tokenizer est loggé dans tokenizers/tokenizer_{embedding_type}.pkl
            tokenizer_found = False
            if run_id:
                # Méthode 1: Essayer d'accéder directement aux fichiers locaux
                if artifact_uri:
                    local_path = None
                    if artifact_uri.startswith("file://"):
                        local_path = Path(artifact_uri.replace("file://", ""))
                    elif artifact_uri.startswith("/") or (len(artifact_uri) > 2 and artifact_uri[1] == ":"):
                        local_path = Path(artifact_uri)
                    
                    if local_path and local_path.exists():
                        tokenizer_local_path = local_path / "tokenizers" / f"tokenizer_{embedding_type}.pkl"
                        if tokenizer_local_path.exists():
                            target_tokenizer = api_model_dir / f"tokenizer_{embedding_type}.pkl"
                            shutil.copy2(tokenizer_local_path, target_tokenizer)
                            logger.info(f"Tokenizer copié depuis le chemin local: {tokenizer_local_path}")
                            tokenizer_found = True
                        else:
                            # Chercher récursivement dans le répertoire des artefacts
                            tokenizer_files = list(local_path.rglob(f"tokenizer_{embedding_type}.pkl"))
                            if not tokenizer_files:
                                tokenizer_files = list(local_path.rglob("tokenizer*.pkl"))
                            if tokenizer_files:
                                target_tokenizer = api_model_dir / f"tokenizer_{embedding_type}.pkl"
                                shutil.copy2(tokenizer_files[0], target_tokenizer)
                                logger.info(f"Tokenizer trouvé et copié depuis: {tokenizer_files[0]}")
                                tokenizer_found = True
                
                # Méthode 2: Chercher dans mlruns/ localement
                if not tokenizer_found:
                    mlruns_dir = Path(__file__).parent.parent / "mlruns"
                    if mlruns_dir.exists():
                        for exp_dir in mlruns_dir.iterdir():
                            if exp_dir.is_dir() and exp_dir.name.isdigit():
                                run_dir = exp_dir / run_id
                                if run_dir.exists():
                                    tokenizer_path = run_dir / "artifacts" / "tokenizers" / f"tokenizer_{embedding_type}.pkl"
                                    if tokenizer_path.exists():
                                        target_tokenizer = api_model_dir / f"tokenizer_{embedding_type}.pkl"
                                        shutil.copy2(tokenizer_path, target_tokenizer)
                                        logger.info(f"Tokenizer trouvé localement dans: {tokenizer_path}")
                                        tokenizer_found = True
                                        break
                                    else:
                                        # Chercher récursivement
                                        tokenizer_files = list(run_dir.rglob(f"tokenizer_{embedding_type}.pkl"))
                                        if not tokenizer_files:
                                            tokenizer_files = list(run_dir.rglob("tokenizer*.pkl"))
                                        if tokenizer_files:
                                            target_tokenizer = api_model_dir / f"tokenizer_{embedding_type}.pkl"
                                            shutil.copy2(tokenizer_files[0], target_tokenizer)
                                            logger.info(f"Tokenizer trouvé localement dans: {tokenizer_files[0]}")
                                            tokenizer_found = True
                                            break
                
                # Méthode 3: Essayer via MLflow API
                if not tokenizer_found:
                    try:
                        # Essayer d'abord le chemin standard où on log le tokenizer
                        tokenizer_artifact_path = f"tokenizers/tokenizer_{embedding_type}.pkl"
                        tokenizer_uri = f"runs:/{run_id}/{tokenizer_artifact_path}"
                        
                        try:
                            with tempfile.TemporaryDirectory() as temp_dir:
                                temp_path = Path(temp_dir)
                                tokenizer_path = mlflow.artifacts.download_artifacts(
                                    artifact_uri=tokenizer_uri,
                                    dst_path=str(temp_path)
                                )
                                target_tokenizer = api_model_dir / f"tokenizer_{embedding_type}.pkl"
                                # Si le chemin téléchargé est un répertoire, chercher le fichier dedans
                                if Path(tokenizer_path).is_dir():
                                    tokenizer_file = Path(tokenizer_path) / f"tokenizer_{embedding_type}.pkl"
                                    if tokenizer_file.exists():
                                        shutil.copy2(tokenizer_file, target_tokenizer)
                                    else:
                                        # Chercher récursivement
                                        tokenizer_files = list(Path(tokenizer_path).rglob("tokenizer_*.pkl"))
                                        if tokenizer_files:
                                            shutil.copy2(tokenizer_files[0], target_tokenizer)
                                        else:
                                            raise FileNotFoundError("Fichier tokenizer non trouvé dans le répertoire téléchargé")
                                else:
                                    shutil.copy2(tokenizer_path, target_tokenizer)
                                logger.info(f"Tokenizer téléchargé depuis MLflow et copié vers: {target_tokenizer}")
                                tokenizer_found = True
                        except Exception as direct_error:
                            logger.warning(f"Impossible de télécharger le tokenizer depuis {tokenizer_uri}: {direct_error}")
                            logger.info("Recherche du tokenizer dans tous les artefacts du run...")
                            
                            # Fallback: chercher dans tous les artefacts
                            try:
                                run_artifacts = mlflow.artifacts.list_artifacts(run_id=run_id)
                                for artifact in run_artifacts:
                                    # Chercher dans le chemin de l'artefact
                                    if f'tokenizer_{embedding_type}.pkl' in artifact.path or \
                                       (artifact.path.endswith('.pkl') and 'tokenizer' in artifact.path.lower()):
                                        try:
                                            artifact_uri = f"runs:/{run_id}/{artifact.path}"
                                            with tempfile.TemporaryDirectory() as temp_dir:
                                                temp_path = Path(temp_dir)
                                                downloaded_path = mlflow.artifacts.download_artifacts(
                                                    artifact_uri=artifact_uri,
                                                    dst_path=str(temp_path)
                                                )
                                                # Trouver le fichier .pkl dans le répertoire téléchargé
                                                tokenizer_files = list(Path(downloaded_path).rglob("*.pkl"))
                                                if tokenizer_files:
                                                    target_tokenizer = api_model_dir / f"tokenizer_{embedding_type}.pkl"
                                                    shutil.copy2(tokenizer_files[0], target_tokenizer)
                                                    logger.info(f"Tokenizer trouvé dans {artifact.path} et copié vers: {target_tokenizer}")
                                                    tokenizer_found = True
                                                    break
                                        except Exception as e:
                                            logger.warning(f"Impossible de télécharger le tokenizer depuis {artifact.path}: {e}")
                            except Exception as e:
                                logger.warning(f"Impossible de lister les artefacts du run: {e}")
                    except Exception as e:
                        logger.warning(f"Erreur lors de la recherche du tokenizer via MLflow: {e}")
            
            # Chercher aussi dans le répertoire models/ à la racine
            root_models_dir = Path(__file__).parent.parent / "models"
            tokenizer_file = f"tokenizer_{embedding_type}.pkl"
            source_tokenizer = root_models_dir / tokenizer_file
            if source_tokenizer.exists():
                target_tokenizer = api_model_dir / tokenizer_file
                shutil.copy2(source_tokenizer, target_tokenizer)
                logger.info(f"Tokenizer copié depuis {source_tokenizer} vers {target_tokenizer}")
            else:
                logger.warning(f"Tokenizer {tokenizer_file} non trouvé dans {root_models_dir}")
        
        # Si on a téléchargé des fichiers, les traiter
        if downloaded_path:
            logger.info(f"Traitement des fichiers téléchargés depuis: {downloaded_path}")
            
            if model_type == "simple":
                # Pour sklearn, chercher le fichier .pkl
                model_files = list(Path(downloaded_path).rglob("*.pkl"))
                if model_files:
                    target_path = api_model_dir / "simple_model.pkl"
                    shutil.copy2(model_files[0], target_path)
                    logger.info(f"Modèle simple copié vers: {target_path}")
                else:
                    logger.error("Aucun fichier .pkl trouvé dans le modèle téléchargé")
                    return False
            
            elif model_type in ["advanced", "bert"]:
                # Pour Keras/BERT, copier tout le répertoire du modèle
                # Le modèle téléchargé est généralement dans un sous-dossier
                model_dir = Path(downloaded_path)
                if model_dir.is_file():
                    model_dir = model_dir.parent
                
                # Chercher le dossier contenant les fichiers du modèle (saved_model.pb, variables/, etc.)
                # ou le fichier .h5
                h5_files = list(model_dir.rglob("*.h5"))
                saved_model_dirs = [d for d in model_dir.rglob("*") if d.is_dir() and (d / "saved_model.pb").exists()]
                
                if h5_files:
                    # Modèle au format .h5
                    target_path = api_model_dir / "advanced_model.h5"
                    shutil.copy2(h5_files[0], target_path)
                    logger.info(f"Modèle Keras copié vers: {target_path}")
                elif saved_model_dirs:
                    # Modèle au format SavedModel
                    target_dir = api_model_dir / "advanced_model"
                    if target_dir.exists():
                        shutil.rmtree(target_dir)
                    shutil.copytree(saved_model_dirs[0], target_dir)
                    logger.info(f"Modèle SavedModel copié vers: {target_dir}")
                else:
                    # Copier tout le répertoire téléchargé
                    target_dir = api_model_dir / "advanced_model"
                    if target_dir.exists():
                        shutil.rmtree(target_dir)
                    shutil.copytree(model_dir, target_dir)
                    logger.info(f"Modèle copié vers: {target_dir}")
        
        # Sauvegarder un fichier de métadonnées dans tous les cas
        metadata = {
            'model_name': model_name,
            'model_version': model_version,
            'model_type': model_type
        }
        import json
        metadata_path = api_model_dir / "model_metadata.json"
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)
        logger.info(f"Métadonnées sauvegardées dans: {metadata_path}")
        
        return True
            
    except Exception as e:
        logger.error(f"Erreur lors de la copie du modèle vers l'API: {e}", exc_info=True)
        return False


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
    
    # Déterminer le type de modèle et le nom
    run_name = best_run.data.tags.get('mlflow.runName', '')
    run_tags = best_run.data.tags
    run_id = best_run.info.run_id

    # Essayer de déterminer le nom du modèle depuis les tags ou le run name
    model_name = None
    if 'simple' in run_name.lower():
        model_name = "SentimentClassifier_Simple"
    elif 'bert' in run_name.lower():
        model_name = "SentimentClassifier_BERT"
    elif 'advanced' in run_name.lower():
        if 'glove' in run_name.lower():
            model_name = "SentimentClassifier_Advanced_glove"
        elif 'fasttext' in run_name.lower():
            model_name = "SentimentClassifier_Advanced_fasttext"
        else:
            model_name = "SentimentClassifier_Advanced"  # Par défaut
    
    model_type = determine_model_type(model_name, run_tags)
    logger.info(f"Type de modèle détecté: {model_type}, Nom: {model_name}")
    
    # Enregistrer dans le Model Registry
    try:
        # Vérifier si le modèle existe dans le registry
        try:
            registered_model = client.get_registered_model(model_name)
            logger.info(f"Modèle {model_name} trouvé dans le registry")
        except Exception:
            # Créer le modèle s'il n'existe pas
            logger.info(f"Création du modèle {model_name} dans le registry...")
            client.create_registered_model(model_name)
        
        # Vérifier si une version existe déjà pour ce run_id
        existing_version = None
        try:
            versions = client.search_model_versions(f"run_id='{run_id}'")
            for version in versions:
                if version.name == model_name:
                    existing_version = version
                    logger.info(f"Version existante trouvée: {version.version} pour le run {run_id}")
                    break
        except Exception as e:
            logger.warning(f"Erreur lors de la recherche de versions existantes: {e}")
        
        # Créer une nouvelle version si elle n'existe pas
        if existing_version is None:
            logger.info(f"Création d'une nouvelle version depuis le run {run_id}...")
            model_version = client.create_model_version(
                name=model_name,
                source=best_run.info.artifact_uri + "/model",
                run_id=run_id
            )
            version_number = model_version.version
            logger.info(f"Nouvelle version créée: {version_number}")
        else:
            version_number = existing_version.version
            logger.info(f"Utilisation de la version existante: {version_number}")
        
        # Définir l'alias "production" pour cette version
        client.set_registered_model_alias(
            name=model_name,
            alias="production",
            version=version_number
        )
        
        logger.info(f"✓ Alias 'production' défini pour {model_name} version {version_number} (run_id: {run_id})")
        
        # Optionnel: Copier le modèle dans app/api/model/
        logger.info("Copie du modèle vers app/api/model/...")
        run_tags = best_run.data.tags
        run_tags['mlflow.runId'] = run_id
        model_type = determine_model_type(model_name, run_tags)
        
        if copy_model_to_api(
            model_name=model_name,
            model_version=version_number,
            model_type=model_type,
            run_tags=run_tags,
            run_id=run_id,
            artifact_uri=best_run.info.artifact_uri
        ):
            logger.info("Modèle copié avec succès dans app/api/model/")
        else:
            logger.warning("Échec de la copie du modèle vers app/api/model/")
        
        return version_number
        
    except Exception as e:
        logger.error(f"Erreur lors de la définition de l'alias production: {e}", exc_info=True)
        raise


if __name__ == "__main__":
    select_best_model()

