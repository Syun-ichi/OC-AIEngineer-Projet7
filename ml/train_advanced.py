"""
Script d'entraînement pour le modèle avancé: CNN/BiLSTM avec embeddings pré-entraînés.
"""
import sys
import os
from pathlib import Path
import pandas as pd
import numpy as np
import logging
import time

# Force usage of tf_keras (legacy Keras 2) to ensure TFLite compatibility
os.environ["TF_USE_LEGACY_KERAS"] = "1"

import tensorflow as tf

try:
    import tf_keras as keras
    from tf_keras import layers, callbacks
    from tf_keras.preprocessing.text import Tokenizer
    from tf_keras.preprocessing.sequence import pad_sequences
    print("Utilisation de tf_keras (Keras 2 compatible)")
except ImportError:
    print("tf_keras non trouvé, utilisation de tensorflow.keras standard (peut causer des problèmes de conversion TFLite avec TF 2.16+)")
    from tensorflow import keras
    from tensorflow.keras import layers, callbacks
    from tensorflow.keras.preprocessing.text import Tokenizer
    from tensorflow.keras.preprocessing.sequence import pad_sequences

import mlflow
import mlflow.keras
import matplotlib
matplotlib.use('Agg')  # Backend non-interactif pour éviter les problèmes
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_curve, auc, classification_report

# Ajouter le répertoire racine au path
sys.path.insert(0, str(Path(__file__).parent.parent))

from ml.metrics import compute_metrics, get_confusion_matrix
from mlflow_config import start_run

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Configuration
MAX_SEQUENCE_LENGTH = 100
EMBEDDING_DIM = 100
VOCAB_SIZE = 10000


def load_glove_embeddings(glove_path: str, word_index: dict, vocab_size: int):
    """
    Charge les embeddings GloVe.
    
    Args:
        glove_path: Chemin vers le fichier GloVe
        word_index: Dictionnaire word -> index du tokenizer
        vocab_size: Taille du vocabulaire
    
    Returns:
        Matrice d'embeddings
    """
    logger.info(f"Chargement des embeddings GloVe depuis {glove_path}")
    
    embeddings_index = {}
    with open(glove_path, 'r', encoding='utf-8') as f:
        for line in f:
            values = line.split()
            word = values[0]
            coefs = np.asarray(values[1:], dtype='float32')
            embeddings_index[word] = coefs
    
    logger.info(f"Trouvé {len(embeddings_index)} vecteurs de mots.")
    
    # Créer la matrice d'embeddings
    embedding_matrix = np.zeros((vocab_size, EMBEDDING_DIM))
    for word, i in word_index.items():
        if i < vocab_size:
            embedding_vector = embeddings_index.get(word)
            if embedding_vector is not None:
                embedding_matrix[i] = embedding_vector
    
    return embedding_matrix


def load_fasttext_embeddings(fasttext_path: str, word_index: dict, vocab_size: int):
    """
    Charge les embeddings fastText.
    
    Args:
        fasttext_path: Chemin vers le fichier fastText
        word_index: Dictionnaire word -> index du tokenizer
        vocab_size: Taille du vocabulaire
    
    Returns:
        Matrice d'embeddings
    """
    logger.info(f"Chargement des embeddings fastText depuis {fasttext_path}")
    
    embeddings_index = {}
    try:
        import gensim
        model = gensim.models.KeyedVectors.load_word2vec_format(fasttext_path, binary=False)
        for word in model.key_to_index:
            embeddings_index[word] = model[word]
    except Exception as e:
        logger.error(f"Erreur lors du chargement fastText: {e}")
        return None
    
    logger.info(f"Trouvé {len(embeddings_index)} vecteurs de mots.")
    
    # Créer la matrice d'embeddings
    embedding_matrix = np.zeros((vocab_size, EMBEDDING_DIM))
    for word, i in word_index.items():
        if i < vocab_size:
            if word in embeddings_index:
                embedding_matrix[i] = embeddings_index[word]
    
    return embedding_matrix


def prepare_data(train_df: pd.DataFrame, val_df: pd.DataFrame):
    """
    Prépare les données pour l'entraînement.
    
    Returns:
        X_train, X_val, y_train, y_val, tokenizer
    """
    logger.info("Préparation des données...")
    
    # Tokenizer
    tokenizer = Tokenizer(num_words=VOCAB_SIZE, oov_token="<OOV>")
    tokenizer.fit_on_texts(train_df['text_processed'].values)
    
    # Séquences
    X_train = tokenizer.texts_to_sequences(train_df['text_processed'].values)
    X_val = tokenizer.texts_to_sequences(val_df['text_processed'].values)
    
    # Padding
    X_train = pad_sequences(X_train, maxlen=MAX_SEQUENCE_LENGTH, padding='post', truncating='post')
    X_val = pad_sequences(X_val, maxlen=MAX_SEQUENCE_LENGTH, padding='post', truncating='post')
    
    # Labels
    y_train = train_df['sentiment'].values
    y_val = val_df['sentiment'].values
    
    logger.info(f"Forme X_train: {X_train.shape}")
    logger.info(f"Forme X_val: {X_val.shape}")
    
    return X_train, X_val, y_train, y_val, tokenizer


def build_model(embedding_matrix=None, embedding_type='glove'):
    """
    Construit le modèle CNN/BiLSTM.
    
    Args:
        embedding_matrix: Matrice d'embeddings pré-entraînés
        embedding_type: Type d'embedding ('glove' ou 'fasttext')
    
    Returns:
        Modèle Keras compilé
    """
    logger.info(f"Construction du modèle avec {embedding_type}...")
    
    # Nous utilisons l'API fonctionnelle pour définir explicitement l'input
    inputs = keras.Input(shape=(MAX_SEQUENCE_LENGTH,), dtype="int32")

    # Couche d'embedding
    x = layers.Embedding(
        input_dim=VOCAB_SIZE,
        output_dim=EMBEDDING_DIM,
        weights=[embedding_matrix] if embedding_matrix is not None else None,
        trainable=embedding_matrix is None  # Entraîner si pas d'embeddings pré-entraînés
    )(inputs)

    # Dropout
    x = layers.Dropout(0.3)(x)

    # CNN 1D (garde la dimension temporelle pour le LSTM)
    x = layers.Conv1D(128, 5, activation='relu')(x)
    x = layers.Dropout(0.3)(x)

    # BiLSTM (traite les séquences)
    # NOTE: unroll=True est essentiel pour la compatibilité TFLite standard sans Flex Delegates
    # pour éviter les ops TensorList dynamiques.
    x = layers.Bidirectional(layers.LSTM(64, return_sequences=True, unroll=True))(x)
    x = layers.Bidirectional(layers.LSTM(32, unroll=True))(x)

    # Dense layers
    x = layers.Dense(64, activation='relu')(x)
    x = layers.Dropout(0.5)(x)
    x = layers.Dense(32, activation='relu')(x)
    x = layers.Dropout(0.3)(x)

    # Output
    outputs = layers.Dense(1, activation='sigmoid')(x)

    model = keras.Model(inputs=inputs, outputs=outputs)
    
    model.compile(
        optimizer='adam',
        loss='binary_crossentropy',
        metrics=['accuracy', keras.metrics.Precision(), keras.metrics.Recall()]
    )
    
    return model


def train_model(X_train, X_val, y_train, y_val, embedding_matrix, embedding_type):
    """
    Entraîne le modèle.
    
    Returns:
        Modèle entraîné et historique
    """
    logger.info("=== Entraînement du modèle avancé ===")
    
    # Construire le modèle
    model = build_model(embedding_matrix, embedding_type)
    
    # Callbacks
    early_stopping = callbacks.EarlyStopping(
        monitor='val_loss',
        patience=5,
        restore_best_weights=True
    )
    
    reduce_lr = callbacks.ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.2,
        patience=3,
        min_lr=1e-7
    )
    
    # Entraînement
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=20,
        batch_size=64,
        callbacks=[early_stopping, reduce_lr],
        verbose=1
    )
    
    return model, history


def evaluate_model(model, X_val, y_val):
    """Évalue le modèle."""
    y_val_proba = model.predict(X_val, verbose=0)
    y_val_pred = (y_val_proba > 0.5).astype(int).flatten()
    y_val_proba_flat = y_val_proba.flatten()
    
    metrics = compute_metrics(y_val, y_val_pred, y_val_proba_flat)
    
    # Matrice de confusion
    cm = get_confusion_matrix(y_val, y_val_pred)
    
    return metrics, cm, y_val_pred, y_val_proba_flat


def plot_training_history(history, output_path: str):
    """Génère des graphiques de l'historique d'entraînement."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    
    # Loss
    axes[0].plot(history.history['loss'], label='Train Loss')
    axes[0].plot(history.history['val_loss'], label='Val Loss')
    axes[0].set_title('Model Loss')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].legend()
    
    # Accuracy
    axes[1].plot(history.history['accuracy'], label='Train Accuracy')
    axes[1].plot(history.history['val_accuracy'], label='Val Accuracy')
    axes[1].set_title('Model Accuracy')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Accuracy')
    axes[1].legend()
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    logger.info(f"Graphiques sauvegardés dans {output_path}")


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
    report = classification_report(y_true, y_pred, 
                                   target_names=['Negative', 'Positive'])
    
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write("Rapport de classification\n")
        f.write("=" * 50 + "\n\n")
        f.write(report)
    
    logger.info(f"Rapport de classification sauvegardé: {output_path}")


def load_data():
    """Charge les données."""
    data_dir = Path(__file__).parent.parent / "data" / "processed"
    
    train_df = pd.read_csv(data_dir / "train.csv")
    val_df = pd.read_csv(data_dir / "val.csv")
    
    return train_df, val_df


def export_to_tflite(model, output_path: str):
    """
    Convertit le modèle Keras en TFLite.
    """
    logger.info(f"Conversion du modèle en TFLite vers {output_path}...")
    try:
        converter = tf.lite.TFLiteConverter.from_keras_model(model)

        # Optimisations par défaut
        converter.optimizations = [tf.lite.Optimize.DEFAULT]

        tflite_model = converter.convert()

        with open(output_path, "wb") as f:
            f.write(tflite_model)

        size_kb = len(tflite_model) / 1024
        logger.info(f"Modèle TFLite sauvegardé avec succès. Taille: {size_kb:.2f} KB")
        return True
    except Exception as e:
        logger.error(f"Erreur lors de la conversion TFLite: {e}")
        return False


def main(embedding_type='glove', tflite_output=None):
    """
    Point d'entrée principal.
    
    Args:
        embedding_type: 'glove' ou 'fasttext'
        tflite_output: Chemin optionnel pour sauvegarder le modèle TFLite
    """
    start_time = time.time()  # Mesurer le temps de début
    
    try:
        # Charger les données
        train_df, val_df = load_data()
        
        # Préparer les données
        X_train, X_val, y_train, y_val, tokenizer = prepare_data(train_df, val_df)
        
        # Charger les embeddings
        embedding_matrix = None
        if embedding_type == 'glove':
            glove_path = Path(__file__).parent.parent / "embeddings" / "glove.6B.100d.txt"
            if glove_path.exists():
                embedding_matrix = load_glove_embeddings(
                    str(glove_path),
                    tokenizer.word_index,
                    VOCAB_SIZE
                )
            else:
                logger.warning(f"Fichier GloVe non trouvé: {glove_path}")
        elif embedding_type == 'fasttext':
            fasttext_path = Path(__file__).parent.parent / "embeddings" / "fasttext.txt"
            if fasttext_path.exists():
                embedding_matrix = load_fasttext_embeddings(
                    str(fasttext_path),
                    tokenizer.word_index,
                    VOCAB_SIZE
                )
            else:
                logger.warning(f"Fichier fastText non trouvé: {fasttext_path}")
        
        # Entraîner
        model, history = train_model(X_train, X_val, y_train, y_val, embedding_matrix, embedding_type)
        
        # Évaluer
        metrics, cm, y_val_pred, y_val_proba = evaluate_model(model, X_val, y_val)
        
        logger.info("Métriques de validation:")
        for key, value in metrics.items():
            logger.info(f"  {key}: {value:.4f}")

        # Exporter en TFLite si demandé
        if tflite_output:
            export_to_tflite(model, tflite_output)
        
        # Graphiques
        plots_dir = Path(__file__).parent.parent / "plots"
        plots_dir.mkdir(exist_ok=True)
        plot_path = plots_dir / f"training_history_{embedding_type}.png"
        plot_training_history(history, str(plot_path))
        
        # Logger dans MLflow
        with start_run(run_name=f"advanced_model_{embedding_type}"):
            mlflow.log_params({
                'embedding_type': embedding_type,
                'max_sequence_length': MAX_SEQUENCE_LENGTH,
                'vocab_size': VOCAB_SIZE,
                'embedding_dim': EMBEDDING_DIM,
            })
            
            # Calculer et logger la durée d'exécution
            elapsed_time = time.time() - start_time
            mlflow.log_metric("training_duration_seconds", elapsed_time)
            mlflow.log_metric("training_duration_minutes", elapsed_time / 60)
            logger.info(f"Durée totale d'exécution: {elapsed_time:.2f} secondes ({elapsed_time/60:.2f} minutes)")
            
            mlflow.log_metrics(metrics)
            
            # Créer un répertoire temporaire pour les artifacts
            import tempfile
            import joblib
            with tempfile.TemporaryDirectory() as temp_dir:
                temp_path = Path(temp_dir)
                
                # Logger l'historique d'entraînement
                mlflow.log_artifact(str(plot_path), "plots")
                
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
                
                # Sauvegarder le tokenizer temporairement pour le logger dans MLflow
                temp_tokenizer_path = temp_path / f"tokenizer_{embedding_type}.pkl"
                joblib.dump(tokenizer, temp_tokenizer_path)
                
                # Logger le tokenizer comme artefact dans MLflow
                mlflow.log_artifact(str(temp_tokenizer_path), artifact_path="tokenizers")
                logger.info(f"Tokenizer loggé dans MLflow comme artefact: tokenizers/tokenizer_{embedding_type}.pkl")
                
                # Copier aussi dans le répertoire local pour usage local
                local_tokenizer_path = Path(__file__).parent.parent / "models" / f"tokenizer_{embedding_type}.pkl"
                local_tokenizer_path.parent.mkdir(parents=True, exist_ok=True)
                import shutil
                shutil.copy2(temp_tokenizer_path, local_tokenizer_path)
                logger.info(f"Tokenizer également sauvegardé localement dans {local_tokenizer_path}")

                # Si TFLite généré, le logger
                if tflite_output and os.path.exists(tflite_output):
                    mlflow.log_artifact(tflite_output, artifact_path="models")
                    logger.info(f"Modèle TFLite loggé dans MLflow: {tflite_output}")
            
            # Créer une signature manuelle pour le modèle Keras
            from mlflow.models import ModelSignature
            from mlflow.types import Schema, TensorSpec
            
            # Le modèle attend des séquences d'entiers de forme (batch_size, MAX_SEQUENCE_LENGTH)
            input_schema = Schema([
                TensorSpec(np.dtype('int32'), [-1, MAX_SEQUENCE_LENGTH], "input_sequences")
            ])
            # Le modèle retourne des probabilités de forme (batch_size, 1)
            output_schema = Schema([
                TensorSpec(np.dtype('float32'), [-1, 1], "predictions")
            ])
            signature = ModelSignature(inputs=input_schema, outputs=output_schema)
            
            # Log du modèle avec signature manuelle
            mlflow.keras.log_model(
                model,
                name="model",
                registered_model_name=f"SentimentClassifier_Advanced_{embedding_type}",
                signature=signature
            )
            logger.info("Modèle loggé avec signature dans MLflow")
            
            logger.info("Modèle et artifacts loggés dans MLflow")
        
    except Exception as e:
        logger.error(f"Erreur lors de l'entraînement: {e}", exc_info=True)
        raise


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument('--embedding', choices=['glove', 'fasttext'], default='glove')
    parser.add_argument('--tflite_output', type=str, help='Path to save TFLite model')
    args = parser.parse_args()
    
    main(embedding_type=args.embedding, tflite_output=args.tflite_output)
