"""
Script d'entraînement pour le modèle avancé: CNN/BiLSTM avec embeddings pré-entraînés.
"""
import sys
from pathlib import Path
import pandas as pd
import numpy as np
import logging
import os

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, callbacks
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
import mlflow
import mlflow.keras

# Ajouter le répertoire racine au path
sys.path.insert(0, str(Path(__file__).parent.parent))

from ml.metrics import compute_metrics, get_confusion_matrix
from mlflow_config import start_run
import matplotlib.pyplot as plt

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
    
    model = keras.Sequential([
        # Couche d'embedding
        layers.Embedding(
            input_dim=VOCAB_SIZE,
            output_dim=EMBEDDING_DIM,
            weights=[embedding_matrix] if embedding_matrix is not None else None,
            trainable=embedding_matrix is None  # Entraîner si pas d'embeddings pré-entraînés
        ),
        # Dropout
        layers.Dropout(0.3),
        # CNN 1D (garde la dimension temporelle pour le LSTM)
        layers.Conv1D(128, 5, activation='relu'),
        layers.Dropout(0.3),
        # BiLSTM (traite les séquences)
        layers.Bidirectional(layers.LSTM(64, return_sequences=True)),
        layers.Bidirectional(layers.LSTM(32)),
        # Dense layers
        layers.Dense(64, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(32, activation='relu'),
        layers.Dropout(0.3),
        # Output
        layers.Dense(1, activation='sigmoid')
    ])
    
    model.compile(
        optimizer='adam',
        loss='binary_crossentropy',
        metrics=['accuracy', tf.keras.metrics.Precision(), tf.keras.metrics.Recall()]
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
    
    metrics = compute_metrics(y_val, y_val_pred, y_val_proba.flatten())
    
    # Matrice de confusion
    cm = get_confusion_matrix(y_val, y_val_pred)
    
    return metrics, cm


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
    plt.savefig(output_path)
    plt.close()
    logger.info(f"Graphiques sauvegardés dans {output_path}")


def load_data():
    """Charge les données."""
    data_dir = Path(__file__).parent.parent / "data" / "processed"
    
    train_df = pd.read_csv(data_dir / "train.csv")
    val_df = pd.read_csv(data_dir / "val.csv")
    
    return train_df, val_df


def main(embedding_type='glove'):
    """
    Point d'entrée principal.
    
    Args:
        embedding_type: 'glove' ou 'fasttext'
    """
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
        metrics, cm = evaluate_model(model, X_val, y_val)
        
        logger.info("Métriques de validation:")
        for key, value in metrics.items():
            logger.info(f"  {key}: {value:.4f}")
        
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
            
            mlflow.log_metrics(metrics)
            
            mlflow.log_artifact(str(plot_path))
            
            # Log du modèle avec gestion d'erreur pour les problèmes de chemin Windows
            # Essayer d'abord avec input_example, puis fallback sans signature
            try:
                # Créer un exemple d'entrée pour la signature du modèle
                input_example = np.array([X_val[0]], dtype=np.int32)
                
                mlflow.keras.log_model(
                    model,
                    name="model",
                    registered_model_name="SentimentClassifier_Advanced",
                    input_example=input_example
                )
            except (FileNotFoundError, OSError) as e:
                # Fallback: logger sans input_example si problème de chemin Windows
                logger.warning(f"Impossible de sauvegarder input_example (problème de chemin Windows): {e}")
                logger.info("Logging du modèle sans signature (le modèle fonctionnera quand même)")
                mlflow.keras.log_model(
                    model,
                    name="model",
                    registered_model_name="SentimentClassifier_Advanced"
                )
        
        # Sauvegarder le tokenizer
        tokenizer_path = Path(__file__).parent.parent / "models" / f"tokenizer_{embedding_type}.pkl"
        import joblib
        joblib.dump(tokenizer, tokenizer_path)
        logger.info(f"Tokenizer sauvegardé dans {tokenizer_path}")
        
    except Exception as e:
        logger.error(f"Erreur lors de l'entraînement: {e}", exc_info=True)
        raise


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument('--embedding', choices=['glove', 'fasttext'], default='glove')
    args = parser.parse_args()
    
    main(embedding_type=args.embedding)

