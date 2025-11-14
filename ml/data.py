"""
Module pour le chargement et la préparation des données.
"""
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from pathlib import Path
import logging

logger = logging.getLogger(__name__)


def load_twitter_dataset(csv_path: str, sample_size: int = None) -> pd.DataFrame:
    """
    Charge le dataset Twitter sentiment.
    
    Args:
        csv_path: Chemin vers le fichier CSV
        sample_size: Nombre d'échantillons à charger (None = tout le dataset)
    
    Returns:
        DataFrame avec les colonnes: sentiment, text
    """
    logger.info(f"Chargement du dataset depuis {csv_path}")
    
    # Le dataset a les colonnes: sentiment, id, date, query, user, text
    # Format: "0" ou "4" pour le sentiment (0 = négatif, 4 = positif)
    # On va charger par chunks pour gérer le gros fichier
    chunks = []
    chunk_size = 50000
    
    for chunk in pd.read_csv(
        csv_path,
        encoding='latin-1',
        names=['sentiment', 'id', 'date', 'query', 'user', 'text'],
        chunksize=chunk_size
    ):
        chunks.append(chunk)

    df = pd.concat(chunks, ignore_index=True)

    # Échantillonnage aléatoire global si demandé
    if sample_size and len(df) > sample_size:
        df = df.sample(n=sample_size, random_state=42).reset_index(drop=True)
    
    # Convertir le sentiment: 0 -> 0 (négatif), 4 -> 1 (positif)
    # Supporte labels en int ou str
    df['sentiment'] = df['sentiment'].map({0: 0, 4: 1, '0': 0, '4': 1})
    # Filtrer toute ligne avec label invalide
    df = df[df['sentiment'].isin([0, 1])].reset_index(drop=True)
    
    # Garder seulement sentiment et text
    df = df[['sentiment', 'text']].copy()
    
    # Nettoyer les valeurs manquantes
    df = df.dropna(subset=['text'])
    df = df[df['text'].str.strip() != ''].reset_index(drop=True)
    
    logger.info(f"Dataset chargé: {len(df)} échantillons")
    logger.info(f"Distribution des sentiments: {df['sentiment'].value_counts().to_dict()}")
    
    return df


def split_data(
    df: pd.DataFrame,
    test_size: float = 0.2,
    val_size: float = 0.1,
    random_state: int = 42
) -> tuple:
    """
    Divise les données en train/validation/test avec stratification.
    
    Args:
        df: DataFrame avec colonnes 'sentiment' et 'text'
        test_size: Proportion pour le test set
        val_size: Proportion pour le validation set (parmi le train restant)
        random_state: Seed pour la reproductibilité
    
    Returns:
        Tuple (train_df, val_df, test_df)
    """
    logger.info("Division des données en train/validation/test")
    
    # Séparation train+val / test
    train_val_df, test_df = train_test_split(
        df,
        test_size=test_size,
        stratify=df['sentiment'],
        random_state=random_state
    )
    
    # Séparation train / val
    train_df, val_df = train_test_split(
        train_val_df,
        test_size=val_size / (1 - test_size),  # Ajuster pour que val soit val_size du total
        stratify=train_val_df['sentiment'],
        random_state=random_state
    )
    
    logger.info(f"Train: {len(train_df)} échantillons")
    logger.info(f"Validation: {len(val_df)} échantillons")
    logger.info(f"Test: {len(test_df)} échantillons")
    
    return train_df, val_df, test_df


def save_splits(train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame, output_dir: str):
    """
    Sauvegarde les splits dans des fichiers CSV.
    
    Args:
        train_df: DataFrame d'entraînement
        val_df: DataFrame de validation
        test_df: DataFrame de test
        output_dir: Répertoire de sortie
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    train_df.to_csv(output_path / "train.csv", index=False)
    val_df.to_csv(output_path / "val.csv", index=False)
    test_df.to_csv(output_path / "test.csv", index=False)
    
    logger.info(f"Splits sauvegardés dans {output_dir}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    # Charger et diviser les données
    df = load_twitter_dataset(
        "training.1600000.processed.noemoticon.csv",
        sample_size=100000  # Pour commencer, on peut ajuster
    )
    
    train_df, val_df, test_df = split_data(df)
    
    # Sauvegarder
    save_splits(train_df, val_df, test_df, "data/processed")

