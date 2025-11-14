#!/usr/bin/env python
"""
Script pour préparer les données: chargement, nettoyage et split.
"""
import sys
from pathlib import Path
import logging

# Ajouter le répertoire racine au path
sys.path.insert(0, str(Path(__file__).parent.parent))

from ml.data import load_twitter_dataset, split_data, save_splits
from ml.preprocess import TextPreprocessor

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def main():
    """Point d'entrée principal."""
    logger.info("=== Préparation des données ===")
    
    # Chemins
    csv_path = Path(__file__).parent.parent / "training.1600000.processed.noemoticon.csv"
    output_dir = Path(__file__).parent.parent / "data" / "processed"
    
    if not csv_path.exists():
        logger.error(f"Fichier CSV non trouvé: {csv_path}")
        return
    
    # Charger les données (on limite à 100k pour commencer)
    logger.info("Chargement du dataset...")
    df = load_twitter_dataset(str(csv_path), sample_size=100000)
    
    # Prétraiter les textes
    logger.info("Prétraitement des textes...")
    preprocessor = TextPreprocessor(remove_stopwords=True, stem=False)
    df['text_processed'] = df['text'].apply(preprocessor.preprocess)
    
    # Supprimer les textes vides après prétraitement
    df = df[df['text_processed'].str.strip() != ''].reset_index(drop=True)
    
    # Diviser en train/val/test
    logger.info("Division en train/val/test...")
    train_df, val_df, test_df = split_data(df)
    
    # Sauvegarder
    logger.info("Sauvegarde des splits...")
    save_splits(train_df, val_df, test_df, str(output_dir))
    
    logger.info("=== Préparation terminée ===")


if __name__ == "__main__":
    main()

