#!/usr/bin/env python
"""
Script pour télécharger les embeddings GloVe et fastText.
"""
import urllib.request
import os
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def download_glove():
    """Télécharge les embeddings GloVe."""
    embeddings_dir = Path(__file__).parent.parent / "embeddings" / "glove"
    embeddings_dir.mkdir(parents=True, exist_ok=True)
    
    url = "https://nlp.stanford.edu/data/glove.6B.zip"
    zip_path = embeddings_dir / "glove.6B.zip"
    target_file = embeddings_dir / "glove.6B.100d.txt"
    
    if target_file.exists():
        logger.info(f"GloVe déjà téléchargé: {target_file}")
        return str(target_file)
    
    logger.info(f"Téléchargement de GloVe depuis {url}...")
    urllib.request.urlretrieve(url, str(zip_path))
    
    logger.info("Extraction...")
    import zipfile
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall(embeddings_dir)
    
    # Nettoyer le zip
    zip_path.unlink()
    
    logger.info(f"GloVe téléchargé et extrait: {target_file}")
    return str(target_file)


def download_fasttext():
    """Télécharge les embeddings fastText."""
    embeddings_dir = Path(__file__).parent.parent / "embeddings" / "fasttext"
    embeddings_dir.mkdir(parents=True, exist_ok=True)
    
    url = "https://dl.fbaipublicfiles.com/fasttext/vectors-english/crawl-300d-2M.vec.zip"
    zip_path = embeddings_dir / "fasttext.zip"
    
    logger.info(f"Téléchargement de fastText depuis {url}...")
    logger.warning("Le fichier fastText est volumineux (plusieurs GB)")
    
    # Pour fastText, on peut utiliser gensim pour un téléchargement plus facile
    try:
        import gensim.downloader as api
        
        logger.info("Téléchargement via gensim...")
        model = api.load("fasttext-wiki-news-subwords-300")
        
        # Sauvegarder dans un format utilisable
        output_path = embeddings_dir / "fasttext.vec"
        model.save_word2vec_format(str(output_path), binary=False)
        
        logger.info(f"fastText téléchargé: {output_path}")
        return str(output_path)
    except Exception as e:
        logger.error(f"Erreur lors du téléchargement fastText: {e}")
        logger.info("Alternative: télécharger manuellement depuis https://fasttext.cc/docs/en/pretrained-vectors.html")
        return None


if __name__ == "__main__":
    logger.info("=== Téléchargement des embeddings ===")
    
    glove_path = download_glove()
    fasttext_path = download_fasttext()
    
    logger.info("=== Téléchargement terminé ===")
    logger.info(f"GloVe: {glove_path}")
    if fasttext_path:
        logger.info(f"fastText: {fasttext_path}")

