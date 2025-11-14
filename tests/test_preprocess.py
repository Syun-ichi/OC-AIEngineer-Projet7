"""
Tests pour le module de prétraitement.
"""
import pytest
from ml.preprocess import TextPreprocessor


def test_text_preprocessor_clean():
    """Test le nettoyage de texte."""
    preprocessor = TextPreprocessor(remove_stopwords=False, stem=False)
    
    text = "@user Check out this link: http://example.com #awesome tweet!!!"
    cleaned = preprocessor.clean_text(text)
    
    assert "http://example.com" not in cleaned
    assert "@user" not in cleaned
    assert "#awesome" not in cleaned
    assert "!!!" not in cleaned


def test_text_preprocessor_tokenize():
    """Test la tokenisation."""
    preprocessor = TextPreprocessor(remove_stopwords=True, stem=False)
    
    text = "I love this airline so much"
    tokens = preprocessor.tokenize(text)
    
    assert "love" in tokens
    assert "airline" in tokens
    # Les stopwords devraient être supprimés
    assert "I" not in tokens or len(tokens) < 5


def test_text_preprocessor_full():
    """Test le pipeline complet."""
    preprocessor = TextPreprocessor(remove_stopwords=True, stem=False)
    
    text = "@user I loooove this product! http://example.com"
    processed = preprocessor.preprocess(text)
    
    assert isinstance(processed, str)
    assert len(processed) > 0
    assert "@user" not in processed
    assert "http://example.com" not in processed


def test_text_preprocessor_batch():
    """Test le traitement par batch."""
    preprocessor = TextPreprocessor(remove_stopwords=False, stem=False)
    
    texts = [
        "@user tweet 1",
        "@user tweet 2 http://example.com"
    ]
    
    processed = preprocessor.preprocess_batch(texts)
    
    assert len(processed) == 2
    assert isinstance(processed[0], str)

