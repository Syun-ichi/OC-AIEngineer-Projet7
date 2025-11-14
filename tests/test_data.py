"""
Tests pour le module de chargement de données.
"""
import pytest
import pandas as pd
from pathlib import Path
from ml.data import split_data


def test_split_data():
    """Test la division des données."""
    # Créer un DataFrame de test
    df = pd.DataFrame({
        'sentiment': [0, 0, 0, 1, 1, 1, 0, 1] * 10,
        'text': ['text'] * 80
    })
    
    train_df, val_df, test_df = split_data(df, test_size=0.2, val_size=0.1)
    
    assert len(train_df) > 0
    assert len(val_df) > 0
    assert len(test_df) > 0
    assert len(train_df) + len(val_df) + len(test_df) == len(df)
    
    # Vérifier la stratification (à peu près)
    train_pos_ratio = train_df['sentiment'].mean()
    test_pos_ratio = test_df['sentiment'].mean()
    
    # Les ratios devraient être proches
    assert abs(train_pos_ratio - test_pos_ratio) < 0.2

