"""
Shared fixtures for Spam Detection test modules.
"""

import pytest
import numpy as np
import pandas as pd

# On simule la config si elle n'est pas accessible
try:
    from utils.config import RANDOM_STATE
except ImportError:
    RANDOM_STATE = 42

@pytest.fixture
def sample_X_y():
    """
    Create synthetic feature matrix X and binary target y.
    
    Context: Spam Detection (Binary Classification)
    X: 50 samples, 10 features (simulating word counts)
    y: 50 binary labels (0=Ham, 1=Spam)
    """
    np.random.seed(RANDOM_STATE)
    n_samples = 50
    n_features = 10
    
    # X simule une matrice TF-IDF ou CountVectorizer (valeurs positives)
    X = np.random.rand(n_samples, n_features)
    
    # y simule les labels (0 ou 1)
    # On force un léger déséquilibre (plus de 0 que de 1) pour tester le StratifiedKFold
    y = np.random.choice([0, 1], size=n_samples, p=[0.7, 0.3])
    
    return X, y

@pytest.fixture
def sample_predictions():
    """
    Create sample predictions for evaluation testing.
    Returns (y_true, y_pred)
    """
    y_true = np.array([0, 1, 0, 1, 0, 1, 0, 0, 1, 1])
    # On introduit quelques erreurs volontaires
    y_pred = np.array([0, 1, 0, 0, 0, 1, 1, 0, 1, 1])
    return y_true, y_pred