"""
Technical validation tests for ModelTrainer class.

These tests validate:
- Model instantiation (Logistic Regression, Naive Bayes, etc.)
- Training workflow and MLflow integration
- Prediction functionality
- Error handling for unsupported models or missing libraries
"""

import pytest
import numpy as np
from scipy import sparse
from unittest.mock import MagicMock, patch
import sys

# On importe les classes nécessaires de sklearn pour les assertions
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB

# On importe votre classe ModelTrainer
from spam_detection.model_trainer import ModelTrainer


class TestModelTrainer:
    """Test suite for ModelTrainer technical validation."""

    # ---------------------------------------------------------------------
    # Fixtures
    # ---------------------------------------------------------------------
    @pytest.fixture
    def trainer(self):
        """
        Fixture to provide a fresh ModelTrainer instance.
        Validates that __init__ does NOT require Evaluator.
        """
        return ModelTrainer()

    @pytest.fixture
    def dummy_data(self):
        """
        Fixture to provide dummy sparse training data.
        Returns (X, y) where X is (10, 5) sparse matrix and y is (10,) array.
        """
        # Create a random sparse matrix (10 samples, 5 features)
        X = sparse.random(10, 5, density=0.5, format='csr')
        # Create binary labels (0 or 1)
        y = np.random.randint(0, 2, size=10)
        return X, y

    # ---------------------------------------------------------------------
    # Initialization & Model Creation Tests
    # ---------------------------------------------------------------------
    def test_initialization(self, trainer):
        """Test that trainer initializes successfully independent of Evaluator."""
        assert isinstance(trainer.trained_models, dict)
        assert len(trainer.trained_models) == 0
        assert not hasattr(trainer, 'evaluator'), "ModelTrainer should not depend on Evaluator in __init__"

    def test_create_model_logistic_regression(self, trainer):
        """Test creation of Logistic Regression (Baseline)."""
        model = trainer.create_model("logistic_regression")
        assert isinstance(model, LogisticRegression)
        # Check default parameter from config/class
        assert model.max_iter == 1000

    def test_create_model_unsupported_raises_error(self, trainer):
        """Test that requesting an unknown model type raises ValueError."""
        with pytest.raises(ValueError, match="Unsupported model type"):
            # Trying Naive Bayes should now raise an error as it's removed
            trainer.create_model("naive_bayes")

    # ---------------------------------------------------------------------
    # Training Workflow Tests
    # ---------------------------------------------------------------------
    @patch("spam_detection.model_trainer.mlflow")
    def test_train_model_success(self, mock_mlflow, trainer, dummy_data):
        """Test successful training of a model."""
        X, y = dummy_data
        
        # Train model
        model = trainer.train_model(X, y, model_type="logistic_regression")
        
        # Check model is stored
        assert "logistic_regression" in trainer.trained_models
        assert trainer.trained_models["logistic_regression"] == model
        
        # Check model is fitted
        assert hasattr(model, "classes_") or hasattr(model, "coef_")

    @patch("spam_detection.model_trainer.mlflow")
    def test_train_model_mlflow_logging(self, mock_mlflow, trainer, dummy_data):
        """Test that MLflow parameters and metrics are logged."""
        X, y = dummy_data
        
        # Simulate active run
        mock_mlflow.active_run.return_value = True
        
        trainer.train_model(X, y, model_type="logistic_regression", C=0.8)
        
        # Check param logging
        assert mock_mlflow.log_params.called
        call_args = mock_mlflow.log_params.call_args[0][0]
        assert call_args['model_type'] == "logistic_regression"
        assert call_args['n_features'] == 5
        
        # Check metric logging (train_accuracy)
        assert mock_mlflow.log_metric.called
        assert "train_accuracy" in mock_mlflow.log_metric.call_args[0]

    def test_train_model_updates_stored_model(self, trainer, dummy_data):
        """Test that retraining updates the stored model with new parameters."""
        X, y = dummy_data
        
        # Train first time with default C (usually 1.0)
        model1 = trainer.train_model(X, y, model_type="logistic_regression", C=1.0)
        assert trainer.trained_models["logistic_regression"].C == 1.0
        
        # Train second time (overwrite) with different C
        model2 = trainer.train_model(X, y, model_type="logistic_regression", C=0.5)
        
        assert trainer.trained_models["logistic_regression"] == model2
        assert trainer.trained_models["logistic_regression"].C == 0.5
        assert model1 is not model2

    # ---------------------------------------------------------------------
    # Prediction Tests
    # ---------------------------------------------------------------------
    def test_predict_success(self, trainer, dummy_data):
        """Test generating predictions."""
        X, y = dummy_data
        
        # Train first
        model = trainer.train_model(X, y, model_type="logistic_regression")
        
        # Predict
        preds = trainer.predict(model, X)
        
        assert isinstance(preds, np.ndarray)
        assert len(preds) == X.shape[0]
        # Verify predictions are binary (0 or 1)
        unique_preds = np.unique(preds)
        assert set(unique_preds).issubset({0, 1})

# =============================================================================
# RUN TESTS
# =============================================================================

if __name__ == "__main__":
    sys.exit(pytest.main(["-v", __file__]))