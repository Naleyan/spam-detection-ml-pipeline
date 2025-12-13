"""
Technical validation tests for Evaluator class (Spam Detection).

These tests validate the classification evaluation functionality including
metrics calculation (Precision/Recall/F1), stratified cross-validation, 
and hyperparameter optimization.
"""

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

from src.spam_detection.evaluator import Evaluator

class TestEvaluator:
    """Test suite for Evaluator technical validation."""
    
    def test_calculate_metrics_basic(self, sample_predictions):
        """Test basic classification metrics calculation."""
        evaluator = Evaluator()
        y_true, y_pred = sample_predictions
        
        # Calculate metrics
        metrics = evaluator.calculate_metrics(y_true, y_pred)
        
        # Assertions structurelles
        assert isinstance(metrics, dict), "Should return dictionary"
        assert 'accuracy' in metrics, "Should include Accuracy"
        assert 'precision' in metrics, "Should include Precision"
        assert 'recall' in metrics, "Should include Recall"
        assert 'f1_score' in metrics, "Should include F1-Score"
        
        # Assertions de type et range
        for metric_name, value in metrics.items():
            assert isinstance(value, (int, float)), f"{metric_name} should be numeric"
            assert 0.0 <= value <= 1.0, f"{metric_name} should be between 0 and 1"

    def test_calculate_metrics_perfect_predictions(self):
        """Test metrics with perfect predictions."""
        evaluator = Evaluator()
        
        # Perfect predictions (Identity)
        y_true = np.array([0, 1, 0, 1, 1])
        y_pred = y_true.copy()
        
        metrics = evaluator.calculate_metrics(y_true, y_pred)
        
        # Pour une prédiction parfaite, tout doit être à 1.0
        assert metrics['accuracy'] == 1.0
        assert metrics['precision'] == 1.0
        assert metrics['recall'] == 1.0
        assert metrics['f1_score'] == 1.0

    def test_calculate_metrics_zero_division(self):
        """
        Test metrics calculation when model predicts only one class.
        This tests if zero_division is handled correctly (no crash).
        """
        evaluator = Evaluator()
        
        # Vraies valeurs mixtes
        y_true = np.array([0, 1, 0, 1])
        # Le modèle prédit uniquement 0 (Aucun positif -> Precision/Recall indéfinis)
        y_pred = np.array([0, 0, 0, 0])
        
        metrics = evaluator.calculate_metrics(y_true, y_pred)
        
        assert metrics['precision'] == 0.0
        assert metrics['recall'] == 0.0
        assert metrics['f1_score'] == 0.0
        assert metrics['accuracy'] == 0.5  # 2 bons sur 4

    def test_cross_validate_model(self, sample_X_y):
        """
        Test cross-validation functionality.
        Unlike AirQuality, we don't need 'groups' here, but we check for StratifiedKFold logic implicitly.
        """
        evaluator = Evaluator()
        X, y = sample_X_y
        
        # Use Logistic Regression (Standard for Spam) instead of LinearRegression
        model = LogisticRegression()
        
        # Perform cross-validation
        cv_results = evaluator.cross_validate_model(model, X, y)
        
        # Assertions
        assert isinstance(cv_results, dict), "Should return dictionary"
        
        # Check that expected aggregated metrics are present
        # Note: On vérifie f1_score qui est la métrique clé du spam
        expected_metrics = ['accuracy_mean', 'precision_mean', 'recall_mean', 'f1_score_mean', 'f1_score_std']
        
        for metric in expected_metrics:
            assert metric in cv_results, f"Should include {metric}"
            assert isinstance(cv_results[metric], (int, float)), f"{metric} should be numeric"
        
        # Check consistency
        assert 0 <= cv_results['f1_score_mean'] <= 1.0

    def test_hyperparameter_optimization_cv(self, sample_X_y):
        """Test hyperparameter optimization integration."""
        evaluator = Evaluator()
        X, y = sample_X_y
        model = LogisticRegression()
        
        # Petit grid pour le test
        param_grid = {'C': [0.1, 1.0]}
        
        best_model, best_params, best_score = evaluator.hyperparameter_optimization_cv(
            model, param_grid, X, y
        )
        
        assert best_model is not None
        assert isinstance(best_params, dict)
        assert 'C' in best_params
        assert isinstance(best_score, float)
        
    def test_evaluator_initialization(self):
        """Test evaluator initialization."""
        evaluator = Evaluator()
        assert evaluator is not None
        assert hasattr(evaluator, 'calculate_metrics')
        assert hasattr(evaluator, 'cross_validate_model')

def run_evaluator_tests():
    """Function to run all Evaluator tests programmatically."""
    import pytest
    result = pytest.main([__file__, "-v", "--tb=short"])
    if result == 0:
        print("✅ All Evaluator tests passed!")
        return True
    else:
        print("❌ Some Evaluator tests failed!")
        return False

if __name__ == "__main__":
    run_evaluator_tests()