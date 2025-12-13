"""
Model training module for Air Quality ML Pipeline.

This module handles model training, comparison and evaluation.
Students need to complete the TODO sections.
"""

import pandas as pd
import numpy as np
import joblib
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

# TODO Import additional models (Workshop 3)
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
# TODO Import MLflow (Workshop 4)
import mlflow

from utils.config import MODEL_TYPES, RANDOM_STATE
#from .evaluator import Evaluator
from utils.logger import get_logger

class ModelTrainer:
    """
    Model trainer for spam detection (text classification).

    Handles training of different classification models, model comparison,
    and model persistence.
    """
    
    def __init__(self):
        """Initialize the model trainer."""
        self.trained_models = {}
        #self.evaluator = Evaluator()
        self.best_model = None
        self.best_model_name = None
        
    def create_model(self, model_type, **params):
        """
        Create a model instance of the specified type.
        
        Args:
            model_type: Type of model ('logistic_regression', 'naive_bayes', etc.)
            **params: Model-specific parameters
            
        Returns:
            Initialized classifier instance
        """
        # 1. Logistic Regression (The Baseline from Slides)
        if model_type == "logistic_regression":
            default_params = {
                'solver': 'lbfgs',
                'max_iter': 1000,
                'random_state': RANDOM_STATE
            }
            default_params.update(params)
            return LogisticRegression(**default_params)
        
        # 2. Naive Bayes (The Standard for Text)
        elif model_type == "naive_bayes":
            default_params = {'alpha': 1.0}
            default_params.update(params)
            return MultinomialNB(**default_params)
            
        # 3. SVM (Linear Support Vector Machine)
        elif model_type == "svm":
            default_params = {
                'max_iter': 1000,
                'random_state': RANDOM_STATE
            }
            default_params.update(params)
            return LinearSVC(**default_params)

        # 4. XGBoost
        elif model_type == "xgboost":
            try:
                from xgboost import XGBClassifier
            except ImportError:
                raise ImportError("XGBoost not installed. Run: pip install xgboost")
            
            default_params = {
                'n_estimators': 100,
                'random_state': RANDOM_STATE,
                'eval_metric': 'logloss',
                'use_label_encoder': False
            }
            default_params.update(params)
            return XGBClassifier(**default_params)

        # 5. LightGBM
        elif model_type == "lightgbm":
            try:
                from lightgbm import LGBMClassifier
            except ImportError:
                raise ImportError("LightGBM not installed. Run: pip install lightgbm")
                
            default_params = {
                'n_estimators': 100,
                'random_state': RANDOM_STATE,
                'force_col_wise': True,
                'verbose': -1
            }
            default_params.update(params)
            return LGBMClassifier(**default_params)
        
        else:
            raise ValueError(f"Unsupported model type: {model_type}")

    
    def train_model(self, X, y, model_type='logistic_regression', **model_params):
        """
        Train a single model and log to MLflow.
        
        Args:
            X: Feature matrix (typically sparse matrix from CountVectorizer)
            y: Target labels (0/1)
            model_type: Type of model to train
            **model_params: Model-specific parameters
            
        Returns:
            Trained model instance
        """
        logger = get_logger()
        logger.substep(f"Training {model_type.replace('_', ' ').title()} Model")

        # Create model
        model = self.create_model(model_type, **model_params)

        # MLflow Parameter Logging
        if mlflow.active_run():
            mlflow.log_params({
                'model_type': model_type,
                'n_features': X.shape[1],
                'n_samples': X.shape[0],
                **model.get_params()
            })
        
        # Train the model
        try:
            model.fit(X, y)
        except Exception as e:
            logger.error(f"Failed to train {model_type}: {e}")
            raise e

        # Store model reference
        self.trained_models[model_type] = model

        # Quick Training Score (Accuracy)
        train_score = model.score(X, y)

        # Logging
        with logger.indent():
            logger.info(f"Input shape: {X.shape}")
            logger.model_info(f"Training Accuracy: {train_score:.4f}")
        
        if mlflow.active_run():
            mlflow.log_metric("train_accuracy", train_score)
        
        logger.success(f"{model_type.title()} training completed")

        return model
    
    
    def predict(self, model, X):
        """
        Make predictions using a trained model.
        
        Args:
            model: Trained classifier
            X: Feature matrix
            
        Returns:
            Predictions array
        """
        logger = get_logger()
        
        predictions = model.predict(X)
        
        logger.info(f"Generated {len(predictions)} predictions")
        
        return predictions