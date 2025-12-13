"""
Model evaluation module for Spam Detection Pipeline.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, make_scorer
import mlflow

from utils.config import N_SPLITS, RANDOM_STATE
from utils.logger import get_logger, LogLevel

class Evaluator:
    """
    Core evaluator for spam detection models.
    
    Handles classification metrics calculation, cross-validation,
    and hyperparameter optimization using StratifiedKFold.
    """
    
    def __init__(self):
        """Initialize the evaluator."""
        pass
    
    def calculate_metrics(self, y_true, y_pred):
        """
        Calculate comprehensive classification metrics.
        
        Args:
            y_true: True class labels (0=Ham, 1=Spam)
            y_pred: Predicted class labels
            
        Returns:
            Dictionary with accuracy, precision, recall, and f1-score
        """
        # Calcul des métriques de classification
        acc = accuracy_score(y_true, y_pred)
        prec = precision_score(y_true, y_pred, zero_division=0)
        rec = recall_score(y_true, y_pred, zero_division=0)
        f1 = f1_score(y_true, y_pred, zero_division=0)
        
        metrics = {
            'accuracy': acc,
            'precision': prec,
            'recall': rec,
            'f1_score': f1
        }
        
        return metrics
    
    def cross_validate_model(self, model, X, y):
        """
        Perform cross-validation using StratifiedKFold.
        
        Unlike Air Quality (GroupKFold), here we use StratifiedKFold to maintain
        the percentage of Spams in each fold, crucial for imbalanced datasets.
        
        Args:
            model: Scikit-learn model
            X: Feature matrix (Sparse matrix from CountVectorizer)
            y: Target variable
            
        Returns:
            Dictionary with aggregated cross-validation results
        """
        logger = get_logger()
        logger.info(f"Cross-validating {model.__class__.__name__}...", LogLevel.NORMAL)
        
        # Utilisation de StratifiedKFold pour les classes déséquilibrées
        skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
        
        fold_results = []
        
        # Boucle sur les plis
        for fold_num, (train_idx, val_idx) in enumerate(skf.split(X, y)):
            # Split data
            X_train, X_val = X[train_idx], X[val_idx]
            if isinstance(y, pd.Series):
                y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]
            else:
                y_train, y_val = y[train_idx], y[val_idx]
                
            # Train
            model.fit(X_train, y_train)
            
            # Predict
            y_pred = model.predict(X_val)
            
            # Evaluate
            metrics = self.calculate_metrics(y_val, y_pred)
            fold_results.append(metrics)
            
            if logger.level >= LogLevel.NORMAL:
                print(f"  Fold {fold_num+1}: F1={metrics['f1_score']:.3f}, Prec={metrics['precision']:.3f}, Rec={metrics['recall']:.3f}")

        # Aggrégation des résultats
        cv_results = {}
        for metric in fold_results[0].keys():
            values = [fold[metric] for fold in fold_results]
            cv_results[f'{metric}_mean'] = np.mean(values)
            cv_results[f'{metric}_std'] = np.std(values)
            
        # Logging MLflow
        if mlflow.active_run():
            # Log des métriques numériques avec préfixe 'cv_'
            cv_metrics = {f'cv_{k}': v for k, v in cv_results.items()}
            mlflow.log_metrics(cv_metrics)
            
            # Log des métadonnées comme paramètres
            mlflow.log_params({
                'cv_strategy': 'StratifiedKFold',
                'n_splits': N_SPLITS,
                'n_samples': X.shape[0],
                'n_features': X.shape[1]
            })

        if logger.level >= LogLevel.NORMAL:
            print(f"  Average: F1={cv_results['f1_score_mean']:.3f}±{cv_results['f1_score_std']:.3f}")
            
        return cv_results

    def hyperparameter_optimization_cv(self, model, param_grid, X, y):
        """
        Perform hyperparameter optimization using GridSearchCV with StratifiedKFold.
        
        Args:
            model: Scikit-learn model
            param_grid: Dictionary of hyperparameters
            X: Feature matrix
            y: Target variable
            
        Returns:
            Tuple (best_model, best_params, best_score)
        """
        logger = get_logger()
        logger.info(f"Optimizing hyperparameters for {model.__class__.__name__}...", LogLevel.NORMAL)
        
        # On optimise souvent le F1-score pour le spam (compromis Precision/Recall)
        f1_scorer = make_scorer(f1_score)
        
        # Stratégie de CV
        cv_strategy = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
        
        grid_search = GridSearchCV(
            estimator=model,
            param_grid=param_grid,
            scoring=f1_scorer,  # On maximise le F1-Score ici
            cv=cv_strategy,
            n_jobs=-1,
            verbose=1
        )
        
        grid_search.fit(X, y)
        
        best_model = grid_search.best_estimator_
        best_params = grid_search.best_params_
        best_score = grid_search.best_score_ # Score positif ici (F1)
        
        logger.success(f"Best F1-Score: {best_score:.3f}")
        if logger.level >= LogLevel.NORMAL:
            print(f"  Best parameters: {best_params}")
            
        return best_model, best_params, best_score