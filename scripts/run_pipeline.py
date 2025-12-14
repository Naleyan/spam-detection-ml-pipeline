#!/usr/bin/env python3
"""
Spam Detection ML Pipeline
Integrated with MLflow and adapted for Text Classification.
"""

import argparse
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
import os

# Add src folder to path
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

# Import pipeline components
from pipeline import DataProcessor, TextPreprocessor, ModelTrainer, Evaluator
from utils.config import MODEL_TYPES, DEFAULT_PARAM_GRIDS, MESSAGE_COL, LABEL_COL

# Import utils
from utils.logger import get_logger, set_log_level, log_level_from_string, LogLevel
from utils.utils import format_time_elapsed

import mlflow
import mlflow.sklearn
from mlflow.models.signature import infer_signature

def run_pipeline(args):
    """
    Run the complete spam detection pipeline.
    """
    start_time = time.time()
    logger = get_logger()

    # --- 1. SETUP MLFLOW ---
    if args.mlflow:
        mlflow.set_experiment("spam-detection-pipeline")
        
        # Tags for organization
        mlflow.set_tag("dataset.name", "spam_collection")
        mlflow.set_tag("model.type", args.model)
        mlflow.set_tag("optimization", "enabled" if args.optimize else "disabled")
        
        # Log launch parameters
        mlflow.log_params({
            "model_type": args.model,
            "max_features": args.n_features,
            "optimize": args.optimize
        })

    try:
        logger.header("SPAM DETECTION PIPELINE START")

        # --- 2. INITIALIZATION ---
        # Initialize components. We pass n_features to TextPreprocessor here.
        processor = DataProcessor()
        engineer = TextPreprocessor(max_features=args.n_features)
        trainer = ModelTrainer()
        evaluator = Evaluator()

        # --- 3. DATA LOADING ---
        logger.step("Data Loading & Preprocessing", 1)
        with logger.timer("Loading data"):
            # load_and_preprocess returns 4 variables based on your DataProcessor
            train_messages, test_messages, train_labels, test_labels = processor.load_and_preprocess()
        
        # Utilisation de data_info qui existe (vu dans vos logs précédents)
        logger.data_info(f"Train set: {len(train_messages)} rows")
        logger.data_info(f"Test set: {len(test_messages)} rows")

        if args.mlflow and mlflow.active_run():
            mlflow.log_metric("train_size", len(train_messages))
            mlflow.log_metric("test_size", len(test_messages))

        # --- 4. FEATURE ENGINEERING (TEXT VECTORIZATION) ---
        logger.step("Feature Engineering (Vectorization)", 2)
        with logger.timer("Vectorizing text"):
            # A. Fit vectorizer on training data and transform it
            logger.info("Fitting vectorizer on training data...")
            train_features = engineer.fit_vectorizer(train_messages)
            
            # B. Transform test data
            logger.info("Transforming test data...")
            test_features = engineer.transform_messages(test_messages)

        # CORRECTION ICI : Remplacement de feature_info par info pour éviter le crash
        logger.info(f"Vocabulary size: {len(engineer.vectorizer.vocabulary_)}")
        logger.info(f"Feature matrix shape: {train_features.shape}")

        # --- 5. MODEL TRAINING & EVALUATION ---
        logger.step("Model Training & Cross-Validation", 3)
        
        # Create model
        model = trainer.create_model(args.model)
        
        # Variables to store results
        best_model = model
        
        # Case A: Optimization (GridSearch)
        if args.optimize:
            with logger.timer("Hyperparameter Optimization"):
                param_grid = DEFAULT_PARAM_GRIDS.get(args.model, {})
                if not param_grid:
                    logger.warning(f"No param grid for {args.model}, skipping optimization.")
                else:
                    best_model, best_params, best_score = evaluator.hyperparameter_optimization_cv(
                        model=model,
                        param_grid=param_grid,
                        X=train_features,
                        y=train_labels,
                    )
                    logger.success(f"Best params found: {best_params}")
                    if args.mlflow:
                        mlflow.log_params({f"opt_{k}": v for k, v in best_params.items()})

        # Case B: Standard Cross-Validation
        with logger.timer("Cross-Validation"):
            cv_results = evaluator.cross_validate_model(
                model=best_model,
                X=train_features,
                y=train_labels
            )
            
            # Extract main metrics
            mean_f1 = cv_results.get('f1_score_mean', 0)
            
            logger.info(f"CV F1-Score: {mean_f1:.3f}")

        # --- 6. FINAL TRAINING & LOGGING ---
        logger.step("Final Training & Saving", 4)
        
        # Final training on full train set
        best_model.fit(train_features, train_labels)
        
        if args.mlflow and mlflow.active_run():
            input_example = train_features[:5].toarray() 
            signature = infer_signature(input_example, best_model.predict(train_features[:5]))
            
            if args.model == 'lightgbm':
                os.environ["MLFLOW_LIGHTGBM_FLAVOR_DISABLED"] = "true"

            mlflow.sklearn.log_model(
                sk_model=best_model,
                artifact_path="model",
                signature=signature,
                input_example=input_example
            )
            logger.success("Model saved to MLflow")

        # --- 7. SUMMARY ---
        end_time = time.time()
        
        summary = {
            "Model": args.model,
            "Features": args.n_features,
            "Optimized": args.optimize,
            "CV F1": f"{mean_f1:.3f}",
            "Time": format_time_elapsed(start_time, end_time)
        }
        
        # Utilisation sécurisée de results_summary ou fallback sur info
        if hasattr(logger, 'results_summary'):
            logger.results_summary(summary)
        else:
            logger.info("--- RESULTS SUMMARY ---")
            logger.info(str(summary))

    except Exception as e:
        logger.error(f"Pipeline failed: {str(e)}")
        raise e
    finally:
        if args.mlflow:
            mlflow.end_run()

def parse_arguments():
    parser = argparse.ArgumentParser(description="Spam Detection Pipeline Runner")
    parser.add_argument('--model', type=str, default='logistic_regression', 
                        choices=MODEL_TYPES, help='Model type to train')
    parser.add_argument('--n-features', type=int, default=1000, 
                        help='Max number of features for Vectorizer')
    parser.add_argument('--optimize', action='store_true', 
                        help='Enable hyperparameter optimization')
    parser.add_argument('--mlflow', action='store_true', 
                        help='Enable MLflow tracking')
    # Legacy args
    parser.add_argument('--method', type=str, default='chi2', help='Unused in simplified pipe')
    parser.add_argument('--log-level', type=str, default='normal')
    parser.add_argument('--verbose', action='store_true')

    return parser.parse_args()

if __name__ == "__main__":
    args = parse_arguments()
    set_log_level(log_level_from_string(args.log_level))
    run_pipeline(args)