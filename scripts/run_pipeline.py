"""
Simple Spam Detection ML Pipeline with Inline MLflow Integration

This pipeline includes MLflow logging directly in the main workflow,
adapted for Text Classification (Spam Detection).
"""

import argparse
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
import os

# Ajout du dossier src au chemin (pour que Python trouve "pipeline" et "utils")
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from pipeline import DataProcessor, TextPreprocessor, ModelTrainer, Evaluator
from utils.config import MODEL_TYPES, DEFAULT_PARAM_GRIDS

from utils.logger import get_logger, set_log_level, log_level_from_string, LogLevel
from utils.utils import format_time_elapsed

import mlflow
import mlflow.sklearn
from mlflow.models.signature import infer_signature


def run_pipeline(args):
    """
    Run the complete spam detection pipeline with inline MLflow integration.
    """
    start_time = time.time()
    logger = get_logger()

    # --- MLflow Setup ---
    if args.mlflow:
        mlflow.set_experiment("spam-detection-pipeline")
        run_name = f"{args.model}_features{args.n_features}_{'opt' if args.optimize else 'noopt'}"
        
        # Set tags
        mlflow.set_tag("dataset.name", "spam_collection_dataset")
        mlflow.set_tag("dataset.version", "v1")
        mlflow.set_tag("model.type", args.model)
        mlflow.set_tag("model.selection_method", args.method)
        mlflow.set_tag("model.n_features", args.n_features)
        mlflow.set_tag("pipeline.stage", "training")
        mlflow.set_tag("pipeline.optimize", "enabled" if args.optimize else "disabled")      
        
        # Log pipeline configuration parameters
        mlflow.log_params({
            "model": args.model,
            "n_features": args.n_features,
            "selection_method": args.method,
            "optimize": args.optimize
        })

    try:
        # Pipeline header with configuration
        logger.header("SPAM DETECTION ML PIPELINE")
        with logger.indent():
            logger.info(f"Model: {args.model}")
            logger.info(f"Features: {args.n_features}")
            logger.info(f"Selection method: {args.method}")
            logger.info(f"Optimization: {'Enabled' if args.optimize else 'Disabled'}")
            logger.info(f"MLflow tracking: {'Enabled' if args.mlflow else 'Disabled'}")

        # Initialize components
        processor = DataProcessor()
        engineer = TextPreprocessor()
        trainer = ModelTrainer()

        # Step 1: Data Loading and Preprocessing
        logger.step("Data Loading and Preprocessing", 1)
        with logger.timer("Data loading and preprocessing"):
            train_data, test_data = processor.load_and_preprocess()

        # MLflow dataset logging
        if args.mlflow and mlflow.active_run():
            mlflow.log_param("train_rows", len(train_data))
            mlflow.log_param("test_rows", len(test_data))
            # Log Spam/Ham distribution metrics if available
            if 'target' in train_data.columns:
                 spam_ratio = train_data['target'].mean()
                 mlflow.log_metric("train_spam_ratio", spam_ratio)

        # Step 2: Feature Engineering
        logger.step("Feature Engineering (Text Vectorization)", 2)
        with logger.timer("Feature engineering"):
            train_features, test_features = engineer.extract_all_features(train_data, test_data)

        with logger.indent():
            logger.data_info(f"Original text samples: {len(train_data)}")
            logger.feature_info(f"Vocabulary size (features): {train_features.shape[1]}")

        # Step 3: Feature Selection
        logger.step("Feature Selection", 3)
        with logger.timer("Feature selection"):
            selected_features = engineer.select_best_features(
                train_features, 
                train_data['target'], # Pass target for selection (e.g., Chi2)
                method=args.method, 
                n_features=args.n_features
            )

        logger.feature_info(f"Selected {len(selected_features)} features")

        # Step 4: Cross-Validation Evaluation
        logger.step("Cross-Validation Evaluation", 4)

        # Initialize evaluator
        evaluator = Evaluator()

        # Create model
        cv_model = trainer.create_model(args.model)

        # Prepare data X, y (No groups needed for Spam, usually StratifiedKFold is used)
        X = train_features[selected_features]
        y = train_data['target'] # Assumes column is named 'target' or 'label'
        
        cv_results = {}

        if not args.optimize:
            with logger.timer("Cross-validation"):
                # Standard cross-validation
                cv_results = evaluator.cross_validate_model(
                    model=cv_model,
                    X=X,
                    y=y
                )
        else:
            with logger.timer("Hyperparameter optimization with cross-validation"):
                # Get parameter grid
                param_grid = DEFAULT_PARAM_GRIDS.get(args.model, {})
                
                if not param_grid:
                    logger.warning(f"No parameter grid defined for model {args.model}. Running standard CV.")
                    cv_results = evaluator.cross_validate_model(model=cv_model, X=X, y=y)
                else:
                    try:
                        best_model, best_params, best_score = evaluator.hyperparameter_optimization_cv(
                            model=cv_model,
                            param_grid=param_grid,
                            X=X,
                            y=y,
                            metric='f1' # Optimize for F1-score in Spam
                        )

                        # MLflow opt logging
                        if args.mlflow:
                            mlflow.log_params({f"optimized_{k}": v for k, v in best_params.items()})
                            mlflow.log_metric("best_cv_f1", best_score)    

                        cv_model = best_model
                        # Quick evaluation to get full metrics
                        cv_results = evaluator.cross_validate_model(model=cv_model, X=X, y=y)   

                    except Exception as e:
                        logger.error(f"Optimization failed: {e}. Running standard cross-validation.")
                        cv_results = evaluator.cross_validate_model(model=cv_model, X=X, y=y) 

        # Extract results (Adapted for Classification)
        mean_accuracy = cv_results.get('accuracy_mean', np.nan)
        std_accuracy = cv_results.get('accuracy_std', np.nan)
        mean_f1 = cv_results.get('f1_mean', np.nan)
        std_f1 = cv_results.get('f1_std', np.nan)
        mean_precision = cv_results.get('precision_mean', np.nan)
        mean_recall = cv_results.get('recall_mean', np.nan)

        # MLflow model and results logging
        if args.mlflow and mlflow.active_run():
            # Log classification metrics
            mlflow.log_metrics({
                "cv_accuracy_mean": mean_accuracy,
                "cv_accuracy_std": std_accuracy,
                "cv_f1_mean": mean_f1,
                "cv_f1_std": std_f1,
                "cv_precision_mean": mean_precision,
                "cv_recall_mean": mean_recall
            })            
            
            # Prepare clean data/signature
            # For sparse matrices (common in NLP), we might need to densify for signature inference
            # or ensure input_example is representative.
            clean_X = X.dropna()
            clean_y = y.loc[clean_X.index]
            
            signature = infer_signature(clean_X, clean_y)
            model_name = f"spam_detection_{args.model}_model"
            input_example = clean_X.iloc[:5]  

            if args.model == "lightgbm":
                os.environ["MLFLOW_LIGHTGBM_FLAVOR_DISABLED"] = "true"

            # Log model
            mlflow.sklearn.log_model(
                sk_model=cv_model,
                artifact_path="model",
                signature=signature,
                input_example=input_example
            )        
            
            mlflow.register_model(
                model_uri="runs:/{}/model".format(mlflow.active_run().info.run_id),
                name=model_name
            )
                        

        # Step 5: Save Model / Final Training
        if args.mlflow and mlflow.active_run():    
            # Retrain final model on all data
            final_model = trainer.create_model(args.model)
            final_model.fit(X, y)
            
            # Log final model
            clean_X_final = X.dropna()
            clean_y_final = y.loc[clean_X_final.index]
            
            final_signature = infer_signature(clean_X_final, clean_y_final)
            final_model_name = f"spam_detection_{args.model}_final"

            if args.model == "lightgbm":
                os.environ["MLFLOW_LIGHTGBM_FLAVOR_DISABLED"] = "true"    
            
            mlflow.sklearn.log_model(
                sk_model=final_model,
                artifact_path="final_model",
                signature=final_signature,
                input_example=clean_X_final.iloc[:5]
            )
            
            mlflow.register_model(
                model_uri="runs:/{}/final_model".format(mlflow.active_run().info.run_id),
                name=final_model_name
            )

        # Prepare results for summary
        cv_results_dict = {
            'accuracy_mean': mean_accuracy,
            'f1_mean': mean_f1,
            'precision_mean': mean_precision,
            'recall_mean': mean_recall
        }

        results = {
            'model_type': args.model,
            'cv_results': cv_results_dict,
            'selected_features': selected_features
        }

        # Step 6: Results Summary
        logger.step("Results Summary", 6)

        end_time = time.time()
        execution_time = format_time_elapsed(start_time, end_time)

        summary = {
            'Model': args.model,
            'Accuracy': f"{mean_accuracy:.3f}",
            'F1-Score': f"{mean_f1:.3f}",
            'Precision': f"{mean_precision:.3f}",
            'Recall': f"{mean_recall:.3f}",
            'Features': len(selected_features),
            'Optimized': args.optimize,
            'Execution Time': execution_time
        }

        logger.results_summary(summary)

        # Log final execution metric
        if args.mlflow and mlflow.active_run():
            mlflow.log_metric("final_accuracy", mean_accuracy)
            mlflow.log_metric("final_f1", mean_f1)
            mlflow.log_metric("pipeline_execution_seconds", end_time - start_time)
            
            mlflow.log_params({
                "final_n_features": len(selected_features),
                "final_model_type": args.model
            })

        logger.pipeline_complete(end_time - start_time)

        return {
            'results': results,
            'summary': summary,
            'selected_features': selected_features,
            'execution_time': execution_time
        }

    # Ensure run is ended
    finally:
        if args.mlflow and mlflow.active_run():
            mlflow.end_run()

def parse_arguments():
    """Parse command line arguments."""
    
    parser = argparse.ArgumentParser(
        description="Run Spam Detection ML Pipeline",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    parser.add_argument(
        '--model', type=str, default='logistic_regression',
        choices=MODEL_TYPES, # Ensure this list includes classification models (nb, svm, rf, etc.)
        help='Model type to train'
    )
    
    parser.add_argument(
        '--n-features', type=int, default=1000,
        help='Number of features to select (vocabulary size)'
    )
    
    parser.add_argument(
        '--method', type=str, default='chi2',
        choices=['chi2', 'mutual_info', 'rfe'],
        help='Feature selection method'
    )
    
    parser.add_argument(
        '--optimize', action='store_true',
        help='Enable hyperparameter optimization using GridSearchCV'
    )
     
    parser.add_argument(
        '--log-level', type=str, default='normal',
        choices=['silent', 'normal', 'verbose'],
        help='Logging level'
    )

    parser.add_argument(
        '--mlflow', action='store_true',
        help='Enable MLflow tracking and model registry integration'
    )
    
    parser.add_argument(
        '--verbose', action='store_true',
        help='Enable verbose output (deprecated)'
    )
    
    return parser.parse_args()


def main():
    """Main entry point."""
    try:
        args = parse_arguments()
        
        if args.verbose:
            log_level = LogLevel.VERBOSE
        else:
            log_level = log_level_from_string(args.log_level)
        
        set_log_level(log_level)
        
        run_pipeline(args)
        
        return 0
        
    except KeyboardInterrupt:
        print("\n⚠️  Pipeline interrupted by user")
        return 1
    except Exception as e:
        print(f"\n❌ Pipeline failed: {e}")
        return 1


if __name__ == "__main__":
    exit(main())