"""
Spam Detection ML Pipeline
Full experiment grid (text + scenario) + optional model hyperparameter optimization (LogReg),
tracked with MLflow.
"""

import argparse
import sys
import time
from pathlib import Path

# Add src folder to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from pipeline import DataProcessor, TextPreprocessor, ModelTrainer, Evaluator
from utils.logger import get_logger, set_log_level, log_level_from_string
from utils.utils import format_time_elapsed

from utils.config import (
    SCENARIOS,
    NB_FEATURES_GRID,
    TOKEN_REGEX_GRID,
    LOWERCASE_OPTIONS,
    STOP_WORDS_OPTIONS,
    LOGREG_PARAM_GRID,
    MLFLOW_EXPERIMENT_NAME,
    MLFLOW_TRACKING_URI,
)

import mlflow
import mlflow.sklearn
from mlflow.models.signature import infer_signature
from sklearn.metrics import f1_score, accuracy_score


def _safe_str(x) -> str:
    if x is None:
        return "none"
    return str(x).replace(" ", "_")


def run_pipeline(args):
    start_time = time.time()
    logger = get_logger()

    processor = DataProcessor()
    trainer = ModelTrainer()
    evaluator = Evaluator()

    model_type = "logistic_regression"

    # Total combinations
    total_runs = (
        len(SCENARIOS)
        * len(NB_FEATURES_GRID)
        * len(TOKEN_REGEX_GRID)
        * len(LOWERCASE_OPTIONS)
        * len(STOP_WORDS_OPTIONS)
    )

    # Track best (by CV F1)
    best = {
        "cv_f1": -1.0,
        "scenario": None,
        "n_features": None,
        "token_regex_name": None,
        "lowercase": None,
        "stop_words": None,
        "best_params": None,
        "test_f1": None,
        "test_acc": None,
    }

    # ---------------------------
    # MLflow: parent run
    # ---------------------------
    if args.mlflow:
        mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
        mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)
        mlflow.start_run(run_name="spam_full_grid")

        mlflow.set_tag("project", "spam_detection")
        mlflow.set_tag("grid", "full_text_grid")
        mlflow.set_tag("model.type", model_type)

        mlflow.log_params(
            {
                "optimize_model_grid": bool(args.optimize),
                "total_grid_runs": int(total_runs),
            }
        )

    try:
        logger.header("SPAM DETECTION PIPELINE START (FULL GRID)")

        # Load once (DataProcessor caches anyway)
        logger.step("Data Loading", 1)
        with logger.timer("Loading data once"):
            processor.load_data()

        logger.step("Grid Search", 2)
        logger.info(f"Total grid runs: {total_runs}")

        run_idx = 0

        # ---------------------------------------------------------
        # FULL GRID LOOP
        # ---------------------------------------------------------
        for scenario in SCENARIOS:
            balance = False

            train_messages, test_messages, train_labels, test_labels = processor.load_and_preprocess(
                scenario=scenario,
                balance=balance,
            )

            for n_features in NB_FEATURES_GRID:
                for token_regex_name, token_pattern in TOKEN_REGEX_GRID.items():
                    for lowercase in LOWERCASE_OPTIONS:
                        for stop_words in STOP_WORDS_OPTIONS:
                            run_idx += 1

                            run_name = (
                                f"{scenario}|nf={n_features}|tok={token_regex_name}"
                                f"|lc={lowercase}|sw={_safe_str(stop_words)}"
                                f"|opt={bool(args.optimize)}"
                            )

                            logger.substep(f"[{run_idx}/{total_runs}] {run_name}")

                            # ---------------------------
                            # MLflow: nested run per combo
                            # ---------------------------
                            if args.mlflow and mlflow.active_run() is not None:
                                mlflow.start_run(nested=True, run_name=run_name)

                            try:
                                # Log combo params
                                if args.mlflow and mlflow.active_run() is not None:
                                    mlflow.log_params(
                                        {
                                            "scenario": scenario,
                                            "balance": bool(balance),
                                            "max_features": int(n_features),
                                            "token_regex_name": token_regex_name,
                                            "token_pattern": token_pattern,
                                            "lowercase": bool(lowercase),
                                            "stop_words": _safe_str(stop_words),
                                            "model_type": model_type,
                                        }
                                    )

                                # Build text preprocessor for this combo
                                engineer = TextPreprocessor(
                                    token_pattern=token_pattern,
                                    max_features=n_features,
                                    lowercase=lowercase,
                                    stop_words=stop_words,
                                )

                                # Vectorize
                                with logger.timer("Vectorizing"):
                                    X_train = engineer.fit_vectorizer(train_messages)
                                    X_test = engineer.transform_messages(test_messages)

                                # Create base model
                                base_model = trainer.create_model(model_type)

                                # Optional model optimization (GridSearchCV)
                                best_model = base_model
                                best_params = {}

                                if args.optimize:
                                    with logger.timer("Model optimization (GridSearchCV)"):
                                        best_model, best_params, best_score = evaluator.hyperparameter_optimization_cv(
                                            model=best_model,
                                            param_grid=LOGREG_PARAM_GRID,
                                            X=X_train,
                                            y=train_labels,
                                        )
                                    if args.mlflow and mlflow.active_run() is not None:
                                        mlflow.log_params({f"opt_{k}": v for k, v in best_params.items()})

                                # Cross-validation on train 
                                with logger.timer("Cross-validation"):
                                    cv_results = evaluator.cross_validate_model(
                                        model=best_model,
                                        X=X_train,
                                        y=train_labels,
                                    )
                                cv_f1 = float(cv_results.get("f1_score_mean", 0.0))

                                # Final fit + test eval
                                with logger.timer("Final fit + test eval"):
                                    best_model.fit(X_train, train_labels)
                                    y_pred = best_model.predict(X_test)

                                    test_f1 = float(f1_score(test_labels, y_pred, zero_division=0))
                                    test_acc = float(accuracy_score(test_labels, y_pred))

                                with logger.indent():
                                    logger.info(f"CV F1:    {cv_f1:.4f}")
                                    logger.info(f"Test F1:  {test_f1:.4f}")
                                    logger.info(f"Test Acc: {test_acc:.4f}")

                                # MLflow metrics + model artifact
                                if args.mlflow and mlflow.active_run() is not None:
                                    mlflow.log_metric("cv_f1", cv_f1)
                                    mlflow.log_metric("test_f1", test_f1)
                                    mlflow.log_metric("test_accuracy", test_acc)

                                    # Log model
                                    input_example = X_train[:5].toarray()
                                    signature = infer_signature(input_example, best_model.predict(X_train[:5]))
                                    mlflow.sklearn.log_model(
                                        sk_model=best_model,
                                        artifact_path="model",
                                        signature=signature,
                                        input_example=input_example,
                                    )

                                # Track best overall
                                if cv_f1 > best["cv_f1"]:
                                    best.update(
                                        {
                                            "cv_f1": cv_f1,
                                            "scenario": scenario,
                                            "n_features": n_features,
                                            "token_regex_name": token_regex_name,
                                            "lowercase": lowercase,
                                            "stop_words": stop_words,
                                            "best_params": best_params,
                                            "test_f1": test_f1,
                                            "test_acc": test_acc,
                                        }
                                    )

                                logger.success("Run completed")

                            except Exception as e:
                                logger.error(f"Run failed: {e}")
                                if args.mlflow and mlflow.active_run() is not None:
                                    mlflow.set_tag("run_status", "failed")
                                    mlflow.log_param("error", str(e))

                            finally:
                                if args.mlflow and mlflow.active_run() is not None:
                                    # End nested run
                                    mlflow.end_run()

        # ---------------------------
        # Summary
        # ---------------------------
        end_time = time.time()

        summary = {
            "Best CV F1": f"{best['cv_f1']:.4f}",
            "Best scenario": best["scenario"],
            "Best max_features": best["n_features"],
            "Best token_regex": best["token_regex_name"],
            "Best lowercase": best["lowercase"],
            "Best stop_words": _safe_str(best["stop_words"]),
            "Best opt params": best["best_params"],
            "Best test_f1": f"{(best['test_f1'] or 0.0):.4f}",
            "Best test_acc": f"{(best['test_acc'] or 0.0):.4f}",
            "Total time": format_time_elapsed(start_time, end_time),
        }

        logger.header("GRID SEARCH SUMMARY")
        if hasattr(logger, "results_summary"):
            logger.results_summary(summary)
        else:
            logger.info(str(summary))

        if args.mlflow and mlflow.active_run() is not None:
            mlflow.log_metric("best_cv_f1", float(best["cv_f1"]))
            mlflow.log_metric("best_test_f1", float(best["test_f1"] or 0.0))
            mlflow.log_metric("best_test_accuracy", float(best["test_acc"] or 0.0))

            mlflow.log_params(
                {
                    "best_scenario": best["scenario"],
                    "best_max_features": best["n_features"],
                    "best_token_regex": best["token_regex_name"],
                    "best_lowercase": bool(best["lowercase"]),
                    "best_stop_words": _safe_str(best["stop_words"]),
                }
            )

    finally:
        if args.mlflow and mlflow.active_run() is not None:
            mlflow.end_run()


def parse_arguments():
    parser = argparse.ArgumentParser(description="Spam Detection Full Grid Runner (LogReg only)")
    parser.add_argument("--optimize", action="store_true", help="Enable GridSearchCV on LOGREG_PARAM_GRID")
    parser.add_argument("--mlflow", action="store_true", help="Enable MLflow tracking")
    parser.add_argument("--log-level", type=str, default="normal")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_arguments()
    set_log_level(log_level_from_string(args.log_level))
    run_pipeline(args)
