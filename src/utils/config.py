"""
Configuration for Spam NLP Pipeline.

This module contains all configuration constants used throughout
the pipeline.
"""

from pathlib import Path

# =============================================================================
# PROJECT PATHS
# =============================================================================
PROJECT_ROOT = Path(__file__).parent.parent.parent
DATA_PATH = PROJECT_ROOT / "data"

# =============================================================================
# DATA CONFIGURATION
# =============================================================================

# File names
SMS_FILE = "sms_spam.csv"
EMAIL_FILE = "email_spam.csv"

# Column names 
MESSAGE_COL = "message"
LABEL_COL = "label"

# =============================================================================
# PREPROCESSING CONFIGURATION
# =============================================================================

# Train/test split
TRAIN_TEST_SPLIT_SIZE: float = 0.2
RANDOM_STATE: int = 3

# =============================================================================
# TEXT PREPROCESSING / EXPERIMENT GRID
# =============================================================================

# DEFAULT values for TextPreprocessor
NB_FEATURES_DEFAULT: int = 5000
DEFAULT_TOKEN_REGEX: str = r"(\S+)"
LOWERCASE_DEFAULT: bool = False
STOP_WORDS_DEFAULT = None

# Vocabulary sizes to explore in experiments
NB_FEATURES_GRID = [1000, 2500, 5000, 10000]

# Candidate tokenization patterns to explore
TOKEN_REGEX_GRID = {
    # Very permissive: any non-space chunk
    "non_space": r"(\S+)",

    # Alphanumeric tokens of length ≥ 2 (typical "word" tokens)
    "word_min2": r"([A-Za-z0-9]{2,})",

    # Words allowing basic punctuation (good for SMS with !?., etc.)
    "word_with_punct": r"([A-Za-z0-9_!?.,:;]{2,})",

    # More email-friendly: allows @, ., +, #, /, - for emails, URLs, tags…
    "email_friendly": r"([A-Za-z0-9_+@./#-]{2,})",
}

# Scenarios to explore with the pipeline
SCENARIOS = ["sms_only", "email_only", "sms_to_email", "combined"]

# Lowercase options:
# We will run the FULL grid with both lowercase=True and lowercase=False
LOWERCASE_OPTIONS = [True, False]

# Stop-words options:
# None  -> no stop-word removal
# "english" -> use scikit-learn's built-in English list
STOP_WORDS_OPTIONS = [None, "english"]

# =============================================================================
# MODEL CONFIGURATION
# =============================================================================

# List of supported model types (matches logic in model_trainer.py)
MODEL_TYPES = [
    "logistic_regression"
]

# Default max iterations for Logistic Regression
NB_ITERATIONS_DEFAULT: int = 1000

# =============================================================================
# EVALUATION & CROSS-VALIDATION
# =============================================================================

# Nombre de plis pour la StratifiedKFold cross-validation
N_SPLITS: int = 5 

# =============================================================================
# MLFLOW CONFIGURATION
# =============================================================================

MLFLOW_EXPERIMENT_NAME = "spam_detection_project"
MLFLOW_TRACKING_URI = "mlruns"


# Grilles d'hyperparamètres pour l'optimisation (Spam Detection)
DEFAULT_PARAM_GRIDS = {
    'logistic_regression': {
        'C': [0.1, 1.0, 10.0],
        'solver': ['liblinear', 'lbfgs'],
        'max_iter': [1000]
    },
    'naive_bayes': {
        'alpha': [0.1, 0.5, 1.0, 2.0]
    },
    'random_forest': {
        'n_estimators': [50, 100, 200],
        'max_depth': [10, 20, None],
        'min_samples_split': [2, 5]
    },
    'svm': {
        'C': [0.1, 1.0, 10.0],
        'kernel': ['linear', 'rbf']
    },
    'decision_tree': {
        'max_depth': [10, 20, 50, None],
        'min_samples_split': [2, 5, 10]
    },
    'gradient_boosting': {
        'n_estimators': [50, 100],
        'learning_rate': [0.01, 0.1, 0.2]
    }
}

