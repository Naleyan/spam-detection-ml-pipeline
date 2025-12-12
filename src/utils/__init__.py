"""
Spam Detection NLP Pipeline

Main package containing all pipeline components.
"""

__version__ = "1.0.0"

# Import main class for easy access
from .config import * 
from .utils import validate_data_files, format_time_elapsed, print_step_header, print_results_summary

__all__ = [
    # Config constants
    'DATA_PATH',
    'SMS_FILE',
    'EMAIL_FILE',
    'MESSAGE_COL',
    'LABEL_COL',
    'TRAIN_TEST_SPLIT_SIZE',
    'RANDOM_STATE',
    'NB_FEATURES_DEFAULT',
    'DEFAULT_TOKEN_REGEX',
    'LOWERCASE_DEFAULT',
    'STOP_WORDS_DEFAULT',
    'NB_ITERATIONS_DEFAULT',
    # Utility functions
    'validate_data_files',
    'format_time_elapsed',
    'print_step_header',
    'print_results_summary'
]