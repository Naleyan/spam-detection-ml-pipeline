"""
Pipeline module for Spam Detection.
Exposes key components for easier imports.
"""

# Imports relatifs (le point . signifie "dans ce dossier")
from .data_processor import DataProcessor
from .text_preprocessor import TextPreprocessor
from .model_trainer import ModelTrainer
from .evaluator import Evaluator

# Définit ce qui est importé avec "from pipeline import *"
__all__ = [
    'DataProcessor',
    'TextPreprocessor',
    'ModelTrainer',
    'Evaluator'
]