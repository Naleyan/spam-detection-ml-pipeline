import re
from typing import Any

from sklearn.feature_extraction.text import CountVectorizer

from utils.config import (
    NB_FEATURES_DEFAULT,
    DEFAULT_TOKEN_REGEX,
    LOWERCASE_DEFAULT,
    STOP_WORDS_DEFAULT
)

from utils.logger import get_logger


class TextPreprocessor:
    """
    Handles raw text cleaning and vectorization.
    
    This class wraps:
    - Basic text preprocessing (numbers replacement, whitespace normalization)
    - CountVectorizer for bag-of-words feature extraction
    """
    
    def __init__(
        self,
        token_pattern: str = DEFAULT_TOKEN_REGEX,
        max_features: int = NB_FEATURES_DEFAULT,
        lowercase: bool = LOWERCASE_DEFAULT,
        stop_words: Any = STOP_WORDS_DEFAULT,
    ):
        """
        Initialize the text preprocessor.
        
        Args:
            token_pattern: Regex pattern for tokenization
            max_features: Maximum number of features (vocabulary size)
            lowercase: Whether to convert text to lowercase
            stop_words: Stop words to remove (None or 'english')
        """
        self.token_pattern = token_pattern
        self.max_features = max_features
        self.lowercase = lowercase
        self.stop_words = stop_words
        self.vectorizer: CountVectorizer | None = None
    
    def preprocess_message(self, message: str) -> str:
        """
        Apply basic text cleaning.
        
        - Replace any sequence of digits with <NUM>
        - Normalize whitespace (collapse multiple spaces into one)
        
        IMPORTANT: Case handling is done by CountVectorizer, not here.
        
        Args:
            message: Raw text message
            
        Returns:
            Cleaned message
        """
        # Replace numbers with <NUM> token
        message = re.sub(r"\d+", "<NUM>", message)
        
        # Normalize whitespace: collapse multiple spaces into one
        message = re.sub(r"\s+", " ", message).strip()
        
        return message
    
    def fit_vectorizer(self, train_messages):
        """
        Create and fit the CountVectorizer on training messages.
        
        Args:
            train_messages: Training text messages (pandas Series or list)
            
        Returns:
            X_train: Sparse feature matrix for training data
        """
        logger = get_logger()
        logger.substep("Fitting Text Vectorizer")
        
        # Create vectorizer with configured parameters
        self.vectorizer = CountVectorizer(
            max_features=self.max_features,
            token_pattern=self.token_pattern,
            stop_words=self.stop_words,
            lowercase=self.lowercase,
            preprocessor=self.preprocess_message,
        )
        
        # Fit and transform training data
        X_train = self.vectorizer.fit_transform(train_messages)
        
        # Log vocabulary information
        vocab_size = len(self.vectorizer.vocabulary_)
        with logger.indent():
            logger.info(f"Configured max features: {self.max_features}")
            logger.info(f"Actual vocabulary size: {vocab_size}")
            logger.info(f"Feature matrix shape: {X_train.shape}")
            logger.info(f"Sparsity: {(1.0 - X_train.nnz / (X_train.shape[0] * X_train.shape[1])) * 100:.2f}%")
        
        logger.success("Vectorizer fitted successfully")
        
        return X_train
    
    def transform_messages(self, messages):
        """
        Transform messages into feature matrix using the fitted vectorizer.
        
        Args:
            messages: Text messages to transform (pandas Series or list)
            
        Returns:
            X: Sparse feature matrix
        """
        if self.vectorizer is None:
            raise RuntimeError(
                "Vectorizer is not fitted. Call fit_vectorizer() first."
            )
        
        X = self.vectorizer.transform(messages)
        
        logger = get_logger()
        logger.info(f"Transformed {X.shape[0]} messages into features")
        
        return X
    
    def get_feature_names(self):
        """
        Get the feature names (vocabulary words) from the fitted vectorizer.
        
        Returns:
            List of feature names
        """
        if self.vectorizer is None:
            raise RuntimeError(
                "Vectorizer is not fitted. Call fit_vectorizer() first."
            )
        
        return self.vectorizer.get_feature_names_out()
    
    def get_config(self):
        """
        Get the preprocessor configuration as a dictionary.
        
        Useful for MLflow logging and reproducibility.
        
        Returns:
            Dictionary with configuration parameters
        """
        return {
            'token_pattern': self.token_pattern,
            'max_features': self.max_features,
            'lowercase': self.lowercase,
            'stop_words': str(self.stop_words),
            'vocabulary_size': len(self.vectorizer.vocabulary_) if self.vectorizer else None
        }
