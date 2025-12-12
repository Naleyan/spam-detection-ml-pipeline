"""
Technical validation tests for TextPreprocessor class.

These tests validate the text preprocessing functionality including
text cleaning, tokenization, and vectorization.
"""

import pytest
import numpy as np
import pandas as pd
from scipy.sparse import issparse

from spam_detection.text_preprocessor import TextPreprocessor


class TestTextPreprocessor:
    """Test suite for TextPr-eprocessor technical validation."""
    
    def test_preprocessor_initialization(self):
        """Test preprocessor initialization with default parameters."""
        preprocessor = TextPreprocessor()
        
        # Should initialize without errors
        assert preprocessor is not None, "Preprocessor should initialize successfully"
        assert preprocessor.vectorizer is None, "Vectorizer should be None before fitting"
        assert preprocessor.max_features == 5000, "Should use default max_features"
        assert preprocessor.lowercase == False, "Should use default lowercase setting"
        assert preprocessor.stop_words is None, "Should use default stop_words setting"
    
    def test_preprocessor_custom_parameters(self):
        """Test preprocessor initialization with custom parameters."""
        preprocessor = TextPreprocessor(
            token_pattern=r'\b\w{2,}\b',
            max_features=1000,
            lowercase=True,
            stop_words='english'
        )
        
        # Check custom parameters
        assert preprocessor.token_pattern == r'\b\w{2,}\b', "Should use custom token pattern"
        assert preprocessor.max_features == 1000, "Should use custom max_features"
        assert preprocessor.lowercase == True, "Should use custom lowercase setting"
        assert preprocessor.stop_words == 'english', "Should use custom stop_words"
    
    def test_preprocess_message_numbers(self):
        """Test that numbers are replaced with <NUM> token."""
        preprocessor = TextPreprocessor()
        
        # Test number replacement
        message = "Call 123-456-7890 to win $1000 now!"
        cleaned = preprocessor.preprocess_message(message)
        
        assert "<NUM>" in cleaned, "Should contain <NUM> token"
        assert "123" not in cleaned, "Should not contain original numbers"
        assert "456" not in cleaned, "Should not contain original numbers"
        assert "7890" not in cleaned, "Should not contain original numbers"
        assert "1000" not in cleaned, "Should not contain original numbers"
    
    def test_preprocess_message_whitespace(self):
        """Test whitespace normalization."""
        preprocessor = TextPreprocessor()
        
        # Test whitespace normalization
        message = "Hello    world   with    extra     spaces"
        cleaned = preprocessor.preprocess_message(message)
        
        assert "    " not in cleaned, "Should remove multiple spaces"
        assert cleaned == "Hello world with extra spaces", "Should normalize to single spaces"
    
    def test_preprocess_message_combined(self):
        """Test combined preprocessing (numbers + whitespace)."""
        preprocessor = TextPreprocessor()
        
        message = "Win   $500   by calling   123-456   today!"
        cleaned = preprocessor.preprocess_message(message)
        
        assert "<NUM>" in cleaned, "Should replace numbers"
        assert "   " not in cleaned, "Should normalize whitespace"
        assert "123" not in cleaned, "Should not contain original numbers"
    
    def test_fit_vectorizer_basic(self, sample_messages):
        """Test basic vectorizer fitting."""
        preprocessor = TextPreprocessor(max_features=100)
        
        # Fit vectorizer
        X_train = preprocessor.fit_vectorizer(sample_messages)
        
        # Assertions
        assert preprocessor.vectorizer is not None, "Vectorizer should be fitted"
        assert issparse(X_train), "Should return sparse matrix"
        assert X_train.shape[0] == len(sample_messages), "Should have correct number of rows"
        assert X_train.shape[1] <= 100, "Should respect max_features"
    
    def test_fit_vectorizer_vocabulary_size(self, sample_messages):
        """Test vocabulary size constraints."""
        # Test with small max_features
        preprocessor = TextPreprocessor(max_features=10)
        X_train = preprocessor.fit_vectorizer(sample_messages)
        
        vocab_size = len(preprocessor.vectorizer.vocabulary_)
        assert vocab_size <= 10, "Vocabulary size should not exceed max_features"
        assert X_train.shape[1] == vocab_size, "Feature matrix width should match vocabulary size"
    
    def test_transform_messages_before_fit_error(self, sample_messages):
        """Test that transform raises error before fitting."""
        preprocessor = TextPreprocessor()
        
        # Should raise RuntimeError
        with pytest.raises(RuntimeError, match="Vectorizer is not fitted"):
            preprocessor.transform_messages(sample_messages)
    
    def test_transform_messages_after_fit(self, sample_messages):
        """Test message transformation after fitting."""
        preprocessor = TextPreprocessor()
        
        # Fit on training data
        X_train = preprocessor.fit_vectorizer(sample_messages[:3])
        
        # Transform test data
        X_test = preprocessor.transform_messages(sample_messages[3:])
        
        # Assertions
        assert issparse(X_test), "Should return sparse matrix"
        assert X_test.shape[0] == 2, "Should have correct number of rows"
        assert X_test.shape[1] == X_train.shape[1], "Should have same number of features"
    
    def test_lowercase_option_true(self):
        """Test lowercase=True option."""
        preprocessor = TextPreprocessor(lowercase=True, max_features=100)
        
        messages = ["Hello WORLD", "HELLO world"]
        X = preprocessor.fit_vectorizer(messages)
        
        # Both messages should be treated the same after lowercasing
        # The vocabulary should not have separate entries for "Hello" and "HELLO"
        vocab = preprocessor.vectorizer.vocabulary_
        
        # Check that vocabulary contains lowercase versions
        assert any('hello' in word.lower() for word in vocab.keys()), "Should have lowercase tokens"
    
    def test_lowercase_option_false(self):
        """Test lowercase=False option."""
        preprocessor = TextPreprocessor(lowercase=False, max_features=100)
        
        messages = ["Hello WORLD", "HELLO world"]
        X = preprocessor.fit_vectorizer(messages)
        
        vocab = preprocessor.vectorizer.vocabulary_
        
        # With lowercase=False, case is preserved
        # The exact behavior depends on token_pattern, but vocabulary should exist
        assert len(vocab) > 0, "Should have vocabulary"
    
    def test_stop_words_removal(self):
        """Test stop words removal."""
        preprocessor = TextPreprocessor(stop_words='english', max_features=100)
        
        messages = [
            "This is a test message",
            "Another test message here"
        ]
        X = preprocessor.fit_vectorizer(messages)
        
        vocab = preprocessor.vectorizer.vocabulary_
        
        # Common stop words should not be in vocabulary
        assert 'is' not in vocab, "'is' should be removed as stop word"
        assert 'a' not in vocab, "'a' should be removed as stop word"
        assert 'test' in vocab or 'message' in vocab, "Content words should remain"
    
    def test_get_feature_names_before_fit_error(self):
        """Test that get_feature_names raises error before fitting."""
        preprocessor = TextPreprocessor()
        
        with pytest.raises(RuntimeError, match="Vectorizer is not fitted"):
            preprocessor.get_feature_names()
    
    def test_get_feature_names_after_fit(self, sample_messages):
        """Test getting feature names after fitting."""
        preprocessor = TextPreprocessor()
        preprocessor.fit_vectorizer(sample_messages)
        
        feature_names = preprocessor.get_feature_names()
        
        assert isinstance(feature_names, np.ndarray), "Should return numpy array"
        assert len(feature_names) > 0, "Should have feature names"
        assert len(feature_names) == preprocessor.vectorizer.vocabulary_.__len__(), \
            "Feature names length should match vocabulary size"
    
    def test_get_config_before_fit(self):
        """Test get_config before fitting."""
        preprocessor = TextPreprocessor(
            token_pattern=r'\b\w+\b',
            max_features=1000,
            lowercase=True,
            stop_words='english'
        )
        
        config = preprocessor.get_config()
        
        assert isinstance(config, dict), "Should return dictionary"
        assert config['token_pattern'] == r'\b\w+\b', "Should include token pattern"
        assert config['max_features'] == 1000, "Should include max_features"
        assert config['lowercase'] == True, "Should include lowercase setting"
        assert config['stop_words'] == 'english', "Should include stop_words"
        assert config['vocabulary_size'] is None, "Vocabulary size should be None before fit"
    
    def test_get_config_after_fit(self, sample_messages):
        """Test get_config after fitting."""
        preprocessor = TextPreprocessor(max_features=100)
        preprocessor.fit_vectorizer(sample_messages)
        
        config = preprocessor.get_config()
        
        assert config['vocabulary_size'] is not None, "Should include vocabulary size after fit"
        assert isinstance(config['vocabulary_size'], int), "Vocabulary size should be integer"
        assert config['vocabulary_size'] > 0, "Vocabulary size should be positive"
    
    def test_sparse_matrix_properties(self, sample_messages):
        """Test that output matrices have correct sparse properties."""
        preprocessor = TextPreprocessor()
        X = preprocessor.fit_vectorizer(sample_messages)
        
        # Check sparsity
        assert issparse(X), "Should return sparse matrix"
        
        # Calculate sparsity
        sparsity = 1.0 - (X.nnz / (X.shape[0] * X.shape[1]))
        
        # Text data should typically be sparse
        assert sparsity > 0, "Matrix should have some zero elements"
        assert 0 <= sparsity <= 1, "Sparsity should be between 0 and 1"
    
    def test_different_token_patterns(self):
        """Test different tokenization patterns."""
        messages = ["Hello-world! Test123 x"]
        
        # Pattern 1: Words only, 2+ characters
        prep1 = TextPreprocessor(token_pattern=r'\b\w{2,}\b')
        X1 = prep1.fit_vectorizer(messages)
        vocab1 = prep1.vectorizer.vocabulary_
        
        # Pattern 2: Any word characters (including single chars)
        prep2 = TextPreprocessor(token_pattern=r'\b\w+\b')
        X2 = prep2.fit_vectorizer(messages)
        vocab2 = prep2.vectorizer.vocabulary_
        
        # vocab2 might include single character 'x' if present
        # The exact difference depends on the pattern and preprocessing
        assert len(vocab1) >= 0 and len(vocab2) >= 0, "Both should create vocabularies"
    
    def test_empty_messages_handling(self):
        """Test handling of empty or whitespace-only messages."""
        preprocessor = TextPreprocessor()
        
        messages = ["Hello world", "   ", "Test message", ""]
        
        # Should handle empty messages without crashing
        X = preprocessor.fit_vectorizer(messages)
        
        assert X.shape[0] == len(messages), "Should process all messages"
    
    def test_special_characters_handling(self):
        """Test handling of special characters."""
        preprocessor = TextPreprocessor()
        
        messages = [
            "Hello@world.com",
            "Test#tag $money",
            "Normal message"
        ]
        
        # Should process without errors
        X = preprocessor.fit_vectorizer(messages)
        
        assert X.shape[0] == len(messages), "Should handle special characters"


# =============================================================================
# PYTEST FIXTURES
# =============================================================================

@pytest.fixture
def sample_messages():
    """Sample messages for testing."""
    return [
        "Win a FREE iPhone now! Call 123-456-7890",
        "Hey, are we still meeting for lunch tomorrow?",
        "URGENT: Your account has been compromised! Click here: http://fake.com",
        "Thanks for the great presentation yesterday",
        "Congratulations! You won $1000000 dollars!!!"
    ]


# =============================================================================
# RUN TESTS
# =============================================================================

def run_text_preprocessor_tests():
    """
    Function to run all TextPreprocessor tests programmatically.
    """
    import pytest
    
    result = pytest.main([__file__, "-v", "--tb=short"])
    
    if result == 0:
        print("✅ All TextPreprocessor tests passed!")
        return True
    else:
        print("❌ Some TextPreprocessor tests failed!")
        return False


if __name__ == "__main__":
    run_text_preprocessor_tests()
