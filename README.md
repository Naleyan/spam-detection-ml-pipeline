# Spam Detection NLP Pipeline

A production-ready NLP pipeline for spam detection on SMS and email messages using text classification.

## Overview

This project transforms notebook-based spam detection experiments into a modular, testable production pipeline. Following enterprise software engineering practices, it provides:

- **Modular architecture** with separated components (DataProcessor, TextPreprocessor, ModelTrainer, Evaluator)
- **Configurable text preprocessing** enabling systematic hyperparameter exploration
- **Cross-domain analysis** evaluating SMS-to-Email and Email-to-SMS transfer learning
- **MLflow integration** for comprehensive experiment tracking and reproducibility

The pipeline is designed to optimize spam detection across different communication channels while maintaining clean, maintainable code.

## Dataset Description

The project uses two spam detection datasets:

- **SMS Spam Dataset**: Short text messages (typically 50-150 characters) labeled as spam or ham
- **Email Spam Dataset**: Longer email messages labeled as spam or ham

Both datasets contain:
- `message` column: Raw text content
- `label` column: Binary classification (spam/ham)

Datasets are stored as CSV files in the `data/` directory and provided as part of the IMT Atlantique Data Science Toolkit course material.

## Project Structure

```
spam_detection/
├── data/
│ ├── sms_spam.csv
│ └── email_spam.csv
├── src/
│ ├── spam_detection/
│ │ ├── data_processor.py
│ │ ├── text_preprocessor.py
│ │ ├── model_trainer.py
│ │ └── evaluator.py
│ └── utils/
│ ├── config.py
│ ├── logger.py
│ └── utils.py
├── tests/
│ └── test_text_preprocessor.py
├── experiments/
├── mlruns/
├── pyproject.toml
└── README.md
```

## Installation

```bash
# Clone the repository
git clone https://gitlab.com/Naleyan/spam_detection.git
cd spam_detection

# Create virtual environment with uv
uv venv
source .venv/bin/activate

# Install dependencies
uv sync

# Verify installation
pytest tests/test_text_preprocessor.py -v

```

## Usage 
Basic Text Preprocessing 

from spam_detection.data_processor import DataProcessor
from spam_detection.text_preprocessor import TextPreprocessor

# Load data
processor = DataProcessor()
train_df, test_df = processor.load_and_preprocess()

# Configure preprocessing
text_prep = TextPreprocessor(
    token_pattern=r'\\b\\w{2,}\\b',
    max_features=5000,
    lowercase=False,
    stop_words=None
)

# Fit and transform
X_train = text_prep.fit_vectorizer(train_df['message'])
X_test = text_prep.transform_messages(test_df['message'])

Running Tests

```
pytest tests/test_text_preprocessor.py -v
```

### Advanced Models

[To be completed once ModelTrainer and Evaluator are implemented.]

### MLflow Experiment Tracking

[To be completed once MLflow logging is integrated into training and evaluation scripts.]

## Key Findings

[To be completed once experiments are conducted on SMS, email, combined, and cross-domain scenarios.]

Expected analysis axes:
- Impact of different tokenization patterns on SMS vs email performance.
- Effect of case normalization (lowercase on/off) on spam signal preservation.
- Influence of stop word removal on model performance and interpretability.
- Optimal vocabulary size (max_features) for each domain and for combined training.
- Transfer learning behaviour when training on SMS and testing on email, and vice versa.

## Model Performance

[To be completed once model evaluation is implemented.]

Examples of metrics to report:
- Accuracy, precision, recall, F1-score.
- Confusion matrix elements (TP, TN, FP, FN).
- Cross-validation statistics (mean and standard deviation across folds).
- Performance comparison across:
  - SMS only.
  - Email only.
  - Combined dataset.
  - Cross-domain (SMS→Email, Email→SMS).

## Methodology

### Text Preprocessing Pipeline

Current implemented steps:

1. **Text Cleaning**
   - Replace digit sequences with a `<NUM>` token.
   - Normalize whitespace by collapsing multiple spaces into a single space and stripping leading/trailing spaces.

2. **Tokenization**
   - Configurable regular expression patterns via the `token_pattern` parameter.
   - Default behaviour controlled through configuration in `utils/config.py`.

3. **Vectorization**
   - Use `CountVectorizer` to build bag-of-words features.
   - Key configurable options:
     - `max_features`: controls vocabulary size.
     - `lowercase`: enables or disables lowercasing.
     - `stop_words`: enables or disables stop word removal.
     - `token_pattern`: controls how tokens are extracted from text.

### Design Decisions

- **No lowercasing by default**: Preserves capitalization patterns, which are often strong spam indicators (e.g. messages written in ALL CAPS).
- **No stop word removal by default**: Short messages can lose important context if common words are removed; phrases like "you can win" may carry useful spam signals.
- **Config-driven preprocessing**: All default values and experiment grids are defined in `utils/config.py` to ensure reproducibility and simplify systematic exploration.

### Cross-Domain Strategy

Planned evaluation scenarios include:

- Training and testing on SMS only.
- Training and testing on email only.
- Training and testing on a combined SMS+email dataset.
- Cross-domain:
  - Train on SMS, test on email.
  - Train on email, test on SMS.

These scenarios will help quantify how well a model trained on one communication channel generalizes to another.

## Authors

- **[Aleian Nada]**: [To be completed – ModelTrainer, training scripts, MLflow integration.]
- **[El Bari Sara]**: [To be completed – DataProcessor, training scripts, MLflow integration.]
- **[Lansalot Eva]**: [To be completed – Evaluator, metrics computation, experiment analysis.]
- **[Daouairi Houda]**: TextPreprocessor implementation, configuration updates, logging integration, unit tests for text preprocessing.
