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
│ └── test_model_trainer.py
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
**Basic Text Preprocessing**

from spam_detection.data_processor import DataProcessor
from spam_detection.text_preprocessor import TextPreprocessor

**Model Training**

from spam_detection.model_trainer import ModelTrainer

**Evaluator**

from spam_detection.evaluator import Evaluator
from sklearn.linear_model import LogisticRegression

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

The pipeline supports a tiered approach to model selection, ranging from interpretable baselines to high-performance ensemble methods. All models are configurable via `utils/config.py`:
1. **Baseline Models (Lightweight)**
    - Logistic Regression (`logistic_regression`): Selected as the primary baseline for its simplicity, interpretability, and ability to output probabilities. Configured with `max_iter=1000` to ensure convergence on sparse text data.

### MLflow Experiment Tracking

The pipeline features deep integration with MLflow to ensure reproducibility and traceability of all experiments. The tracking is split across components:

1. **Parameter Logging (ModelTrainer):**

    - Model Hyperparameters: Automatically logs all parameters of the instantiated model (e.g., C, solver, alpha, n_estimators).

    - Data Metadata: Logs input dimensions `n_features` (vocabulary size) and `n_samples` to track the impact of preprocessing choices.

    - Configuration: Logs pipeline settings like `token_pattern`, `max_features`, and `stop_words` settings.

2. **Evaluation Metrics (Evaluator):**
    - Logs aggredated cross-validation results (mean and standard deviation) for F1-score, Precision, Recall and Accuracy.

![MLflow dashboard showing runs withs different parameters and resulting metrics](/images/1.jpg)



## Key Findings

We ran a full experiment grid search across multiple **preprocessing settings** and **data scenarios**, tracked with **MLflow**, using **Logistic Regression + Bag-of-Words (CountVectorizer)** for spam detection.

---

### Best Overall Configuration (Selected by CV F1)

The best-performing setup (highest **cross-validation F1**) was:

- **Scenario:** `email_only`
- **Vocabulary size (`max_features`):** `10000`
- **Tokenization pattern:** `email_friendly`
- **Lowercasing:** `True`
- **Stop words removal:** `None`

**Interpretation**
- Performance is best when training/evaluating on **email data only** (`email_only`).
- A larger vocabulary (10k) improves results because email text is richer and more diverse.
- The `email_friendly` regex captures useful tokens like **URLs, domains, and email-like patterns** (`@`, `.`, `-`, `/`, `+`…).
- Lowercasing improves consistency and reduces vocabulary fragmentation.
- Stopword removal was not beneficial here; keeping all words preserved useful signal.

---

### Best Scores (Email-Only)

With the best configuration above:

- **Best CV F1:** `0.9723`
- **Best Test F1:** `0.9680`
- **Best Test Accuracy:** `0.9811`

These results are strong and consistent, showing good generalization (CV and test scores are close).

---

### 🔧 Hyperparameter Optimization Result (`--optimize`)

When enabling Logistic Regression optimization (GridSearchCV), the best parameters were:

```json
{"C": 1.0, "solver": "lbfgs", "max_iter": 1000}
```

## Model Performance

The following results were obtained using Stratified Cross-Validation on the SMS Spam dataset. We compared a baseline configuration against an optimized configuration to demonstrate the pipeline's capabilities.

![MLflow "Compare Runs"](/images/2.jpg)


**Comparative Analysis**

We observed a clear performance improvement when increasing the vocabulary size and applying hyperparameter optimization.

![MLflow "Compare Runs"](/images/5.jpg)

**Detailed Metrics**

The table below summarizes the performance metrics logged via MLflow for the best performing model (optimized Logistic Regression):

| Metrics | Value (Mean) | Std Dev | Interpretation |
|-----|-----|-----|-----|
|Accuracy | 97.7% | 0.006 | High overall correctness |
|Precision | 96.1% | 0.021 | Very few false positives (legitimate SMS marked as spam)|
| Recall | 85.5% | 0.032 | 85% of actual spam maessages were correctly caught |
| F1-Score | 90.5% | 0.026 | String balance between precision and recall |

**Key insight:**

The high precision (96.1%) indicates the model is "safe" — it rarely blocks legitimate messages. The lower recall (85.5%) suggests that while it is safe, about 15% of spam messages still reach the inbox, which is a typical trade-off in initial spam filtering layers.

**Hyperparameter Impact:**

Using MLflow's Parallel Coordinates plot, we can visualize the relationship between the vocabulary size (`max_features`), the regularization parameter (`C`), and the resulting F1-Score.

![MLflow "Compare Runs"](/images/4.jpg)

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

### Model Training Strategy
- Lightweight Classifiers: Priority is given to lightweight models (Logistic Regressions) as they are fast, cheap, and run locally, making them ideal for initial spam filtering layers.
- MLflow Integration: The ModelTrainer automatically detects active MLflow runs and logs:
  - Model hyperparameters (e.g., C, alpha, n_estimators).
  - Input data metadata (vocabulary size, number of samples)
  - Training metrics (Accuracy)

### Evaluation Strategy
The evaluation logic is encapsulated in the `Evaluator` class, designed specifically to handle the class imbalance inherent in spam datasets:
1. **Stratified Cross-Validation:**
    - Uses `StratifiedKFold` instead of random splitting. This ensures that the ratio of spam-to-ham messages is preserved in every fold, preventing validation sets with zero spam samples.

2. **Metrics Selection:**
    - **F1-Score:** Used as the primary metric for hyperparameter optimization (`GridSearchCV`) to balance Precision and Recall.
    - **Precision & Recall:** Calculated independently to monitor the trade-off between missing spam (Recall) and flagging legitimate emails (Precision).

3. **Stability Tracking:**
    - The pipeline calculates and logs the standard deviation (`_std`) of metrics across folds to identify unstable models that perform inconsistently on different data subsets.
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

- **Aleian Nada**: Implemented the Evaluator class, defining classification metrics, Stratified Cross-Validation logic, and F1-score optimization strategies. Validated via test_evaluator.py
- **El Bari Sara**: DataProcessor, Config file, MLflow integration, Unit tests, run_pipeline
- **Lansalot Eva**: ModelTrainer implementation, unit tests (test_model_trainer.py), support for simple classifiers, MLflow integration.
- **Daouairi Houda**: TextPreprocessor implementation, configuration updates, logging integration, unit tests for text preprocessing.
