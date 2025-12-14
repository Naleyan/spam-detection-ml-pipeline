"""
Data preprocessing module for Spam Detection Pipeline.

Handles loading, cleaning, splitting, and optional balancing
of SMS and Email datasets.
"""

import pandas as pd
from sklearn.model_selection import train_test_split
import mlflow

from utils.config import (
    DATA_PATH,
    SMS_FILE,
    EMAIL_FILE,
    MESSAGE_COL,
    LABEL_COL,
    TRAIN_TEST_SPLIT_SIZE,
    RANDOM_STATE,
    MLFLOW_EXPERIMENT_NAME,
    MLFLOW_TRACKING_URI,
)

from utils.logger import get_logger


class DataProcessor:
    """
    Handles loading and splitting SMS and email datasets.
    """

    def __init__(self):
        """Initialize the data processor."""
        self.sms_data = None
        self.email_data = None

    # ------------------------------------------------------------------
    # Data loading
    # ------------------------------------------------------------------
    def load_data(self):
        """
        Load SMS and Email datasets from CSV files.

        Returns:
            Tuple of (sms_df, email_df)
        """
        logger = get_logger()
        logger.substep("Loading SMS + Email datasets")

        # MLflow setup (same spirit as Air Quality pipeline)
        mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
        mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)

        # Prevent reloading unnecessarily
        if self.sms_data is not None and self.email_data is not None:
            logger.info("Data already loaded (cached).")
            return self.sms_data.copy(), self.email_data.copy()

        sms_path = DATA_PATH / SMS_FILE
        email_path = DATA_PATH / EMAIL_FILE

        self.sms_data = pd.read_csv(sms_path, sep=";")
        self.email_data = pd.read_csv(email_path)

        # Validate columns
        for df_name, df in [("SMS", self.sms_data), ("Email", self.email_data)]:
            for col in (MESSAGE_COL, LABEL_COL):
                if col not in df.columns:
                    raise ValueError(f"{df_name} dataset missing column: {col}")

        # Remove duplicates
        self.remove_duplicates()

        # Logging
        with logger.indent():
            logger.dataframe_info(self.sms_data, "SMS data")
            logger.dataframe_info(self.email_data, "Email data")

        # MLflow logging (dataset stats)
        mlflow.log_metric("sms_rows", self.sms_data.shape[0])
        mlflow.log_metric("email_rows", self.email_data.shape[0])

        logger.success("Data loading completed")
        return self.sms_data.copy(), self.email_data.copy()

    def remove_duplicates(self):
        """Remove exact duplicate rows."""
        logger = get_logger()
        logger.substep("Removing duplicates")

        if self.sms_data is not None:
            before = len(self.sms_data)
            self.sms_data = self.sms_data.drop_duplicates(
                subset=[MESSAGE_COL, LABEL_COL], ignore_index=True
            )
            with logger.indent():
                logger.info(f"SMS duplicates removed: {before - len(self.sms_data)}")

        if self.email_data is not None:
            before = len(self.email_data)
            self.email_data = self.email_data.drop_duplicates(
                subset=[MESSAGE_COL, LABEL_COL], ignore_index=True
            )
            with logger.indent():
                logger.info(f"Email duplicates removed: {before - len(self.email_data)}")

        logger.success("Duplicate removal completed")

    # ------------------------------------------------------------------
    # Train / test splits
    # ------------------------------------------------------------------
    def train_eval_sms(self):
        """SMS-only split."""
        logger = get_logger()
        logger.substep("Scenario: SMS-only")

        if self.sms_data is None:
            self.load_data()

        X_train, X_test, y_train, y_test = train_test_split(
            self.sms_data[MESSAGE_COL],
            self.sms_data[LABEL_COL],
            test_size=TRAIN_TEST_SPLIT_SIZE,
            random_state=RANDOM_STATE,
            stratify=self.sms_data[LABEL_COL],
        )

        with logger.indent():
            logger.info(f"Train size: {len(X_train)} | Test size: {len(X_test)}")

        return X_train, X_test, y_train, y_test

    def train_eval_email(self):
        """Email-only split."""
        logger = get_logger()
        logger.substep("Scenario: Email-only")

        if self.email_data is None:
            self.load_data()

        X_train, X_test, y_train, y_test = train_test_split(
            self.email_data[MESSAGE_COL],
            self.email_data[LABEL_COL],
            test_size=TRAIN_TEST_SPLIT_SIZE,
            random_state=RANDOM_STATE,
            stratify=self.email_data[LABEL_COL],
        )

        with logger.indent():
            logger.info(f"Train size: {len(X_train)} | Test size: {len(X_test)}")

        return X_train, X_test, y_train, y_test

    def train_sms_eval_email(self):
        """Train on SMS, evaluate on Email."""
        logger = get_logger()
        logger.substep("Scenario: Train on SMS → Eval on Email")

        if self.sms_data is None or self.email_data is None:
            self.load_data()

        X_train = self.sms_data[MESSAGE_COL]
        y_train = self.sms_data[LABEL_COL]
        X_test = self.email_data[MESSAGE_COL]
        y_test = self.email_data[LABEL_COL]

        with logger.indent():
            logger.info(f"Train size: {len(X_train)} | Test size: {len(X_test)}")

        return X_train, X_test, y_train, y_test

    def train_eval_combined(self):
        """Combined SMS + Email split."""
        logger = get_logger()
        logger.substep("Scenario: Combined")

        if self.sms_data is None or self.email_data is None:
            self.load_data()

        combined = pd.concat([self.sms_data, self.email_data], ignore_index=True)

        X_train, X_test, y_train, y_test = train_test_split(
            combined[MESSAGE_COL],
            combined[LABEL_COL],
            test_size=TRAIN_TEST_SPLIT_SIZE,
            random_state=RANDOM_STATE,
            stratify=combined[LABEL_COL],
        )

        with logger.indent():
            logger.info(f"Train size: {len(X_train)} | Test size: {len(X_test)}")

        return X_train, X_test, y_train, y_test

    # ------------------------------------------------------------------
    # Balancing
    # ------------------------------------------------------------------
    def balance_training_data(self, X_train, y_train):
        """Oversample minority class."""
        logger = get_logger()
        logger.substep("Balancing training data")

        data = pd.concat([X_train.reset_index(drop=True),
                          y_train.reset_index(drop=True)], axis=1)

        counts = y_train.value_counts()
        with logger.indent():
            logger.info(f"Before balancing: {counts.to_dict()}")

        if counts.max() == counts.min():
            logger.success("Already balanced")
            return X_train, y_train

        minority = counts.idxmin()
        diff = counts.max() - counts.min()

        extra = data[data[LABEL_COL] == minority].sample(
            n=diff, replace=True, random_state=RANDOM_STATE
        )

        balanced = pd.concat([data, extra], ignore_index=True)

        y_balanced = balanced[LABEL_COL]
        with logger.indent():
            logger.info(f"After balancing: {y_balanced.value_counts().to_dict()}")

        mlflow.log_metric("oversampled_samples", diff)

        logger.success("Balancing completed")
        return balanced[MESSAGE_COL], y_balanced

    # ------------------------------------------------------------------
    # Pipeline
    # ------------------------------------------------------------------
    def preprocess_data(self, scenario="sms_only", balance=False):
        """
        Apply preprocessing pipeline based on chosen scenario.
        """
        
        logger = get_logger()
        logger.substep("Starting preprocessing pipeline")
        
        valid = {"sms_only", "email_only", "sms_to_email", "combined"}
        if scenario not in valid:
            raise ValueError(
                f"Unknown scenario: {scenario}. Expected: "
                "sms_only, email_only, sms_to_email, combined."
            )

        # MLflow setup
        mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
        mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)

        # Start a new run for each call to avoid param collisions in tests
        # If no parent run exists, MLflow will create a normal run.
        with mlflow.start_run(nested=True, run_name=f"preprocess_{scenario}"):
            mlflow.log_param("scenario", scenario)
            mlflow.log_param("balance", bool(balance))

            if self.sms_data is None or self.email_data is None:
                self.load_data()

            with logger.indent():
                logger.info(f"Scenario: {scenario}")
                logger.info(f"Balance: {balance}")

            if scenario == "sms_only":
                train_messages, test_messages, train_labels, test_labels = self.train_eval_sms()
            elif scenario == "email_only":
                train_messages, test_messages, train_labels, test_labels = self.train_eval_email()
            elif scenario == "sms_to_email":
                train_messages, test_messages, train_labels, test_labels = self.train_sms_eval_email()
            elif scenario == "combined":
                train_messages, test_messages, train_labels, test_labels = self.train_eval_combined()

            if balance:
                train_messages, train_labels = self.balance_training_data(train_messages, train_labels)

            mlflow.log_metric("train_size", int(len(train_messages)))
            mlflow.log_metric("test_size", int(len(test_messages)))

        logger.success("Preprocessing pipeline completed")
        return train_messages, test_messages, train_labels, test_labels

    def load_and_preprocess(self, scenario="sms_only", **kwargs):
        """Convenience wrapper."""
        self.load_data()
        return self.preprocess_data(scenario=scenario, **kwargs)
    
    
    
    