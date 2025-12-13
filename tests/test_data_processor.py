"""
Technical validation tests for DataProcessor class.

These tests check that:
- data is loaded from CSVs in utils.config
- duplicates are removed correctly
- the different scenarios (sms_only, email_only, sms_to_email, combined)
  produce sensible train/test splits
- the balancing function equalizes class counts
"""

import pandas as pd
import pytest

from pipeline.data_processor import DataProcessor
from utils import config as config_module


class TestDataProcessor:
    """Test suite for DataProcessor technical validation."""

    # ---------------------------------------------------------------------
    # Fixtures
    # ---------------------------------------------------------------------
    @pytest.fixture
    def processor_with_data(self, tmp_path, monkeypatch):
        """
        Create a DataProcessor wired to temporary SMS/Email CSV files.

        We create:
        - 6 unique SMS rows (3 ham, 3 spam) + 2 duplicates
        - 6 unique Email rows (3 ham, 3 spam) + 2 duplicates

        This is small but large enough for stratified splits.
        """
        # 1) Patch DATA_PATH inside spam_detection.data_processor
        monkeypatch.setattr(
            "pipeline.data_processor.DATA_PATH",        # <--- On pointe vers 'pipeline'
            tmp_path,
            raising=False,
        )

        # 2) Build SMS dataset
        sms_rows = [
            ("hello there 1", 0),
            ("hello there 2", 0),
            ("hello there 3", 0),
            ("win money now 1", 1),
            ("win money now 2", 1),
            ("win money now 3", 1),
            # duplicates
            ("hello there 1", 0),
            ("win money now 1", 1),
        ]
        sms_df = pd.DataFrame(
            sms_rows,
            columns=[config_module.MESSAGE_COL, config_module.LABEL_COL],
        )
        sms_path = tmp_path / config_module.SMS_FILE
        sms_df.to_csv(sms_path, sep=";", index=False)

        # 3) Build Email dataset
        email_rows = [
            ("meeting tomorrow 1", 0),
            ("meeting tomorrow 2", 0),
            ("project update", 0),
            ("cheap meds online 1", 1),
            ("cheap meds online 2", 1),
            ("lottery winner", 1),
            # duplicates
            ("meeting tomorrow 1", 0),
            ("cheap meds online 1", 1),
        ]
        email_df = pd.DataFrame(
            email_rows,
            columns=[config_module.MESSAGE_COL, config_module.LABEL_COL],
        )
        email_path = tmp_path / config_module.EMAIL_FILE
        email_df.to_csv(email_path, index=False)

        # 4) DataProcessor (it will read from patched DATA_PATH)
        processor = DataProcessor()

        return processor, sms_df, email_df

    # ---------------------------------------------------------------------
    # Tests
    # ---------------------------------------------------------------------
    def test_load_data_success_and_deduplication(self, processor_with_data):
        """load_data should read CSVs, validate columns and remove duplicates."""
        processor, original_sms, original_email = processor_with_data

        sms_df, email_df = processor.load_data()

        # Type checks
        assert isinstance(sms_df, pd.DataFrame)
        assert isinstance(email_df, pd.DataFrame)

        # Expected unique sizes (apply same drop_duplicates logic as DataProcessor)
        expected_sms_unique = original_sms.drop_duplicates(
            subset=[config_module.MESSAGE_COL, config_module.LABEL_COL],
            ignore_index=True,
        )
        expected_email_unique = original_email.drop_duplicates(
            subset=[config_module.MESSAGE_COL, config_module.LABEL_COL],
            ignore_index=True,
        )

        assert len(sms_df) == len(expected_sms_unique)
        assert len(email_df) == len(expected_email_unique)

        # Columns must be present
        for df in (sms_df, email_df):
            assert config_module.MESSAGE_COL in df.columns
            assert config_module.LABEL_COL in df.columns

    def test_load_data_is_cached(self, processor_with_data, monkeypatch):
        """Calling load_data twice should not re-read from disk."""
        processor, _, _ = processor_with_data

        # First call: should load from CSV
        sms1, email1 = processor.load_data()

        # Patch pd.read_csv to raise if called again
        def _fail(*args, **kwargs):
            raise RuntimeError("read_csv called again!")

        monkeypatch.setattr("pandas.read_csv", _fail)

        # Second call: should use cached data, not call read_csv
        sms2, email2 = processor.load_data()

        pd.testing.assert_frame_equal(sms1, sms2)
        pd.testing.assert_frame_equal(email1, email2)

    def test_train_eval_sms_split_structure(self, processor_with_data):
        """SMS-only split should respect total size and be non-empty."""
        processor, _, _ = processor_with_data
        processor.load_data()

        total_sms = len(processor.sms_data)

        train_m, test_m, train_y, test_y = processor.train_eval_sms()

        # Sizes
        assert len(train_m) + len(test_m) == total_sms
        assert len(train_y) + len(test_y) == total_sms

        # Alignment
        assert len(train_m) == len(train_y)
        assert len(test_m) == len(test_y)

        # Both parts should be non-empty
        assert len(train_m) > 0
        assert len(test_m) > 0

    def test_train_eval_email_split_structure(self, processor_with_data):
        """Email-only split should respect total size and be non-empty."""
        processor, _, _ = processor_with_data
        processor.load_data()

        total_email = len(processor.email_data)

        train_m, test_m, train_y, test_y = processor.train_eval_email()

        assert len(train_m) + len(test_m) == total_email
        assert len(train_y) + len(test_y) == total_email
        assert len(train_m) == len(train_y)
        assert len(test_m) == len(test_y)
        assert len(train_m) > 0
        assert len(test_m) > 0

    def test_train_sms_eval_email_uses_full_datasets(self, processor_with_data):
        """sms_to_email scenario uses all SMS for training and all Email for testing."""
        processor, _, _ = processor_with_data
        processor.load_data()

        train_m, test_m, train_y, test_y = processor.train_sms_eval_email()

        assert len(train_m) == len(processor.sms_data)
        assert len(train_y) == len(processor.sms_data)
        assert len(test_m) == len(processor.email_data)
        assert len(test_y) == len(processor.email_data)

    def test_train_eval_combined_splits_both_domains(self, processor_with_data):
        """combined scenario merges SMS+Email then splits."""
        processor, _, _ = processor_with_data
        processor.load_data()

        total_combined = len(processor.sms_data) + len(processor.email_data)

        train_m, test_m, train_y, test_y = processor.train_eval_combined()

        assert len(train_m) + len(test_m) == total_combined
        assert len(train_y) + len(test_y) == total_combined
        assert len(train_m) == len(train_y)
        assert len(test_m) == len(test_y)

    # ------------------------------------------------------------------
    # balance_training_data tests
    # ------------------------------------------------------------------
    def test_balance_training_data_makes_classes_equal(self):
        """balance_training_data should oversample minority class."""
        processor = DataProcessor()

        messages = pd.Series(
            ["m1", "m2", "m3", "m4"],
            name=config_module.MESSAGE_COL,
        )
        labels = pd.Series(
            [0, 0, 0, 1],
            name=config_module.LABEL_COL,
        )

        balanced_m, balanced_y = processor.balance_training_data(messages, labels)

        counts = balanced_y.value_counts()
        assert counts[0] == counts[1]

        # Same number of rows for messages and labels
        assert len(balanced_m) == len(balanced_y)

    def test_balance_training_data_keeps_balanced_set_unchanged(self):
        """If data is already balanced, balance_training_data should return it unchanged."""
        processor = DataProcessor()

        messages = pd.Series(
            ["m1", "m2", "m3", "m4"],
            name=config_module.MESSAGE_COL,
        )
        labels = pd.Series(
            [0, 1, 0, 1],
            name=config_module.LABEL_COL,
        )

        balanced_m, balanced_y = processor.balance_training_data(messages, labels)

        pd.testing.assert_series_equal(messages, balanced_m)
        pd.testing.assert_series_equal(labels, balanced_y)

    # ------------------------------------------------------------------
    # preprocess_data / load_and_preprocess tests
    # ------------------------------------------------------------------
    def test_preprocess_data_pipeline_execution(self, processor_with_data):
        """preprocess_data should run end-to-end for all scenarios."""
        processor, _, _ = processor_with_data
        processor.load_data()

        # sms_only
        train_m, test_m, train_y, test_y = processor.preprocess_data(
            scenario="sms_only",
            balance=False,
        )
        assert len(train_m) > 0 and len(test_m) > 0

        # email_only
        train_m, test_m, train_y, test_y = processor.preprocess_data(
            scenario="email_only",
            balance=False,
        )
        assert len(train_m) > 0 and len(test_m) > 0

        # sms_to_email
        train_m, test_m, train_y, test_y = processor.preprocess_data(
            scenario="sms_to_email",
            balance=False,
        )
        assert len(train_m) == len(processor.sms_data)
        assert len(test_m) == len(processor.email_data)

        # combined
        train_m, test_m, train_y, test_y = processor.preprocess_data(
            scenario="combined",
            balance=False,
        )
        total_combined = len(processor.sms_data) + len(processor.email_data)
        assert len(train_m) + len(test_m) == total_combined

    def test_preprocess_data_invalid_scenario_raises(self, processor_with_data):
        """Unknown scenario string should raise ValueError."""
        processor, _, _ = processor_with_data
        processor.load_data()

        with pytest.raises(ValueError):
            processor.preprocess_data(scenario="unknown_scenario")

    def test_load_and_preprocess_convenience_method(self, processor_with_data):
        """load_and_preprocess should behave like load_data + preprocess_data."""
        processor, _, _ = processor_with_data

        train_m, test_m, train_y, test_y = processor.load_and_preprocess(
            scenario="sms_only",
            balance=False,
        )

        # Data should be non-empty
        assert len(train_m) > 0
        assert len(test_m) > 0
        assert len(train_m) == len(train_y)
        assert len(test_m) == len(test_y)
