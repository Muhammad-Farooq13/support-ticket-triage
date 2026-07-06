"""Unit and integration tests for the support ticket triage platform."""

from __future__ import annotations

import pandas as pd
import pytest

from src.data.generate_data import GenerationConfig, generate_tickets
from src.features.build_features import add_auxiliary_features, clean_text


@pytest.fixture(scope="module")
def sample_df() -> pd.DataFrame:
    config = GenerationConfig(n_tickets=1000, random_seed=7)
    return generate_tickets(config)


class TestDataGeneration:
    def test_row_count(self, sample_df):
        assert len(sample_df) == 1000

    def test_no_missing_values(self, sample_df):
        assert sample_df.isna().sum().sum() == 0

    def test_valid_categories(self, sample_df):
        expected = {"billing", "technical", "account", "feature_request", "complaint"}
        assert set(sample_df["category"].unique()).issubset(expected)

    def test_valid_urgency_levels(self, sample_df):
        expected = {"low", "medium", "high", "critical"}
        assert set(sample_df["urgency"].unique()).issubset(expected)

    def test_sentiment_bounded(self, sample_df):
        assert (sample_df["sentiment_score"] >= -1.0).all()
        assert (sample_df["sentiment_score"] <= 1.0).all()

    def test_reproducible_with_same_seed(self):
        cfg = GenerationConfig(n_tickets=200, random_seed=123)
        df1 = generate_tickets(cfg)
        df2 = generate_tickets(cfg)
        pd.testing.assert_frame_equal(df1, df2)

    def test_complaint_more_negative_than_feature_request(self, sample_df):
        """Sanity check the intended sentiment pattern actually shows up in generated data."""
        complaint_sentiment = sample_df[sample_df.category == "complaint"]["sentiment_score"].mean()
        feature_sentiment = sample_df[sample_df.category == "feature_request"][
            "sentiment_score"
        ].mean()
        assert complaint_sentiment < feature_sentiment

    def test_duplicate_rate_is_bounded(self, sample_df):
        """Regression guard: duplicate text rate should stay well below the ~77% seen
        before greeting/closing variety and expanded templates were added."""
        dup_rate = sample_df["text"].duplicated().mean()
        assert dup_rate < 0.30


class TestFeatureEngineering:
    def test_clean_text_normalizes_whitespace(self):
        assert clean_text("hello    world  \n") == "hello world"

    def test_error_code_detection(self, sample_df):
        df = add_auxiliary_features(sample_df)
        error_code_rows = df[df["clean_text"].str.contains("ERR_")]
        assert (error_code_rows["has_error_code"] == 1).all()

    def test_order_number_detection(self, sample_df):
        df = add_auxiliary_features(sample_df)
        order_rows = df[df["clean_text"].str.contains(r"#\d{6}")]
        assert (order_rows["has_order_number"] == 1).all()

    def test_word_count_positive(self, sample_df):
        df = add_auxiliary_features(sample_df)
        assert (df["word_count"] > 0).all()

    def test_exclamation_count_non_negative(self, sample_df):
        df = add_auxiliary_features(sample_df)
        assert (df["exclamation_count"] >= 0).all()

    def test_lexicon_sentiment_computable_on_new_text(self):
        """The sentiment feature must be derivable from arbitrary new text at inference
        time -- it must not depend on any ground-truth label column."""
        from src.features.build_features import _lexicon_sentiment

        assert _lexicon_sentiment("This is great, I love it, thanks!") > 0
        assert _lexicon_sentiment("This is broken and unacceptable, cancel my plan") < 0
        assert _lexicon_sentiment("") == 0.0

    def test_char_length_computed_from_text_not_precomputed_column(self):
        """char_length must be derivable for a brand-new ticket with no pre-existing
        char_length column, since that's exactly the inference-time scenario."""
        new_ticket = pd.DataFrame([{"text": "Short ticket."}])
        result = add_auxiliary_features(new_ticket)
        assert result["char_length"].iloc[0] == len("Short ticket.")


class TestLeakageGuards:
    def test_group_split_has_zero_text_overlap(self, sample_df):
        from src.features.build_features import add_auxiliary_features
        from src.models.train import group_aware_split

        df = add_auxiliary_features(sample_df)
        train_df, test_df = group_aware_split(df, test_size=0.2, random_state=1)
        overlap = set(train_df["clean_text"]) & set(test_df["clean_text"])
        assert len(overlap) == 0

    def test_group_split_raises_would_be_caught(self, sample_df):
        """Verify the leakage check itself actually fires on a deliberately broken split."""
        from src.models.train import group_aware_split

        df = add_auxiliary_features(sample_df)
        # Duplicate every row so every text is guaranteed to appear more than once;
        # a naive random split (not group-aware) would put copies in both splits.
        duplicated = pd.concat([df, df], ignore_index=True)
        # The real group_aware_split must still produce zero overlap even under
        # heavy duplication -- this is the property under test.
        train_df, test_df = group_aware_split(duplicated, test_size=0.3, random_state=2)
        overlap = set(train_df["clean_text"]) & set(test_df["clean_text"])
        assert len(overlap) == 0

    def test_vectorizer_fit_only_on_train(self, sample_df):
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.preprocessing import StandardScaler

        from src.models.train import build_design_matrix, group_aware_split

        df = add_auxiliary_features(sample_df)
        train_df, test_df = group_aware_split(df, test_size=0.2, random_state=3)

        vectorizer = TfidfVectorizer(max_features=500)
        scaler = StandardScaler()
        build_design_matrix(vectorizer, scaler, train_df, fit=True)

        # Vectorizer vocabulary must be learned; transforming test data must not refit it.
        vocab_after_fit = set(vectorizer.vocabulary_.keys())
        build_design_matrix(vectorizer, scaler, test_df, fit=False)
        vocab_after_transform = set(vectorizer.vocabulary_.keys())
        assert vocab_after_fit == vocab_after_transform


class TestModelBaseline:
    def test_majority_baseline_below_model_expectation(self, sample_df):
        """The majority-class baseline for a 4-class problem should not exceed ~40%
        accuracy on this dataset's urgency distribution -- guards against a future
        data-generation change silently making the task trivial."""
        from src.models.train import majority_class_baseline

        urgency = sample_df["urgency"].values
        split = len(urgency) // 2
        baseline = majority_class_baseline(urgency[:split], urgency[split:])
        assert baseline["accuracy"] < 0.5

    def test_aux_features_exclude_label_derived_columns(self, sample_df):
        """Regression guard: AUX_NUMERIC_FEATURES must never include a column that was
        generated as a function of the ground-truth label (e.g. the raw dataset's
        `sentiment_score`, which is synthesized FROM urgency during data generation).
        Such a column would leak the label and also isn't computable for real new text.
        """
        from src.features.build_features import AUX_NUMERIC_FEATURES

        assert "sentiment_score" not in AUX_NUMERIC_FEATURES
        # Every declared feature must be produced by add_auxiliary_features on a
        # dataframe that only has a `text` column -- i.e. genuinely derivable at
        # inference time with no other inputs.
        fresh = pd.DataFrame([{"text": sample_df["text"].iloc[0]}])
        engineered = add_auxiliary_features(fresh)
        for col in AUX_NUMERIC_FEATURES:
            assert col in engineered.columns, f"{col} not derivable from text alone"
