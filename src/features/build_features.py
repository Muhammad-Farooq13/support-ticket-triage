"""
Feature engineering for support ticket text.

TF-IDF vectorization itself is fit inside the model training pipeline (on
the train split only, to avoid vocabulary leakage from test-set vocabulary
into training). This module handles the preprocessing that happens BEFORE
vectorization: text cleaning, and a small set of auxiliary numeric signals
that are cheap, interpretable, and complement the TF-IDF representation
(e.g. exclamation marks and all-caps words correlate with urgency/sentiment
in real support tickets).

Usage:
    python -m src.features.build_features --input data/raw/tickets.csv \
        --output data/processed/features.parquet
"""

from __future__ import annotations

import argparse
import logging
import re
from pathlib import Path

import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-8s | %(message)s")
logger = logging.getLogger(__name__)

AUX_NUMERIC_FEATURES = [
    "char_length",
    "word_count",
    "exclamation_count",
    "question_count",
    "has_error_code",
    "has_order_number",
    "all_caps_word_count",
    "lexicon_sentiment",
]
TARGET_CATEGORY = "category"
TARGET_URGENCY = "urgency"

# Small hand-authored polarity lexicon for a lightweight, text-derived sentiment proxy.
# This is intentionally simple (not a trained sentiment model) but, critically, it is
# computed FROM THE TEXT ITSELF and therefore works on any new, unseen ticket -- unlike
# the `sentiment_score` column in the raw data, which was generated as a function of the
# ground-truth urgency label during synthetic data creation and would leak label
# information if used as a model feature (and isn't computable for real new text anyway).
NEGATIVE_WORDS = {
    "broken",
    "crashed",
    "failing",
    "unacceptable",
    "disappointed",
    "frustrated",
    "worse",
    "cancel",
    "cancelling",
    "issue",
    "problem",
    "wrong",
    "never",
    "locked",
    "declined",
    "outage",
    "bounced",
    "escalate",
    "unresolved",
    "delayed",
    "again",
}
POSITIVE_WORDS = {
    "great",
    "love",
    "would",
    "improve",
    "please",
    "thanks",
    "helpful",
    "appreciate",
    "nice",
    "good",
    "useful",
    "faster",
    "easier",
}


def _lexicon_sentiment(text: str) -> float:
    """Return (positive_count - negative_count) / word_count as a simple polarity proxy."""
    words = re.findall(r"[a-zA-Z']+", text.lower())
    if not words:
        return 0.0
    pos = sum(1 for w in words if w in POSITIVE_WORDS)
    neg = sum(1 for w in words if w in NEGATIVE_WORDS)
    return round((pos - neg) / len(words), 4)


def clean_text(text: str) -> str:
    """Lowercase and normalize whitespace. Punctuation is KEPT because '!' and '?'
    density are meaningful urgency/sentiment signals captured as separate features
    below, and TF-IDF with a reasonable tokenizer handles punctuation fine."""
    text = text.strip()
    text = re.sub(r"\s+", " ", text)
    return text


def add_auxiliary_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["clean_text"] = df["text"].apply(clean_text)
    df["char_length"] = df["clean_text"].str.len()
    df["word_count"] = df["clean_text"].str.split().apply(len)
    df["exclamation_count"] = df["clean_text"].str.count(r"!")
    df["question_count"] = df["clean_text"].str.count(r"\?")
    df["has_error_code"] = df["clean_text"].str.contains(r"ERR_[A-Z0-9_]+", regex=True).astype(int)
    df["has_order_number"] = df["clean_text"].str.contains(r"#\d{6}", regex=True).astype(int)
    df["all_caps_word_count"] = df["clean_text"].apply(
        lambda t: sum(1 for w in t.split() if w.isupper() and len(w) > 2)
    )
    df["lexicon_sentiment"] = df["clean_text"].apply(_lexicon_sentiment)
    return df


def build_feature_frame(raw_path: str) -> pd.DataFrame:
    df = pd.read_csv(raw_path)
    logger.info("Loaded raw data: %d rows", len(df))
    df = add_auxiliary_features(df)
    logger.info("Added %d auxiliary numeric features", len(AUX_NUMERIC_FEATURES))
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Build model-ready ticket features")
    parser.add_argument("--input", type=str, default="data/raw/tickets.csv")
    parser.add_argument("--output", type=str, default="data/processed/features.parquet")
    args = parser.parse_args()

    df = build_feature_frame(args.input)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(output_path, index=False)
    logger.info(
        "Saved feature frame to %s (%d rows, %d cols)",
        output_path,
        len(df),
        df.shape[1],
    )


if __name__ == "__main__":
    main()
