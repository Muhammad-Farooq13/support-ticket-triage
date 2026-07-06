"""
Train and evaluate ticket classification models: category and urgency.

Handles:
  - Group-aware train/test split using GroupShuffleSplit keyed on exact ticket
    text. This matters because the synthetic generator produces some exact
    duplicate texts (documented in the EDA report); without grouping, the
    same exact text could land in both train and test, letting the model
    "memorize" it rather than generalize -- an easy way to overstate accuracy.
  - TF-IDF vectorization fit on the TRAIN split only (vocabulary leakage from
    test-set text into the vectorizer is a leakage bug in its own right).
  - Two models compared per task: Logistic Regression vs. Linear SVM (both
    fast, strong baselines for TF-IDF text classification, and give
    interpretable per-class coefficients).
  - Metrics: macro F1 (treats all classes equally, appropriate for the
    moderate class imbalance here) plus accuracy and per-class report.
  - MLflow experiment tracking.

Usage:
    python -m src.models.train --features data/processed/features.parquet
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import joblib
import mlflow
import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from src.features.build_features import AUX_NUMERIC_FEATURES

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-8s | %(message)s")
logger = logging.getLogger(__name__)

ARTIFACT_DIR = Path("models_store")


def group_aware_split(df: pd.DataFrame, test_size: float = 0.2, random_state: int = 42):
    """Split so that exact-duplicate ticket texts always land in the same split."""
    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    train_idx, test_idx = next(splitter.split(df, groups=df["clean_text"]))
    train_df = df.iloc[train_idx].reset_index(drop=True)
    test_df = df.iloc[test_idx].reset_index(drop=True)

    overlap = set(train_df["clean_text"]) & set(test_df["clean_text"])
    if overlap:
        raise RuntimeError(f"Leakage bug: {len(overlap)} texts appear in both splits")

    logger.info(
        "Group-aware split -> train=%d rows, test=%d rows, verified zero text overlap",
        len(train_df),
        len(test_df),
    )
    return train_df, test_df


def build_design_matrix(
    vectorizer: TfidfVectorizer, scaler: StandardScaler, df: pd.DataFrame, fit: bool
):
    if fit:
        text_features = vectorizer.fit_transform(df["clean_text"])
        aux_features = scaler.fit_transform(df[AUX_NUMERIC_FEATURES])
    else:
        text_features = vectorizer.transform(df["clean_text"])
        aux_features = scaler.transform(df[AUX_NUMERIC_FEATURES])
    return hstack([text_features, aux_features]).tocsr()


def majority_class_baseline(y_train: np.ndarray, y_test: np.ndarray) -> dict:
    """Predict the most frequent training-set class for every test row.

    Reporting model accuracy without this comparison is misleading, especially
    for urgency where the majority class ("high" at ~33%) already sets a
    non-trivial floor.
    """
    majority_class = pd.Series(y_train).mode().iloc[0]
    y_pred = np.full_like(y_test, majority_class)
    return {
        "majority_class": str(majority_class),
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "macro_f1": round(float(f1_score(y_test, y_pred, average="macro", zero_division=0)), 4),
    }


def train_and_compare(X_train, y_train, X_test, y_test, task_name: str) -> dict:
    models = {
        "logistic_regression": LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=42
        ),
        "linear_svm": LinearSVC(class_weight="balanced", random_state=42, max_iter=5000),
    }
    results = {}
    best_name, best_f1, best_model = None, -1.0, None

    for name, model in models.items():
        with mlflow.start_run(run_name=f"{task_name}_{name}"):
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            acc = accuracy_score(y_test, y_pred)
            macro_f1 = f1_score(y_test, y_pred, average="macro")
            report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)

            mlflow.log_params({"task": task_name, "model": name})
            mlflow.log_metrics({"accuracy": acc, "macro_f1": macro_f1})
            mlflow.sklearn.log_model(model, f"{task_name}_{name}")

            results[name] = {"accuracy": round(acc, 4), "macro_f1": round(macro_f1, 4)}
            logger.info("[%s] %s -> accuracy=%.4f macro_f1=%.4f", task_name, name, acc, macro_f1)

            if macro_f1 > best_f1:
                best_f1 = macro_f1
                best_name = name
                best_model = model
                best_report = report

    baseline = majority_class_baseline(y_train, y_test)
    logger.info(
        "[%s] Majority-class baseline (%s) -> accuracy=%.4f macro_f1=%.4f",
        task_name,
        baseline["majority_class"],
        baseline["accuracy"],
        baseline["macro_f1"],
    )
    logger.info("[%s] Best model: %s (macro_f1=%.4f)", task_name, best_name, best_f1)
    return {
        "best_model_name": best_name,
        "best_model": best_model,
        "results": results,
        "baseline": baseline,
        "classification_report": best_report,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train support ticket classification models")
    parser.add_argument("--features", type=str, default="data/processed/features.parquet")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--mlflow-tracking-uri", type=str, default="sqlite:///mlruns.db")
    parser.add_argument("--experiment-name", type=str, default="support-ticket-triage")
    args = parser.parse_args()

    mlflow.set_tracking_uri(args.mlflow_tracking_uri)
    mlflow.set_experiment(args.experiment_name)

    df = pd.read_parquet(args.features)
    train_df, test_df = group_aware_split(df, test_size=args.test_size)

    vectorizer = TfidfVectorizer(max_features=3000, ngram_range=(1, 2), min_df=2)
    scaler = StandardScaler()

    X_train = build_design_matrix(vectorizer, scaler, train_df, fit=True)
    X_test = build_design_matrix(vectorizer, scaler, test_df, fit=False)

    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    metadata = {"tasks": {}}

    for task, target_col in [("category", "category"), ("urgency", "urgency")]:
        y_train = train_df[target_col].values
        y_test = test_df[target_col].values

        outcome = train_and_compare(X_train, y_train, X_test, y_test, task_name=task)
        joblib.dump(outcome["best_model"], ARTIFACT_DIR / f"{task}_model.joblib")
        metadata["tasks"][task] = {
            "best_model_name": outcome["best_model_name"],
            "results": outcome["results"],
            "baseline": outcome["baseline"],
            "classification_report": outcome["classification_report"],
        }

    joblib.dump(vectorizer, ARTIFACT_DIR / "tfidf_vectorizer.joblib")
    joblib.dump(scaler, ARTIFACT_DIR / "aux_scaler.joblib")
    metadata["aux_features"] = AUX_NUMERIC_FEATURES
    with open(ARTIFACT_DIR / "model_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    logger.info("Saved model artifacts to %s", ARTIFACT_DIR)
    print(
        json.dumps(
            {task: metadata["tasks"][task]["results"] for task in metadata["tasks"]},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
