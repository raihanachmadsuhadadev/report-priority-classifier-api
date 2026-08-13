"""Train, evaluate, persist, and roundtrip-check the classification pipeline."""

import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_PATH = PROJECT_ROOT / "data" / "reports.csv"
ARTIFACTS_PATH = PROJECT_ROOT / "artifacts"
MODEL_PATH = ARTIFACTS_PATH / "report_priority_pipeline.joblib"
METRICS_PATH = ARTIFACTS_PATH / "metrics.json"
EXPECTED_COLUMNS = ["report_text", "priority"]
EXPECTED_LABELS = ["low", "medium", "high"]


def load_and_validate_dataset(path=DATA_PATH):
    dataframe = pd.read_csv(path)
    if list(dataframe.columns) != EXPECTED_COLUMNS:
        raise ValueError(f"Dataset columns must be exactly: {', '.join(EXPECTED_COLUMNS)}")
    if dataframe.isna().any().any() or dataframe["report_text"].str.strip().eq("").any():
        raise ValueError("Dataset must not contain missing or empty values.")
    invalid = sorted(set(dataframe["priority"]) - set(EXPECTED_LABELS))
    if invalid:
        raise ValueError(f"Dataset contains invalid priority labels: {', '.join(invalid)}")
    if dataframe.duplicated().any():
        raise ValueError("Dataset must not contain exact duplicate rows.")
    return dataframe


def build_pipeline():
    return Pipeline(
        [
            ("tfidf", TfidfVectorizer(lowercase=True, ngram_range=(1, 2), min_df=1)),
            ("classifier", LogisticRegression(max_iter=1000, random_state=42)),
        ]
    )


def calculate_metrics(actual, predicted):
    return {
        "accuracy": float(accuracy_score(actual, predicted)),
        "precision_weighted": float(
            precision_score(actual, predicted, average="weighted", zero_division=0)
        ),
        "recall_weighted": float(
            recall_score(actual, predicted, average="weighted", zero_division=0)
        ),
        "f1_weighted": float(
            f1_score(actual, predicted, average="weighted", zero_division=0)
        ),
    }


def main():
    print("=" * 40)
    print("REPORT PRIORITY CLASSIFIER TRAINING")
    print("=" * 40)
    dataframe = load_and_validate_dataset()
    counts = dataframe["priority"].value_counts()
    print("\n[1] Loading Dataset")
    print(f"Rows        : {len(dataframe)}")
    print(f"Classes     : {dataframe['priority'].nunique()}")
    print("\nClass Distribution:")
    for label in EXPECTED_LABELS:
        print(f"{label:<10}: {counts[label]}")

    X_train, X_test, y_train, y_test = train_test_split(
        dataframe["report_text"], dataframe["priority"],
        test_size=0.2, random_state=42, stratify=dataframe["priority"]
    )
    print("\n[2] Splitting Dataset")
    print(f"Training samples : {len(X_train)}")
    print(f"Testing samples  : {len(X_test)}")

    print("\n[3] Training Model")
    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)
    print("Pipeline : TF-IDF -> Logistic Regression")
    print("Training completed.")

    metrics = calculate_metrics(y_test, pipeline.predict(X_test))
    print("\n[4] Model Evaluation")
    print(f"Accuracy           : {metrics['accuracy']:.4f}")
    print(f"Precision Weighted : {metrics['precision_weighted']:.4f}")
    print(f"Recall Weighted    : {metrics['recall_weighted']:.4f}")
    print(f"F1 Weighted        : {metrics['f1_weighted']:.4f}")

    ARTIFACTS_PATH.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, MODEL_PATH)
    payload = {
        **{key: round(value, 6) for key, value in metrics.items()},
        "training_samples": len(X_train), "testing_samples": len(X_test),
        "labels": EXPECTED_LABELS,
    }
    METRICS_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    loaded = joblib.load(MODEL_PATH)
    sample = ["Kabel listrik terputus dan menjuntai di jalan."]
    loaded.predict(sample)
    loaded.predict_proba(sample)
    print("\n[5] Saving Artifacts")
    print("Saved: artifacts/report_priority_pipeline.joblib")
    print("Saved: artifacts/metrics.json")
    print("Artifact reload and inference verified.")
    print("\nTraining completed successfully.")


if __name__ == "__main__":
    main()
