import joblib
import pandas as pd

from train import DATA_PATH, EXPECTED_COLUMNS, EXPECTED_LABELS, build_pipeline


def dataset():
    return pd.read_csv(DATA_PATH)


def test_dataset_schema_and_size():
    data = dataset()
    assert list(data.columns) == EXPECTED_COLUMNS
    assert len(data) == 180


def test_dataset_has_no_missing_or_empty_values():
    data = dataset()
    assert not data.isna().any().any()
    assert not data["report_text"].str.strip().eq("").any()


def test_dataset_labels_are_exact_and_balanced():
    counts = dataset()["priority"].value_counts().to_dict()
    assert set(counts) == set(EXPECTED_LABELS)
    assert counts == {"low": 60, "medium": 60, "high": 60}


def test_dataset_has_no_exact_duplicates():
    assert not dataset().duplicated().any()


def test_pipeline_fits_predicts_and_provides_probabilities():
    data = dataset().iloc[:30].copy()
    samples = pd.concat(
        [dataset().query("priority == @label").head(10) for label in EXPECTED_LABELS]
    )
    pipeline = build_pipeline().fit(samples["report_text"], samples["priority"])
    assert pipeline.predict(samples["report_text"].head(3)).shape == (3,)
    probabilities = pipeline.predict_proba(samples["report_text"].head(3))
    assert probabilities.shape == (3, 3)


def test_saved_test_artifact_roundtrip(test_model_path):
    loaded = joblib.load(test_model_path)
    text = ["Kabel menjuntai menutup akses jalan"]
    assert len(loaded.predict(text)) == 1
    assert loaded.predict_proba(text).shape == (1, 3)
