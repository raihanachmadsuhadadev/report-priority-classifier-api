"""Loading and inference for the persisted report-priority pipeline."""

from pathlib import Path

import joblib


class ReportClassifier:
    """Small wrapper around a trusted, locally generated sklearn pipeline."""

    def __init__(self, model_path: Path | str):
        path = Path(model_path)
        if not path.is_file():
            raise RuntimeError(
                "Model artifact not found. Run `python train.py` before starting the API."
            )
        self.pipeline = joblib.load(path)
        if not all(
            hasattr(self.pipeline, capability)
            for capability in ("predict", "predict_proba", "classes_")
        ):
            raise RuntimeError("Model artifact does not support the required operations.")

    def predict(self, report_text: str) -> dict[str, float | str]:
        predicted = str(self.pipeline.predict([report_text])[0])
        probabilities = self.pipeline.predict_proba([report_text])[0]
        classes = list(self.pipeline.classes_)
        confidence = float(probabilities[classes.index(predicted)])
        return {"priority": predicted, "confidence": confidence}
