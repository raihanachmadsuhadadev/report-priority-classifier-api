"""Flask application factory."""

from pathlib import Path

from flask import Flask

from app.classifier import ReportClassifier
from app.errors import register_error_handlers
from app.routes import api

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def create_app(test_config=None):
    app = Flask(__name__)
    app.config.from_mapping(
        MODEL_PATH=PROJECT_ROOT / "artifacts" / "report_priority_pipeline.joblib"
    )
    if test_config:
        app.config.update(test_config)

    app.extensions["report_classifier"] = ReportClassifier(app.config["MODEL_PATH"])
    app.register_blueprint(api)
    register_error_handlers(app)
    return app
