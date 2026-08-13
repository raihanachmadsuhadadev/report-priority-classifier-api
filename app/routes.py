"""The two REST endpoints exposed by the Mini Project."""

from flask import Blueprint, current_app, jsonify, request

api = Blueprint("api", __name__, url_prefix="/api")


@api.get("/health")
def health():
    return jsonify(
        {
            "status": "ok",
            "service": "Report Priority Classifier API",
            "model_loaded": True,
        }
    )


@api.post("/predict")
def predict_report():
    if not request.is_json:
        return jsonify(error="Invalid JSON request."), 400
    try:
        payload = request.get_json()
    except Exception:
        return jsonify(error="Invalid JSON request."), 400
    if not isinstance(payload, dict):
        return jsonify(error="Invalid JSON request."), 400

    unknown_fields = sorted(set(payload) - {"report_text"})
    if unknown_fields:
        return jsonify(error=f"Unknown fields: {', '.join(unknown_fields)}."), 422
    if "report_text" not in payload:
        return jsonify(error="report_text is required."), 422
    report_text = payload["report_text"]
    if not isinstance(report_text, str):
        return jsonify(error="report_text must be a string."), 422
    report_text = report_text.strip()
    if not report_text:
        return jsonify(error="report_text must not be empty."), 422
    if len(report_text) > 1000:
        return jsonify(error="report_text must be 1000 characters or fewer."), 422

    result = current_app.extensions["report_classifier"].predict(report_text)
    return jsonify(
        {
            "priority": result["priority"],
            "confidence": round(result["confidence"], 4),
            "message": "Report classified successfully.",
        }
    )
