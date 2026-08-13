import pytest


def test_health_response(client):
    response = client.get("/api/health")
    assert response.status_code == 200
    assert response.get_json() == {
        "status": "ok", "service": "Report Priority Classifier API", "model_loaded": True
    }


def test_valid_prediction(client):
    response = client.post("/api/predict", json={"report_text": "Kabel listrik putus menjuntai di jalan."})
    body = response.get_json()
    assert response.status_code == 200
    assert body["priority"] in {"low", "medium", "high"}
    assert isinstance(body["confidence"], float)
    assert 0 <= body["confidence"] <= 1
    assert body["message"] == "Report classified successfully."


@pytest.mark.parametrize("kwargs", [{}, {"data": "[", "content_type": "application/json"}, {"json": []}])
def test_invalid_json_requests(client, kwargs):
    response = client.post("/api/predict", **kwargs)
    assert response.status_code == 400
    assert response.get_json() == {"error": "Invalid JSON request."}


def test_missing_report_text(client):
    response = client.post("/api/predict", json={})
    assert response.status_code == 422
    assert response.get_json() == {"error": "report_text is required."}


@pytest.mark.parametrize("value", ["", "   "])
def test_empty_report_text(client, value):
    response = client.post("/api/predict", json={"report_text": value})
    assert response.status_code == 422
    assert response.get_json() == {"error": "report_text must not be empty."}


def test_non_string_report_text(client):
    response = client.post("/api/predict", json={"report_text": 123})
    assert response.status_code == 422
    assert response.get_json() == {"error": "report_text must be a string."}


def test_report_text_too_long(client):
    response = client.post("/api/predict", json={"report_text": "a" * 1001})
    assert response.status_code == 422
    assert response.get_json() == {"error": "report_text must be 1000 characters or fewer."}


def test_unknown_fields_are_sorted(client):
    response = client.post("/api/predict", json={"report_text": "teks", "zeta": 1, "alpha": 2})
    assert response.status_code == 422
    assert response.get_json() == {"error": "Unknown fields: alpha, zeta."}


def test_unknown_route_is_json(client):
    response = client.get("/api/unknown")
    assert response.status_code == 404
    assert response.get_json() == {"error": "Resource not found."}


def test_wrong_method_is_json(client):
    response = client.get("/api/predict")
    assert response.status_code == 405
    assert response.get_json() == {"error": "Method not allowed."}
