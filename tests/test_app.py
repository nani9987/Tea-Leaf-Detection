from __future__ import annotations

from io import BytesIO

from PIL import Image

from app import create_app
from model_service import ModelUnavailable


class FakePredictor:
    def status(self):
        return {"status": "ready", "message": "Model files are configured."}

    def predict(self, image):
        return {
            "prediction": "healthy",
            "confidence": 91.25,
            "probabilities": [
                {"label": "healthy", "confidence": 91.25},
                {"label": "diseased", "confidence": 8.75},
            ],
        }


class UnavailablePredictor(FakePredictor):
    def predict(self, image):
        raise ModelUnavailable("Model is not configured.")


def image_payload():
    buffer = BytesIO()
    Image.new("RGB", (32, 32), "green").save(buffer, format="PNG")
    buffer.seek(0)
    return buffer


def make_client(predictor=None):
    app = create_app({"TESTING": True, "MODEL_SERVICE": predictor or FakePredictor()})
    return app.test_client()


def test_index_serves_the_frontend():
    response = make_client().get("/")
    assert response.status_code == 200
    assert b"Tea Leaf Lens" in response.data


def test_health_reports_service_status():
    response = make_client().get("/api/health")
    assert response.status_code == 200
    assert response.json["status"] == "ready"


def test_prediction_accepts_a_valid_image():
    response = make_client().post(
        "/api/predict",
        data={"image": (image_payload(), "leaf.png")},
        content_type="multipart/form-data",
    )
    assert response.status_code == 200
    assert response.json["prediction"] == "healthy"


def test_prediction_rejects_missing_or_invalid_uploads():
    client = make_client()
    assert client.post("/api/predict").status_code == 400
    response = client.post(
        "/api/predict",
        data={"image": (BytesIO(b"not an image"), "leaf.png")},
        content_type="multipart/form-data",
    )
    assert response.status_code == 400


def test_prediction_reports_missing_model_without_crashing():
    response = make_client(UnavailablePredictor()).post(
        "/api/predict",
        data={"image": (image_payload(), "leaf.png")},
        content_type="multipart/form-data",
    )
    assert response.status_code == 503
    assert response.json["error"] == "Model is not configured."


def test_default_service_reports_missing_model_without_crashing():
    client = create_app({"TESTING": True}).test_client()
    response = client.post(
        "/api/predict",
        data={"image": (image_payload(), "leaf.png")},
        content_type="multipart/form-data",
    )
    assert response.status_code == 503
    assert "Model is not configured" in response.json["error"]
