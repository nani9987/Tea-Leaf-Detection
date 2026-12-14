from __future__ import annotations

from io import BytesIO

from PIL import Image

from backend.app import create_app
from backend.model_service import ModelUnavailable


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


def test_default_service_reports_missing_model_without_crashing(tmp_path):
    client = create_app({"TESTING": True, "MODEL_PATH": tmp_path / "missing.keras",
                         "CLASS_NAMES_PATH": tmp_path / "missing.json"}).test_client()
    response = client.post(
        "/api/predict",
        data={"image": (image_payload(), "leaf.png")},
        content_type="multipart/form-data",
    )
    assert response.status_code == 503
    assert "Model is not configured" in response.json["error"]

def test_bad_assets(tmp_path):
    model = tmp_path / "bad.keras"
    labels = tmp_path / "labels.json"
    model.touch()
    client = create_app({"TESTING": True, "MODEL_PATH": model, "CLASS_NAMES_PATH": labels}).test_client()
    for invalid in ("[]", '[" "]', '["a","a"]', "bad json"):
        labels.write_text(invalid)
        assert client.get("/api/health").json["status"] == "model_error"


def test_upload_limits():
    client = make_client()
    for size, code in [(10 * 1024**2 + 1, 400), (11 * 1024**2 + 1, 413)]:
        result = client.post("/api/predict", data={"image": (BytesIO(b"x" * size), "leaf.png")})
        assert result.status_code == code


def test_internal_error_is_json():
    class Broken(FakePredictor):
        def predict(self, image):
            raise RuntimeError("private detail")
    response = make_client(Broken()).post("/api/predict", data={"image": (image_payload(), "leaf.png")})
    assert response.status_code == 500 and response.is_json
    assert b"private detail" not in response.data


def test_keras_round_trip(tmp_path):
    import tensorflow as tf
    model = tf.keras.Sequential([
        tf.keras.layers.Input((128, 128, 3)),
        tf.keras.layers.GlobalAveragePooling2D(),
        tf.keras.layers.Dense(2, activation="softmax"),
    ])
    path = tmp_path / "model.keras"
    labels = tmp_path / "labels.json"
    model.save(path)
    labels.write_text('["a","b"]')
    client = create_app({"TESTING": True, "MODEL_PATH": path, "CLASS_NAMES_PATH": labels}).test_client()
    assert client.get("/api/health").json["status"] == "ready"
    response = client.post("/api/predict", data={"image": (image_payload(), "leaf.png")})
    assert response.status_code == 200
    assert len(response.json["probabilities"]) == 2
    labels.write_text('["a"]')
    other = create_app({"TESTING": True, "MODEL_PATH": path, "CLASS_NAMES_PATH": labels})
    assert other.test_client().get("/api/health").json["status"] == "model_error"
