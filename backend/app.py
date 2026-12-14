"""Flask entry point for the Tea Leaf Detection web application."""

from __future__ import annotations

import os
from io import BytesIO
from pathlib import Path

from flask import Flask, jsonify, render_template, request
from PIL import Image, UnidentifiedImageError
from werkzeug.exceptions import RequestEntityTooLarge

from .model_service import ModelUnavailable, TeaLeafPredictor

BASE_DIR = Path(__file__).resolve().parent
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_IMAGE_PIXELS = 20_000_000
ALLOWED_IMAGE_FORMATS = {"JPEG", "PNG"}


class InvalidImage(ValueError):
    """Raised when an uploaded file is not a supported, safe image."""


def read_uploaded_image(upload) -> Image.Image:
    """Validate and decode an uploaded JPEG or PNG without writing it to disk."""
    if upload is None or not upload.filename:
        raise InvalidImage("Choose a JPEG or PNG image before submitting.")

    payload = upload.read()
    if not payload:
        raise InvalidImage("The uploaded file is empty.")
    if len(payload) > MAX_UPLOAD_BYTES:
        raise InvalidImage("Image must be 10 MiB or smaller.")

    try:
        with Image.open(BytesIO(payload)) as source:
            if source.width * source.height > MAX_IMAGE_PIXELS:
                raise InvalidImage("Image dimensions are too large.")
            if source.format not in ALLOWED_IMAGE_FORMATS:
                raise InvalidImage("Only JPEG and PNG images are supported.")
            source.verify()

        with Image.open(BytesIO(payload)) as source:
            return source.convert("RGB")
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError, SyntaxError) as error:
        raise InvalidImage("The uploaded file is not a valid image.") from error


def create_app(test_config: dict | None = None) -> Flask:
    """Create the application so tests can provide a lightweight predictor."""
    frontend = BASE_DIR.parent / "frontend"
    app = Flask(__name__, template_folder=str(frontend / "templates"),
                static_folder=str(frontend / "static"))
    app.config.from_mapping(
        MAX_CONTENT_LENGTH=MAX_UPLOAD_BYTES + 1024 * 1024,
        MODEL_PATH=Path(os.environ.get("TEA_LEAF_MODEL_PATH", BASE_DIR / "models" / "tea_leaf_disease_model.keras")),
        CLASS_NAMES_PATH=Path(os.environ.get("TEA_LEAF_CLASS_NAMES_PATH", BASE_DIR / "models" / "class_names.json")),
    )
    if test_config:
        app.config.update(test_config)

    predictor = app.config.get("MODEL_SERVICE")
    if predictor is None:
        predictor = TeaLeafPredictor(app.config["MODEL_PATH"], app.config["CLASS_NAMES_PATH"])
    app.extensions["tea_leaf_predictor"] = predictor

    @app.get("/")
    def index():
        return render_template("index.html")

    @app.get("/api/health")
    def health():
        return jsonify(predictor.status())

    @app.post("/api/predict")
    def predict():
        try:
            image = read_uploaded_image(request.files.get("image"))
            return jsonify(predictor.predict(image))
        except InvalidImage as error:
            return jsonify({"error": str(error)}), 400
        except ModelUnavailable as error:
            return jsonify({"error": str(error)}), 503

        except RequestEntityTooLarge:
            raise
        except Exception:
            app.logger.exception("Prediction failed")
            return jsonify(error="Prediction failed. Check server logs."), 500

    @app.errorhandler(RequestEntityTooLarge)
    def handle_oversized_upload(error):
        return jsonify({"error": "Image must be 10 MiB or smaller."}), 413

    return app


app = create_app()


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=int(os.environ.get("PORT", "7860")), debug=False)
