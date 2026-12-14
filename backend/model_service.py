"""Lazy loading and inference helpers for the exported Keras model."""

from __future__ import annotations

import json
import logging
from threading import Lock
from pathlib import Path

import numpy as np
from PIL import Image


class ModelUnavailable(RuntimeError):
    """Raised when inference assets or TensorFlow are not available."""


class TeaLeafPredictor:
    """Serve a softmax model trained at 128×128 pixels."""

    def __init__(self, model_path: Path, class_names_path: Path):
        self.model_path = Path(model_path)
        self.class_names_path = Path(class_names_path)
        self._lock = Lock()
        self._model = None
        self._class_names: list[str] | None = None

    def status(self) -> dict:
        missing = [
            str(path.name)
            for path in (self.model_path, self.class_names_path)
            if not path.is_file()
        ]
        if missing:
            return {
                "status": "model_not_configured",
                "message": "Add the trained model and class_names.json before running inference.",
                "missing": missing,
            }
        try:
            self._load()
        except ModelUnavailable as error:
            return {"status": "model_error", "message": str(error)}
        return {"status": "ready", "message": "Model loaded and ready."}

    def _load(self) -> None:
        with self._lock:
            self._load_once()

    def _load_once(self) -> None:
        if self._model is not None and self._class_names is not None:
            return
        if not self.model_path.is_file() or not self.class_names_path.is_file():
            raise ModelUnavailable(
                "Model is not configured. Add the trained model and class_names.json."
            )

        try:
            with self.class_names_path.open(encoding="utf-8") as labels_file:
                class_names = json.load(labels_file)
            if not isinstance(class_names, list) or not class_names or not all(
                isinstance(label, str) and label.strip() for label in class_names
            ) or len(set(class_names)) != len(class_names):
                raise ValueError("class_names.json must contain a non-empty list of labels.")

            import tensorflow as tf

            model = tf.keras.models.load_model(self.model_path, compile=False)
            if model.input_shape != (None, 128, 128, 3) or model.output_shape != (None, len(class_names)):
                raise ValueError("Unexpected model input or output shape")
            self._model = model
            self._class_names = class_names
        except Exception as error:
            logging.getLogger(__name__).exception("Model loading failed")
            raise ModelUnavailable("Cannot load model. Check model format and labels.") from error

    def predict(self, image: Image.Image) -> dict:
        self._load()
        assert self._model is not None
        assert self._class_names is not None

        resized = image.resize((128, 128), Image.Resampling.LANCZOS)
        batch = np.expand_dims(np.asarray(resized, dtype=np.float32) / 255.0, axis=0)
        values = np.asarray(self._model.predict(batch, verbose=0), dtype=np.float32)
        if values.ndim != 2 or values.shape[0] != 1 or values.shape[1] != len(self._class_names):
            raise ModelUnavailable("Model output does not match the labels in class_names.json.")

        probabilities = values[0]
        total = float(probabilities.sum())
        if not np.isfinite(total) or total <= 0 or np.any(probabilities < 0):
            raise ModelUnavailable("Model returned invalid prediction values.")
        probabilities = probabilities / total

        best_index = int(np.argmax(probabilities))
        ranked = sorted(
            (
                {"label": label, "confidence": round(float(probability) * 100, 2)}
                for label, probability in zip(self._class_names, probabilities)
            ),
            key=lambda item: item["confidence"],
            reverse=True,
        )
        return {
            "prediction": self._class_names[best_index],
            "confidence": round(float(probabilities[best_index]) * 100, 2),
            "probabilities": ranked,
        }
