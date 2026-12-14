# Tea Leaf Detection

A Flask web app classifies a JPEG or PNG using a locally supplied Keras classifier. The repository includes training code and the upload interface. It does not include training images, trained weights or verified disease accuracy.

| Component | Contents |
| --- | --- |
| frontend/ | Jinja template, CSS and browser JavaScript |
| backend/ | Flask routes, inference service, models/ and tests/ |
| machine_learning/ | Three notebooks, shared training pipeline and legacy label exporter |
| configuration/ | Dependency manifests, pytest settings and Dockerfile |

Run all commands from the repository root. Use Python 3.11. The root ignore files apply to Git and the Docker build context.

## Start locally on Windows

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r configuration/requirements.txt
python -m backend.app
```

Open http://localhost:7860. Set PORT to change the development port. The page opens without weights. Valid prediction requests return 503 until the model and its matching label list are installed. Restart after replacing either file because the service caches loaded models.

## Supply a trained classifier

Place tea_leaf_disease_model.keras and class_names.json together in backend/models/ or set TEA_LEAF_MODEL_PATH and TEA_LEAF_CLASS_NAMES_PATH to the two file paths. Only load trusted models. Input is a batch of 128 × 128 RGB images scaled to [0, 1]. Output must be one softmax score per label in training order. The labels file is a JSON array of unique nonempty strings. An incorrect order silently assigns scores to the wrong diseases.

For older flow_from_directory models only, use `python machine_learning/export_class_names.py "D:\\tea-data"` if the original alphabetical class directories are unchanged. Prefer the original training mapping. A model saved with a different Keras version may require re-export in the pinned environment.

## Train and evaluate

Use one subdirectory per class, at least two classes and five JPEG or PNG files per class. Remove duplicates and near-duplicates first. The seeded split holds out approximately 15% per class for validation and another 15% for testing. Images of the same plant can cross partitions. Use a plant-level split before drawing conclusions about unseen plants.

```powershell
python -m pip install -r configuration/requirements-training.txt
python machine_learning/train.py MobileNetV2 "D:\tea-data"
```

Choose MobileNetV2, ResNet50 or VGG16. The first run downloads ImageNet weights. Alternatively open the corresponding notebook in an existing Jupyter environment using the same Python dependencies and set TEA_LEAF_DATASET. Each notebook runs the shared trainer and plots both phases and the held-out confusion matrix. Augmentation runs only during fitting. Backbone preprocessing is built into the model. A frozen stage precedes fine-tuning of the last tenth of the backbone. The best validation-loss checkpoint across both phases is reloaded for evaluation.

Each run replaces that architecture's previous export. Back up any existing deployment before copying the new pair. For MobileNetV2 on Windows run

```powershell
Copy-Item machine_learning/artifacts/MobileNetV2/tea_leaf_disease_model.keras backend/models/
Copy-Item machine_learning/artifacts/MobileNetV2/class_names.json backend/models/
```

Earlier notebook outputs measured augmented validation images. Report new test metrics only after running evaluation on the intended dataset.

## API and tests

- GET / serves the upload form.
- GET /api/health loads and checks the assets. Inspect the JSON status for ready, model_not_configured or model_error. The first call can take longer while TensorFlow starts.
- POST /api/predict expects multipart field image, JPEG or PNG up to 10 MiB and 20 megapixels. Returns prediction, confidence in percent and ranked probabilities. Errors use JSON with HTTP 400, 413, 503 or 500.

```powershell
python -m pip install -r configuration/requirements-dev.txt
python -m pytest -q -c configuration/pyproject.toml backend/tests
node --check frontend/static/app.js
```

Node is only needed for the JavaScript check. Tests use temporary assets including a small TensorFlow classifier.

## Linux container

```powershell
docker build -f configuration/Dockerfile -t tea-leaf .
docker run --rm -p 127.0.0.1:7860:7860 -v "${PWD}/backend/models:/app/backend/models:ro" tea-leaf
```

The container uses Gunicorn. Model assets are mounted at runtime. There is no built-in authentication. Keep the service private unless access controls are provided separately.

## License

MIT. See [LICENSE](LICENSE).
