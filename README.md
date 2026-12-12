# Tea Leaf Detection

Tea Leaf Detection combines the original TensorFlow training notebooks with a production-ready Flask frontend and inference API. Upload a JPEG or PNG to the web interface and the backend runs the exported Keras model at the same 128 × 128 resolution used during training.

## Run the web application

```bash
python -m venv .venv
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python app.py
```

Open `http://localhost:7860`.

### Add a trained model

The repository intentionally does not version trained models or datasets. Export one of the notebook models to `models/tea_leaf_disease_model.keras`, then generate the class order used during training:

```bash
python scripts/export_class_names.py "path/to/tea-leaf-dataset"
```

The dataset must have one directory per class. The script writes `models/class_names.json` in the alphabetical order used by `flow_from_directory`. Until both model files are present, the frontend starts normally and explains that inference is not configured; calls to `/api/predict` return a clear `503` response instead of crashing.

To use different asset paths, set `TEA_LEAF_MODEL_PATH` and `TEA_LEAF_CLASS_NAMES_PATH` before starting the service.

## Frontend and API flow

1. `templates/index.html` and `static/` render the upload interface.
2. The browser sends the selected image as `multipart/form-data` to `POST /api/predict`.
3. `app.py` limits the request to 10 MB and 20 megapixels, verifies JPEG/PNG content with Pillow, and keeps the decoded image in memory only.
4. `model_service.py` resizes it to 128 × 128, normalizes pixels to `[0, 1]`, and calls the Keras model.
5. The API returns the predicted class, confidence, and a ranked class list for the frontend to display.

`GET /api/health` reports whether the expected model assets are configured.

## Testing

```bash
pip install -r requirements-dev.txt
pytest -q
node --check static/app.js
```

The tests use a fake predictor, so they verify the frontend/API contract without requiring TensorFlow, a trained model, or a dataset.

## Container

```bash
docker build -t tea-leaf-detection .
docker run --rm -p 7860:7860 -v "${PWD}/models:/app/models" tea-leaf-detection
```

## Authentication and data access

The web app has no user accounts, sessions, API keys, bearer tokens, or external API calls. Its inference endpoint is intentionally public; place it behind an identity-aware reverse proxy if your deployment must be private.

The original notebooks are intended for Google Colab and begin by mounting Drive with `drive.mount("/content/drive")`. Colab performs the operator's Google sign-in and consent flow. The notebooks do not read, print, persist, or commit OAuth access or refresh tokens. TensorFlow may download public pretrained weights on first use without a repository credential.

## Notebook flow

1. The operator signs in to Google Colab and authorizes Drive mounting when prompted.
2. The notebook reads its training data from the mounted Drive path.
3. TensorFlow trains or evaluates the selected model locally in the Colab runtime and writes outputs back to the mounted Drive when configured.

---

---

## 📈 Results

| Metric | Training | Validation |
|---------|-----------|-------------|
| **Accuracy** | ~70% | ~65% |
| **Loss Trend** | Decreasing | Stable and slightly lower than training loss |

**Observation:**  
The model shows **steady convergence** with balanced training and validation performance, indicating **no major overfitting** and strong generalization.


---

## 🧪 How It Works

1. **Dataset Preparation:**  
   - Images are preprocessed (resize, normalize, augment).  
   - Divided into training and validation sets.

2. **Model Training:**  
   - Fine-tuning ResNet50 on the tea leaf dataset.  
   - Early stopping and learning rate reduction to optimize training.

3. **Evaluation:**  
   - Accuracy and loss metrics plotted per epoch.  
   - Confusion matrix (optional) for class-wise performance.

4. **Extension (Optional):**  
   - Integrate yield estimation using regression on features like leaf area, color, and disease severity.  

---

## 🧰 Technologies Used

- **Python 3.x**  
- **TensorFlow / Keras**  
- **NumPy, Pandas, Matplotlib, Seaborn**  
- **OpenCV** for image preprocessing  
- **Google Colab / Jupyter Notebook**

---

## 📊 Future Enhancements

- Add **YOLO or Faster R-CNN** for real-time detection.  
- Integrate **IoT sensor data** for yield prediction.  
- Deploy as a **web dashboard** for farmers (Streamlit / Flask).  

---

## 🌾 Real-World Impact

This model supports **precision agriculture** by providing:
- Early disease detection → timely treatment.  
- Yield monitoring → better resource management.  
- Quality control → improved market value.  

---

## 👩‍💻 Author

**Y. Gnaneshwar**  
AI & Deep Learning Enthusiast
📧 *dygnaneshwar@gmail.com*  

---

## 📜 License

This project is released under the **MIT License** — free to use and modify with attribution.

---

## ⭐ Acknowledgements

- **ResNet50** model by *Kaiming He et al., 2015*.  
- Dataset references from open agricultural image repositories.  
- TensorFlow & Keras for model training framework.

---

> “Empowering agriculture with intelligence — one leaf at a time.” 🌱
