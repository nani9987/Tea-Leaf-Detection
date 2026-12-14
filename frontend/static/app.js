const form = document.querySelector("#prediction-form");
const input = document.querySelector("#image-input");
const preview = document.querySelector("#preview");
const errorMessage = document.querySelector("#form-error");
const button = document.querySelector("#predict-button");
const modelStatus = document.querySelector("#model-status");
const emptyState = document.querySelector("#empty-state");
const predictionOutput = document.querySelector("#prediction-output");
const predictionName = document.querySelector("#prediction-name");
const predictionConfidence = document.querySelector("#prediction-confidence");
const probabilities = document.querySelector("#probabilities");

function showError(message) {
  errorMessage.textContent = message;
  errorMessage.hidden = false;
}

function clearError() {
  errorMessage.hidden = true;
  errorMessage.textContent = "";
}

function setBusy(isBusy) {
  button.disabled = isBusy;
  input.disabled = isBusy;
  button.textContent = isBusy ? "Analyzing…" : "Analyze leaf →";
}

function showPreview(file) {
  if (preview.src) URL.revokeObjectURL(preview.src);
  if (!file) {
    preview.hidden = true;
    preview.removeAttribute("src");
    return;
  }
  preview.src = URL.createObjectURL(file);
  preview.hidden = false;
}

function renderPrediction(result) {
  predictionName.textContent = result.prediction;
  predictionConfidence.textContent = `${result.confidence.toFixed(2)}% confidence`;
  probabilities.replaceChildren(
    ...result.probabilities.map((item) => {
      const row = document.createElement("div");
      row.className = "probability-row";
      const label = document.createElement("span");
      label.textContent = item.label;
      const track = document.createElement("div");
      track.className = "probability-track";
      const fill = document.createElement("span");
      fill.style.width = `${item.confidence}%`;
      track.append(fill);
      const value = document.createElement("strong");
      value.textContent = `${item.confidence.toFixed(2)}%`;
      row.append(label, track, value);
      return row;
    }),
  );
  emptyState.hidden = true;
  predictionOutput.hidden = false;
}

async function loadHealth() {
  try {
    const response = await fetch("/api/health");
    const status = await response.json();
    modelStatus.textContent = status.message;
    modelStatus.dataset.state = status.status;
  } catch {
    modelStatus.textContent = "The service is unavailable. Refresh the page and try again.";
    modelStatus.dataset.state = "error";
  }
}

input.addEventListener("change", () => {
  clearError();
  predictionOutput.hidden = true;
  emptyState.hidden = false;
  const file = input.files[0];
  if (file && (file.size > 10 * 1024 * 1024 || !/^image\/(jpeg|png)$/.test(file.type))) {
    input.value = "";
    showPreview(null);
    showError("Select a JPEG or PNG up to 10 MiB.");
    return;
  }
  showPreview(file);
});

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  clearError();

  const file = input.files[0];
  if (!file) {
    showError("Choose a JPEG or PNG image before submitting.");
    return;
  }
  if (!/image\/(jpeg|png)/.test(file.type)) {
    showError("Only JPEG and PNG images are supported.");
    return;
  }

  const body = new FormData(form);
  setBusy(true);
  try {
    const response = await fetch("/api/predict", {
      method: "POST",
      body,
    });
    if (!response.headers.get("content-type")?.includes("application/json")) {
      throw new Error("The server returned an unexpected response.");
    }
    const result = await response.json();
    if (!response.ok) {
      throw new Error(result.error || "Prediction could not be completed.");
    }
    renderPrediction(result);
  } catch (error) {
    showError(error.message || "Prediction could not be completed.");
  } finally {
    setBusy(false);
  }
});

loadHealth();
