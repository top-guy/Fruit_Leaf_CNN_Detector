/**
 * Main JavaScript – Handles file upload, preview, and prediction API call.
 */

const uploadArea = document.getElementById("upload-area");
const fileInput = document.getElementById("file-input");
const previewArea = document.getElementById("preview-area");
const previewImage = document.getElementById("preview-image");
const changeBtn = document.getElementById("change-btn");
const predictBtn = document.getElementById("predict-btn");
const btnText = predictBtn.querySelector(".btn-text");
const btnLoader = predictBtn.querySelector(".btn-loader");
const resultsDiv = document.getElementById("results");
const resultClass = document.getElementById("result-class");
const resultConfidence = document.getElementById("result-confidence");
const top3List = document.getElementById("top3-list");
const errorMsg = document.getElementById("error-msg");

let selectedFile = null;

// ── Upload Area Click ──────────────────────────────────────────────────────
uploadArea.addEventListener("click", () => fileInput.click());

// ── Drag & Drop ────────────────────────────────────────────────────────────
uploadArea.addEventListener("dragover", (e) => {
    e.preventDefault();
    uploadArea.classList.add("drag-over");
});

uploadArea.addEventListener("dragleave", () => {
    uploadArea.classList.remove("drag-over");
});

uploadArea.addEventListener("drop", (e) => {
    e.preventDefault();
    uploadArea.classList.remove("drag-over");
    const files = e.dataTransfer.files;
    if (files.length > 0) handleFile(files[0]);
});

// ── File Input Change ──────────────────────────────────────────────────────
fileInput.addEventListener("change", (e) => {
    if (e.target.files.length > 0) handleFile(e.target.files[0]);
});

// ── Change Button ──────────────────────────────────────────────────────────
changeBtn.addEventListener("click", resetUI);

// ── Predict Button ─────────────────────────────────────────────────────────
predictBtn.addEventListener("click", predictImage);

// ── Handle selected file ───────────────────────────────────────────────────
function handleFile(file) {
    if (!file.type.startsWith("image/")) {
        showError("Please select an image file.");
        return;
    }

    selectedFile = file;

    const reader = new FileReader();
    reader.onload = (e) => {
        previewImage.src = e.target.result;
        uploadArea.classList.add("hidden");
        previewArea.classList.remove("hidden");
        predictBtn.classList.remove("hidden");
        resultsDiv.classList.add("hidden");
        errorMsg.classList.add("hidden");
    };
    reader.readAsDataURL(file);
}

// ── Send prediction request ────────────────────────────────────────────────
async function predictImage() {
    if (!selectedFile) return;

    // Show loading state
    btnText.classList.add("hidden");
    btnLoader.classList.remove("hidden");
    predictBtn.disabled = true;
    resultsDiv.classList.add("hidden");
    errorMsg.classList.add("hidden");

    const formData = new FormData();
    formData.append("file", selectedFile);

    try {
        const response = await fetch("/predict", {
            method: "POST",
            body: formData,
        });

        const data = await response.json();

        if (!response.ok) {
            showError(data.error || "Prediction failed.");
            return;
        }

        // Populate results
        resultClass.textContent = data.predicted_class.replace("_", " ");
        resultConfidence.textContent = data.confidence;

        top3List.innerHTML = "";
        data.top3.forEach((item) => {
            const li = document.createElement("li");
            li.innerHTML = `
                <span class="class-name">${item.class.replace("_", " ")}</span>
                <span class="class-conf">${item.confidence}</span>
            `;
            top3List.appendChild(li);
        });

        resultsDiv.classList.remove("hidden");
    } catch (err) {
        showError("Could not connect to the server. Is it running?");
    } finally {
        btnText.classList.remove("hidden");
        btnLoader.classList.add("hidden");
        predictBtn.disabled = false;
    }
}

// ── Reset UI ───────────────────────────────────────────────────────────────
function resetUI() {
    selectedFile = null;
    fileInput.value = "";
    previewImage.src = "";
    previewArea.classList.add("hidden");
    predictBtn.classList.add("hidden");
    resultsDiv.classList.add("hidden");
    errorMsg.classList.add("hidden");
    uploadArea.classList.remove("hidden");
}

// ── Show error ─────────────────────────────────────────────────────────────
function showError(msg) {
    errorMsg.textContent = msg;
    errorMsg.classList.remove("hidden");
    btnText.classList.remove("hidden");
    btnLoader.classList.add("hidden");
    predictBtn.disabled = false;
}
