
const datasetInput = document.getElementById("dataset");
const fileName = document.getElementById("file-name");
const analyseButton = document.getElementById("analyse-button");

if (datasetInput && fileName) {
    datasetInput.addEventListener("change", function () {
        if (this.files.length > 0) {
            fileName.textContent = "Selected file: " + this.files[0].name;
        } else {
            fileName.textContent = "No file selected";
        }
    });
}

const uploadForm = document.querySelector("form");

if (uploadForm && analyseButton) {
    uploadForm.addEventListener("submit", function () {
        if (datasetInput && datasetInput.files.length > 0) {
            analyseButton.disabled = true;
            analyseButton.textContent = "Analysing Dataset...";
        }
    });
}
