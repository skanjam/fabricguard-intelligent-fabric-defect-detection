# FabricGuard — Intelligent Fabric Defect Detection

FabricGuard classifies a fabric photo as **Broken End**, **Hole**, or **Oil** with a compact PyTorch CNN and displays an approximate Grad-CAM heatmap showing which image areas influenced the model's prediction.

## Dataset audit

The provided archive contains 2,157 JPG images: 666 Broken End, 649 Hole, and 842 Oil. Hole and Broken End have YOLO text annotations, with a few unmatched or mislabeled records. The Oil images have no box annotations. This MVP therefore trains a three-class image classifier from the class folders. Its heatmap is an approximate visual explanation, not a verified bounding box or segmentation mask.

Dataset source: [Fabric Anomaly Recognition Dataset, Mendeley Data, Version 1](https://data.mendeley.com/datasets/h2ytgy2pmb/1), DOI: 10.17632/h2ytgy2pmb.1, licensed CC BY 4.0. The 0.65 GB archive is not included in Git. Download and extract it so the `Fabric Fault Detection` folder is located at `data/raw/Fabric Anomaly Recognition Dataset/Fabric Fault Detection/`.

## Setup (Windows PowerShell)

From the project folder, activate the environment and install dependencies:

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

The dataset is expected at:

```text
data/raw/Fabric Anomaly Recognition Dataset/Fabric Fault Detection/
```

That folder should contain the `Broken End`, `Hole`, and `oil` image folders.

## Train

```powershell
python train.py --epochs 8 --batch-size 32
```

The training script creates a stratified 70/15/15 train, validation, and test split. It saves the best model in `models/` and the metrics and charts in `outputs/`. The current CPU run of eight epochs reached 94% accuracy on its held-out test split; see `outputs/test_metrics.json` for per-class results.

## Run the demo

```powershell
streamlit run app.py
```

Upload a JPG or PNG image in the browser page that opens.

## Limitations

- The model predicts one main category for the whole image; it does not return multiple defect boxes.
- The heatmap is approximate and must not be described as precise localization.
- A fully supervised three-class detector needs Oil bounding-box annotations, which are absent from this archive.
- Report test-set results from `outputs/test_metrics.json`; do not assume performance before training.
