# FabricGuard MVP results

## Experiment

- Model: compact PyTorch CNN
- Input size: 160 × 160 RGB
- Hardware: CPU
- Training: 8 epochs
- Split: stratified 70% train / 15% validation / 15% test (seed 42)
- Test set: 324 images
- Best validation accuracy: 0.938

## Held-out test performance

| Class | Precision | Recall | F1 score | Images |
|---|---:|---:|---:|---:|
| Broken End | 0.87 | 1.00 | 0.93 | 100 |
| Hole | 0.99 | 0.86 | 0.92 | 98 |
| Oil | 0.96 | 0.94 | 0.95 | 126 |
| Overall accuracy |  |  | **0.94** | **324** |

## Interpretation and limits

This is a useful course-project baseline, not a production inspection system. The model predicts one main class for each image. Its Grad-CAM overlay is an approximate explanation of image areas that influenced the prediction; it is not a verified defect boundary. The archive contains no Oil bounding boxes, so Oil localization has not been trained or measured. The random image split may also place visually similar samples in both training and test sets, so performance on a new factory or camera may be lower.

See `test_metrics.json`, `confusion_matrix.png`, and `training_curves.png` for the full generated outputs.
