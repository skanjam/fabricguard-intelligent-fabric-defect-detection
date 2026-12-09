"""Train FabricGuard's three-class image classifier."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from model import FabricCNN


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data" / "raw" / "Fabric Anomaly Recognition Dataset" / "Fabric Fault Detection"
MODEL_DIR = ROOT / "models"
OUTPUT_DIR = ROOT / "outputs"
IMAGE_SIZE = 160
MEAN = (0.5, 0.5, 0.5)
STD = (0.5, 0.5, 0.5)
CLASS_NAMES = ["Broken End", "Hole", "oil"]


class FabricImageFolder(datasets.ImageFolder):
    """ImageFolder that ignores the dataset's separate labels directory."""

    def find_classes(self, directory):
        missing = [name for name in CLASS_NAMES if not (Path(directory) / name).is_dir()]
        if missing:
            raise FileNotFoundError(f"Missing image class folder(s): {missing}")
        return CLASS_NAMES, {name: index for index, name in enumerate(CLASS_NAMES)}


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_loaders(batch_size: int, seed: int):
    train_transform = transforms.Compose(
        [
            transforms.RandomResizedCrop(IMAGE_SIZE, scale=(0.90, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(8),
            transforms.ColorJitter(brightness=0.12, contrast=0.12, saturation=0.08),
            transforms.ToTensor(),
            transforms.Normalize(MEAN, STD),
        ]
    )
    eval_transform = transforms.Compose(
        [
            transforms.Resize(180),
            transforms.CenterCrop(IMAGE_SIZE),
            transforms.ToTensor(),
            transforms.Normalize(MEAN, STD),
        ]
    )

    if not DATA_DIR.is_dir():
        raise FileNotFoundError(f"Dataset folder not found: {DATA_DIR}")

    base = FabricImageFolder(DATA_DIR)
    if len(base.classes) != 3:
        raise ValueError(f"Expected 3 class folders, found: {base.classes}")
    targets = np.asarray(base.targets)
    all_indices = np.arange(len(targets))
    train_indices, holdout_indices = train_test_split(
        all_indices, test_size=0.30, random_state=seed, stratify=targets
    )
    val_indices, test_indices = train_test_split(
        holdout_indices,
        test_size=0.50,
        random_state=seed,
        stratify=targets[holdout_indices],
    )

    train_data = Subset(FabricImageFolder(DATA_DIR, transform=train_transform), train_indices)
    val_data = Subset(FabricImageFolder(DATA_DIR, transform=eval_transform), val_indices)
    test_data = Subset(FabricImageFolder(DATA_DIR, transform=eval_transform), test_indices)
    generator = torch.Generator().manual_seed(seed)
    loaders = {
        "train": DataLoader(train_data, batch_size=batch_size, shuffle=True, num_workers=0, generator=generator),
        "val": DataLoader(val_data, batch_size=batch_size, shuffle=False, num_workers=0),
        "test": DataLoader(test_data, batch_size=batch_size, shuffle=False, num_workers=0),
    }
    print(f"Classes: {base.classes}")
    print(f"Images: {len(base)} total | {len(train_data)} train | {len(val_data)} validation | {len(test_data)} test")
    return base.classes, loaders


def run_epoch(model, loader, criterion, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            logits = model(images)
            loss = criterion(logits, labels)
            if training:
                loss.backward()
                optimizer.step()
        total_loss += loss.item() * labels.size(0)
        correct += (logits.argmax(dim=1) == labels).sum().item()
        total += labels.size(0)

    return total_loss / max(total, 1), correct / max(total, 1)


def predict_all(model, loader, device):
    model.eval()
    predictions, truths = [], []
    with torch.no_grad():
        for images, labels in loader:
            logits = model(images.to(device))
            predictions.extend(logits.argmax(dim=1).cpu().tolist())
            truths.extend(labels.tolist())
    return truths, predictions


def main() -> None:
    parser = argparse.ArgumentParser(description="Train FabricGuard compact CNN classifier")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    seed_everything(args.seed)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    class_names, loaders = make_loaders(args.batch_size, args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training device: {device}")

    model = FabricCNN(len(class_names)).to(device)
    print("Using the compact CNN so training can run locally on CPU.")

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0002, weight_decay=0.0001)
    best_val_accuracy = -1.0
    history = {"train_loss": [], "val_loss": [], "train_accuracy": [], "val_accuracy": []}
    best_path = MODEL_DIR / "fabricguard_cnn.pth"

    for epoch in range(args.epochs):
        train_loss, train_accuracy = run_epoch(model, loaders["train"], criterion, device, optimizer)
        val_loss, val_accuracy = run_epoch(model, loaders["val"], criterion, device)
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_accuracy"].append(train_accuracy)
        history["val_accuracy"].append(val_accuracy)
        print(
            f"Epoch {epoch + 1}/{args.epochs} | "
            f"train loss {train_loss:.4f}, acc {train_accuracy:.3f} | "
            f"val loss {val_loss:.4f}, acc {val_accuracy:.3f}"
        )

        if val_accuracy > best_val_accuracy:
            best_val_accuracy = val_accuracy
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "class_names": class_names,
                    "image_size": IMAGE_SIZE,
                    "mean": MEAN,
                    "std": STD,
                    "architecture": "fabric_cnn",
                },
                best_path,
            )

    with (OUTPUT_DIR / "training_history.json").open("w", encoding="utf-8") as file:
        json.dump(history, file, indent=2)
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(epochs, history["train_loss"], label="Train")
    axes[0].plot(epochs, history["val_loss"], label="Validation")
    axes[0].set_title("Loss")
    axes[1].plot(epochs, history["train_accuracy"], label="Train")
    axes[1].plot(epochs, history["val_accuracy"], label="Validation")
    axes[1].set_title("Accuracy")
    for axis in axes:
        axis.set_xlabel("Epoch")
        axis.legend()
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "training_curves.png", dpi=160)
    plt.close(fig)

    checkpoint = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    truths, predictions = predict_all(model, loaders["test"], device)
    report = classification_report(truths, predictions, target_names=class_names, output_dict=True, zero_division=0)
    with (OUTPUT_DIR / "test_metrics.json").open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=2)
    print("\nIndependent test-set report:")
    print(classification_report(truths, predictions, target_names=class_names, zero_division=0))

    matrix = confusion_matrix(truths, predictions, labels=list(range(len(class_names))))
    display = ConfusionMatrixDisplay(matrix, display_labels=class_names)
    fig, axis = plt.subplots(figsize=(7, 6))
    display.plot(ax=axis, cmap="Blues", colorbar=False, xticks_rotation=20)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "confusion_matrix.png", dpi=160)
    plt.close(fig)
    print(f"Saved model: {best_path}")
    print(f"Saved metrics and charts: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
