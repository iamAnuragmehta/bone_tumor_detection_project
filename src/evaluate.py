"""Evaluate a saved bone X-ray classifier on the held-out test split.

Supports checkpoints saved by the accompanying train.py (ResNet18) and
MobileNetV2 checkpoints that use the same checkpoint keys:
  state_dict, classes, image_size, architecture.

Expected folders:
  data/split/test/normal/*
  data/split/test/tumor/*

This script reports test-set metrics; it does not train or modify the model.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score,
)
import matplotlib.pyplot as plt


def build_model(architecture: str, num_classes: int):
    """Build the supported architecture with a classification head."""
    architecture = architecture.lower().replace("-", "_")
    if architecture in {"resnet18", "resnet_18"}:
        model = models.resnet18(weights=None)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        return model, "resnet18"
    if architecture in {"mobilenet_v2", "mobilenetv2"}:
        model = models.mobilenet_v2(weights=None)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
        return model, "mobilenet_v2"
    raise ValueError(
        f"Unsupported architecture '{architecture}'. Supported: resnet18, mobilenet_v2. "
        "Use the architecture saved in the checkpoint or update build_model()."
    )


def infer_architecture(checkpoint):
    architecture = checkpoint.get("architecture")
    if architecture:
        return architecture
    # Fallback for checkpoints that saved weights but omitted architecture metadata.
    state = checkpoint.get("state_dict", checkpoint)
    keys = list(state.keys())
    if any(key.startswith("features.0.") for key in keys) and any(
        key.startswith("classifier.") for key in keys
    ):
        return "mobilenet_v2"
    if any(key.startswith("conv1.") for key in keys) and any(
        key.startswith("layer4.") for key in keys
    ):
        return "resnet18"
    raise ValueError(
        "Could not determine model architecture from checkpoint. Save an 'architecture' "
        "field such as 'mobilenet_v2' or 'resnet18' with the checkpoint."
    )


def main():
    parser = argparse.ArgumentParser(description="Evaluate a saved model on test images.")
    parser.add_argument("--data", default="data/split", help="Root containing train/val/test folders")
    parser.add_argument("--checkpoint", default="artifacts/best_model.pth", help="Saved model checkpoint")
    parser.add_argument("--output", default="artifacts", help="Directory for metrics and predictions")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--image-size", type=int, default=None, help="Override checkpoint image size")
    parser.add_argument("--workers", type=int, default=0)
    args = parser.parse_args()

    data_root = Path(args.data)
    test_dir = data_root / "test"
    checkpoint_path = Path(args.checkpoint)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not test_dir.is_dir():
        raise FileNotFoundError(
            f"Test directory not found: {test_dir}. Expected {test_dir}/normal and {test_dir}/tumor."
        )
    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}. Train the model first or pass --checkpoint."
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    try:
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    except TypeError:  # Compatibility with older PyTorch releases.
        checkpoint = torch.load(checkpoint_path, map_location=device)

    if not isinstance(checkpoint, dict):
        raise ValueError("Checkpoint must be a dictionary containing model weights.")
    state_dict = checkpoint.get("state_dict", checkpoint)
    architecture = infer_architecture(checkpoint)
    classes = checkpoint.get("classes", ["normal", "tumor"])
    expected_classes = ["normal", "tumor"]
    if list(classes) != expected_classes:
        raise ValueError(
            f"Checkpoint classes are {classes}, but this script expects {expected_classes}. "
            "Ensure the training labels and folder names match."
        )

    image_size = args.image_size or int(checkpoint.get("image_size", 224))
    model, normalized_architecture = build_model(architecture, num_classes=len(classes))
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    test_dataset = datasets.ImageFolder(test_dir, transform=transform)
    if test_dataset.classes != expected_classes:
        raise ValueError(
            f"Test folder classes are {test_dataset.classes}; expected {expected_classes}. "
            "Folder names must be exactly 'normal' and 'tumor'."
        )
    if len(test_dataset) == 0:
        raise ValueError(f"No test images found in {test_dir}.")

    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
    )

    y_true, y_pred, y_prob = [], [], []
    rows = []
    with torch.inference_mode():
        for images, labels in test_loader:
            logits = model(images.to(device))
            probabilities = torch.softmax(logits, dim=1)
            predictions = logits.argmax(dim=1).cpu().numpy()
            tumor_probabilities = probabilities[:, 1].cpu().numpy()
            labels_np = labels.numpy()

            y_true.extend(labels_np.tolist())
            y_pred.extend(predictions.tolist())
            y_prob.extend(tumor_probabilities.tolist())

    # Build per-image predictions in the same deterministic order as ImageFolder.
    for (image_path, true_label), predicted_label, tumor_probability in zip(
        test_dataset.samples, y_pred, y_prob
    ):
        rows.append({
            "image_path": str(Path(image_path).as_posix()),
            "actual_label": classes[true_label],
            "predicted_label": classes[predicted_label],
            "tumor_score": float(tumor_probability),
            "correct": bool(true_label == predicted_label),
        })

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = [int(value) for value in cm.ravel()]
    metrics = {
        "model_architecture": normalized_architecture,
        "checkpoint": str(checkpoint_path),
        "test_directory": str(test_dir),
        "image_size": image_size,
        "test_images": int(len(y_true)),
        "test_patients": None,
        "test_patients_note": "Not available from image folders; patient identifiers/metadata are required.",
        "class_counts": {
            "normal": int(sum(label == 0 for label in y_true)),
            "tumor": int(sum(label == 1 for label in y_true)),
        },
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_tumor": float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "sensitivity_recall_tumor": float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "specificity_normal": float(tn / (tn + fp)) if (tn + fp) else None,
        "f1_tumor": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)) if len(set(y_true)) == 2 else None,
        "confusion_matrix_labels_order": ["normal", "tumor"],
        "confusion_matrix": cm.tolist(),
        "confusion_counts": {"true_normal": tn, "false_tumor": fp, "false_normal": fn, "true_tumor": tp},
        "classification_report": classification_report(
            y_true, y_pred, labels=[0, 1], target_names=classes,
            zero_division=0, output_dict=True
        ),
    }

    metrics_path = output_dir / "test_metrics.json"
    predictions_path = output_dir / "test_predictions.csv"
    confusion_path = output_dir / "test_confusion_matrix.png"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    with predictions_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=[
            "image_path", "actual_label", "predicted_label", "tumor_score", "correct"
        ])
        writer.writeheader()
        writer.writerows(rows)

    fig, ax = plt.subplots(figsize=(5, 4))
    ax.imshow(cm)
    ax.set_title(f"Test Confusion Matrix ({normalized_architecture})")
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("Actual label")
    ax.set_xticks([0, 1], classes)
    ax.set_yticks([0, 1], classes)
    for row in range(2):
        for col in range(2):
            ax.text(col, row, str(cm[row, col]), ha="center", va="center")
    fig.tight_layout()
    fig.savefig(confusion_path, dpi=160)
    plt.close(fig)

    print(f"Model architecture: {normalized_architecture}")
    print(f"Device: {device}")
    print(f"Test images: {len(test_dataset)}")
    print(f"Class counts: {metrics['class_counts']}")
    print("\nTEST METRICS")
    for key in (
        "accuracy", "precision_tumor", "sensitivity_recall_tumor",
        "specificity_normal", "f1_tumor", "roc_auc"
    ):
        value = metrics[key]
        print(f"{key}: {'N/A (not computable)' if value is None else f'{value:.4f}'}")
    print(f"Confusion matrix (actual rows / predicted columns; normal, tumor):\n{cm}")
    print("\nSaved files:")
    print(f"  Metrics: {metrics_path.resolve()}")
    print(f"  Per-image predictions: {predictions_path.resolve()}")
    print(f"  Confusion matrix: {confusion_path.resolve()}")
    print("\nNote: this evaluates the checkpoint provided; it does not establish clinical validity.")


if __name__ == "__main__":
    main()
