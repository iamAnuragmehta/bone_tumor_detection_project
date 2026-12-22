"""Train ResNet18 transfer-learning classifier and evaluate on held-out test data."""
import argparse, json, random
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report, roc_auc_score)
import matplotlib.pyplot as plt

def seed_everything(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/split")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--image-size", type=int, default=224)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--workers", type=int, default=0)
    args = p.parse_args()
    seed_everything(args.seed)
    root = Path(args.data); out = Path("artifacts"); out.mkdir(exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    size = args.image_size
    train_tf = transforms.Compose([
        transforms.Resize((size, size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(7),
        transforms.ColorJitter(brightness=0.08, contrast=0.08),
        transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225]),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize((size, size)), transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225]),
    ])
    sets = {
        "train": datasets.ImageFolder(root/"train", transform=train_tf),
        "val": datasets.ImageFolder(root/"val", transform=eval_tf),
        "test": datasets.ImageFolder(root/"test", transform=eval_tf),
    }
    expected = ["normal", "tumor"]
    for name, ds in sets.items():
        if ds.classes != expected:
            raise ValueError(f"{name}: expected folders/classes {expected}, got {ds.classes}")
        if len(ds) == 0: raise ValueError(f"{name} split is empty")
        print(f"{name}: {len(ds)} images; classes={ds.class_to_idx}")
    train_loader = DataLoader(sets["train"], batch_size=args.batch_size, shuffle=True,
                              num_workers=args.workers)
    val_loader = DataLoader(sets["val"], batch_size=args.batch_size, shuffle=False,
                            num_workers=args.workers)
    test_loader = DataLoader(sets["test"], batch_size=args.batch_size, shuffle=False,
                             num_workers=args.workers)

    try:
        weights = models.ResNet18_Weights.DEFAULT
        model = models.resnet18(weights=weights)
    except Exception as e:
        print("Pretrained weights unavailable; initializing ResNet18 without weights:", e)
        model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 2)
    model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    best_val_loss = float("inf")
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train(); train_loss = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(x); loss = criterion(logits, y)
            loss.backward(); optimizer.step()
            train_loss += loss.item() * x.size(0)
        model.eval(); val_loss = 0.0; correct = 0; count = 0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                logits = model(x); loss = criterion(logits, y)
                val_loss += loss.item() * x.size(0)
                correct += (logits.argmax(1) == y).sum().item(); count += y.size(0)
        train_loss /= len(sets["train"]); val_loss /= len(sets["val"])
        val_acc = correct / max(1, count)
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss, "val_accuracy": val_acc})
        print(f"Epoch {epoch:02d}/{args.epochs} | train loss {train_loss:.4f} | val loss {val_loss:.4f} | val acc {val_acc:.4f}")
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save({"state_dict": model.state_dict(), "classes": sets["train"].classes,
                        "image_size": size, "architecture": "resnet18"}, out/"best_model.pth")
    (out/"history.json").write_text(json.dumps(history, indent=2))
    # Reload best validation checkpoint and evaluate once on test.
    ckpt = torch.load(out/"best_model.pth", map_location=device)
    model.load_state_dict(ckpt["state_dict"]); model.eval()
    y_true, y_pred, y_prob = [], [], []
    with torch.no_grad():
        for x, y in test_loader:
            logits = model(x.to(device))
            probs = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
            y_true.extend(y.numpy().tolist())
            y_pred.extend(logits.argmax(1).cpu().numpy().tolist())
            y_prob.extend(probs.tolist())
    cm = confusion_matrix(y_true, y_pred, labels=[0,1])
    tn, fp, fn, tp = cm.ravel()
    metrics = {
        "test_images": len(y_true),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_tumor": float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "sensitivity_recall_tumor": float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "specificity_normal": float(tn/(tn+fp)) if tn+fp else None,
        "f1_tumor": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)) if len(set(y_true)) == 2 else None,
        "confusion_matrix_labels_order": ["normal", "tumor"],
        "confusion_matrix": cm.tolist(),
        "classification_report": classification_report(y_true, y_pred, target_names=["normal","tumor"], zero_division=0, output_dict=True),
    }
    (out/"metrics.json").write_text(json.dumps(metrics, indent=2))
    fig, ax = plt.subplots(figsize=(5,4))
    ax.imshow(cm)
    ax.set_title("Test confusion matrix"); ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    ax.set_xticks([0,1], ["normal","tumor"]); ax.set_yticks([0,1], ["normal","tumor"])
    for i in range(2):
        for j in range(2): ax.text(j, i, str(cm[i,j]), ha="center", va="center")
    fig.tight_layout(); fig.savefig(out/"confusion_matrix.png", dpi=160); plt.close(fig)
    print("\nTEST METRICS")
    for k in ("accuracy","precision_tumor","sensitivity_recall_tumor","specificity_normal","f1_tumor","roc_auc"):
        print(f"{k}: {metrics[k]}")
    print(f"Saved checkpoint and metrics in {out.resolve()}")

if __name__ == "__main__":
    main()
