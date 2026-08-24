"""Train and evaluate a DeepShield AI deepfake classifier.

This script is *optional* for running the web app - it documents how
the checkpoint expected by ``models/model_loader`` is produced.

Data layout (ImageFolder-style)::

    data/train/real/*.png
    data/train/fake/*.png
    data/val/real/*.png
    data/val/fake/*.png

Each image should be an aligned 224x224 face crop (see README
"Model Setup" for dataset preparation with FaceForensics++ / Celeb-DF).

Example::

    python train.py --data-dir data --backbone xception \
        --epochs 12 --batch-size 32 --out models/weights/deepshield_image.pt

Evaluation reports Accuracy, Precision, Recall, F1, ROC-AUC and a
confusion matrix - ROC-AUC being the headline metric for detectors.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from config import settings  # noqa: E402
from models.image_detector import build_model  # noqa: E402


def build_dataloaders(data_dir: Path, batch_size: int, num_workers: int):
    """Create train/val loaders with ImageNet-normalised transforms."""
    train_tf = transforms.Compose([
        transforms.Resize((settings.input_size, settings.input_size)),
        transforms.RandomHorizontalFlip(0.5),
        transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=settings_imagenet_mean(), std=settings_imagenet_std()),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize((settings.input_size, settings.input_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=settings_imagenet_mean(), std=settings_imagenet_std()),
    ])
    train = datasets.ImageFolder(str(data_dir / "train"), transform=train_tf)
    val = datasets.ImageFolder(str(data_dir / "val"), transform=eval_tf)
    if train.classes != val.classes:
        raise SystemExit("Train/val class folders disagree; expected real|fake.")
    fake_index = train.classes.index("fake")
    loaders = (
        DataLoader(train, batch_size=batch_size, shuffle=True,
                   num_workers=num_workers, pin_memory=True),
        DataLoader(val, batch_size=batch_size, shuffle=False,
                   num_workers=num_workers, pin_memory=True),
    )
    return loaders, fake_index


def settings_imagenet_mean():
    from preprocessing.image_preprocessing import IMAGENET_MEAN

    return IMAGENET_MEAN


def settings_imagenet_std():
    from preprocessing.image_preprocessing import IMAGENET_STD

    return IMAGENET_STD


def evaluate(model, loader, device: str, fake_index: int) -> dict:
    """Compute the full metric suite on a validation split."""
    model.eval()
    ys, ps, scores = [], [], []
    criterion = nn.CrossEntropyLoss()
    total_loss = 0.0
    with torch.inference_mode():
        for images, labels in loader:
            images = images.to(device)
            logits = model(images)
            probs = torch.softmax(logits, dim=1)[:, fake_index].cpu()
            total_loss += criterion(logits.cpu(), labels).item() * labels.size(0)
            scores.extend(probs.tolist())
            ys.extend(labels.tolist())
            ps.extend((probs >= 0.5).long().tolist())

    n = max(1, len(ys))
    return {
        "loss": total_loss / n,
        "accuracy": accuracy_score(ys, ps),
        "precision": precision_score(ys, ps, zero_division=0),
        "recall": recall_score(ys, ps, zero_division=0),
        "f1": f1_score(ys, ps, zero_division=0),
        "roc_auc": roc_auc_score(ys, scores) if len(set(ys)) > 1 else float("nan"),
        "confusion_matrix": confusion_matrix(ys, ps).tolist(),
        "n_samples": len(ys),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--backbone", default=settings.backbone,
                        choices=["xception", "efficientnet_b0", "resnet50"])
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--head-lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--out", type=Path,
                        default=settings.image_model_path)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    (train_loader, val_loader), fake_index = build_dataloaders(
        args.data_dir, args.batch_size, args.num_workers
    )
    model = build_model(args.backbone, pretrained=True).to(device)

    head_params = list(model.head.parameters())
    backbone_params = [p for n, p in model.named_parameters()
                       if not n.startswith("head.")]
    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": args.lr},
            {"params": head_params, "lr": args.head_lr},
        ],
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs
    )
    criterion = nn.CrossEntropyLoss()

    best_auc = -1.0
    args.out.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        model.train()
        running = 0.0
        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            running += loss.item() * labels.size(0)

        scheduler.step()
        metrics = evaluate(model, val_loader, device, fake_index)
        print(f"epoch {epoch:02d} | train_loss {running/max(1,len(train_loader)):.4f} "
              f"| val_loss {metrics['loss']:.4f} | acc {metrics['accuracy']:.4f} "
              f"| roc_auc {metrics['roc_auc']:.4f} | f1 {metrics['f1']:.4f}")

        if metrics["roc_auc"] > best_auc:
            best_auc = metrics["roc_auc"]
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "meta": {
                        "backbone": args.backbone,
                        "classes": ["real", "fake"],
                        "input_size": settings.input_size,
                        "best_val_roc_auc": best_auc,
                        "epoch": epoch,
                    },
                },
                args.out,
            )
            print(f"  saved new best -> {args.out}")

    final = evaluate(model, val_loader, device, fake_index)
    print("\nFinal validation metrics:")
    print(json.dumps(final, indent=2))
    print(f"\nBest checkpoint ROC-AUC: {best_auc:.4f} at {args.out}")


if __name__ == "__main__":
    main()
