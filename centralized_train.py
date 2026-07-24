"""Centralized CIFAR-10 baseline using the same model definition as FL."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from datasets import load_dataset
from torch import nn
from torch.utils.data import DataLoader
from torchvision.transforms import (
    ColorJitter,
    Compose,
    Normalize,
    RandomCrop,
    RandomHorizontalFlip,
    RandomRotation,
    ToTensor,
)

from pytorchexample.model import CIFAR10_MEAN, CIFAR10_STD, Net, pick_device
from pytorchexample.task import seed_everything

_train_transform = Compose(
    [
        RandomCrop(32, padding=4),
        RandomHorizontalFlip(),
        RandomRotation(15),
        ColorJitter(brightness=0.2, contrast=0.2),
        ToTensor(),
        Normalize(CIFAR10_MEAN, CIFAR10_STD),
    ]
)
_test_transform = Compose(
    [ToTensor(), Normalize(CIFAR10_MEAN, CIFAR10_STD)]
)


def _apply_train(batch):
    batch["img"] = [_train_transform(image) for image in batch["img"]]
    return batch


def _apply_test(batch):
    batch["img"] = [_test_transform(image) for image in batch["img"]]
    return batch


def _collate(batch):
    return (
        torch.stack([item["img"] for item in batch]),
        torch.tensor([item["label"] for item in batch]),
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train the centralized baseline.")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=7)
    parser.add_argument("--min-delta", type=float, default=0.001)
    parser.add_argument("--learning-rate", type=float, default=0.05)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--device", choices=("auto", "cpu", "cuda", "mps"), default="cpu"
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("artifacts/centralized")
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.epochs <= 0 or args.batch_size <= 0 or args.patience <= 0:
        raise SystemExit("epochs, batch size, and patience must be greater than zero")

    seed_everything(args.seed)
    device = pick_device(args.device)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    print(
        f"Centralized CNN | epochs={args.epochs} patience={args.patience} "
        f"lr={args.learning_rate} device={device.type}",
        flush=True,
    )

    dataset = load_dataset("uoft-cs/cifar10")
    train_loader = DataLoader(
        dataset["train"].with_transform(_apply_train),
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=_collate,
        generator=torch.Generator().manual_seed(args.seed),
    )
    test_loader = DataLoader(
        dataset["test"].with_transform(_apply_test),
        batch_size=256,
        shuffle=False,
        collate_fn=_collate,
    )

    model = Net().to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=args.learning_rate,
        momentum=0.9,
        weight_decay=5e-4,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs
    )

    results = []
    best_accuracy = float("-inf")
    patience_counter = 0
    best_state = None

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss = 0.0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(images), labels)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
        scheduler.step()
        train_loss /= len(train_loader)

        model.eval()
        test_loss = 0.0
        correct = 0
        with torch.no_grad():
            for images, labels in test_loader:
                images, labels = images.to(device), labels.to(device)
                output = model(images)
                test_loss += criterion(output, labels).item()
                correct += (output.argmax(dim=1) == labels).sum().item()
        test_loss /= len(test_loader)
        accuracy = correct / len(dataset["test"])

        improved = accuracy > best_accuracy + args.min_delta
        if improved:
            best_accuracy = accuracy
            patience_counter = 0
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
            status = "improved"
        else:
            patience_counter += 1
            status = f"no improvement {patience_counter}/{args.patience}"

        current_lr = scheduler.get_last_lr()[0]
        print(
            f"Epoch {epoch:3d}/{args.epochs} train_loss={train_loss:.4f} "
            f"test_loss={test_loss:.4f} acc={accuracy * 100:.2f}% "
            f"lr={current_lr:.5f} {status}",
            flush=True,
        )

        should_stop = patience_counter >= args.patience
        results.append(
            {
                "epoch": epoch,
                "train_loss": round(train_loss, 4),
                "test_loss": round(test_loss, 4),
                "acc_pct": round(accuracy * 100, 2),
                "lr": round(current_lr, 6),
                "patience": patience_counter,
                "early_stop": should_stop,
            }
        )
        if should_stop:
            print(
                f"Early stopping at epoch {epoch}; "
                f"best accuracy={best_accuracy * 100:.2f}%"
            )
            break

    if best_state is None:
        raise RuntimeError("Training completed without producing a checkpoint")

    model.load_state_dict(best_state)
    torch.save(model.state_dict(), args.output_dir / "best_centralized_model.pt")
    (args.output_dir / "centralized_results.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )

    epochs = [result["epoch"] for result in results]
    accuracies = [result["acc_pct"] for result in results]
    losses = [result["test_loss"] for result in results]
    figure, accuracy_axis = plt.subplots(figsize=(10, 5))
    loss_axis = accuracy_axis.twinx()
    accuracy_axis.plot(epochs, accuracies, marker="o", markersize=3)
    loss_axis.plot(epochs, losses, marker="s", markersize=3)
    accuracy_axis.set_xlabel("Epoch")
    accuracy_axis.set_ylabel("Accuracy (%)")
    loss_axis.set_ylabel("Loss")
    plt.title(
        f"Centralized CNN on CIFAR-10 (Best: {best_accuracy * 100:.2f}%)"
    )
    figure.tight_layout()
    figure.savefig(args.output_dir / "centralized_training_curve.png", dpi=150)
    plt.close(figure)
    print(f"Saved outputs to {args.output_dir}")


if __name__ == "__main__":
    main()
