"""Interactive prediction demo for the shipped federated CIFAR-10 model."""

from __future__ import annotations

import argparse
import glob
import os
import random
import sys
from pathlib import Path


def _offline_requested(argv: list[str]) -> bool:
    env_value = os.getenv("FL_OFFLINE", "").strip().lower()
    return "--offline" in argv or env_value in {"1", "true", "yes", "on"}


OFFLINE = _offline_requested(sys.argv[1:])
if OFFLINE:
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"

import datasets
import torch
import torch.nn.functional as F
from datasets import load_dataset
from PIL import Image
from torch.utils.data import DataLoader
from torchvision.transforms import Compose, Normalize, Resize, ToTensor

datasets.logging.set_verbosity_error()

from pytorchexample.model import (
    CIFAR10_CLASSES,
    CIFAR10_MEAN,
    CIFAR10_STD,
    Net,
    pick_device,
)

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL = SCRIPT_DIR / "best_fl_model.pt"
DEMO_DIR = SCRIPT_DIR / "demo_images"
DEFAULT_CUSTOM_OUTPUT = SCRIPT_DIR / "demo_predictions.png"
DEFAULT_SAMPLE_OUTPUT = SCRIPT_DIR / "sample_predictions.png"
SAMPLE_SIZE = 20
SEED = 42

_test_transform = Compose(
    [ToTensor(), Normalize(CIFAR10_MEAN, CIFAR10_STD)]
)
_custom_transform = Compose(
    [Resize((32, 32)), ToTensor(), Normalize(CIFAR10_MEAN, CIFAR10_STD)]
)


def _apply_test(batch):
    batch["img"] = [_test_transform(image) for image in batch["img"]]
    return batch


def _collate(batch):
    return (
        torch.stack([item["img"] for item in batch]),
        torch.tensor([item["label"] for item in batch]),
    )


def load_cifar10_test():
    try:
        return load_dataset("uoft-cs/cifar10", split="test")
    except Exception as exc:
        if OFFLINE:
            raise SystemExit(
                "CIFAR-10 is not cached. Run once without --offline while connected "
                "to the internet, then retry."
            ) from exc
        raise SystemExit(
            f"Unable to download/load CIFAR-10. Original error: {exc}"
        ) from exc


def load_model(model_path: Path, device: torch.device) -> Net:
    if not model_path.exists():
        raise SystemExit(f"Model checkpoint not found: {model_path}")
    model = Net().to(device)
    state_dict = torch.load(model_path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    print(f"Loaded {model_path.name} on {device.type}\n")
    return model


def save_grid(
    images,
    titles: list[str],
    output: Path,
    title_colors: list[str] | None = None,
) -> None:
    import math

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    count = len(images)
    columns = min(5, count)
    rows = math.ceil(count / columns)
    figure, axes = plt.subplots(rows, columns, figsize=(columns * 2.2, rows * 2.4))
    axes = axes.flatten() if count > 1 else [axes]
    title_colors = title_colors or ["black"] * count

    for index, axis in enumerate(axes):
        if index < count:
            axis.imshow(images[index])
            axis.set_title(titles[index], fontsize=8, color=title_colors[index])
        axis.axis("off")

    output.parent.mkdir(parents=True, exist_ok=True)
    figure.tight_layout()
    figure.savefig(output, dpi=120)
    plt.close(figure)


def score_full_testset(model: Net, device: torch.device) -> float:
    print("Full CIFAR-10 test-set accuracy (10,000 held-out images)")
    dataset = load_cifar10_test().with_transform(_apply_test)
    loader = DataLoader(dataset, batch_size=256, shuffle=False, collate_fn=_collate)

    per_correct = [0] * len(CIFAR10_CLASSES)
    per_total = [0] * len(CIFAR10_CLASSES)
    correct = 0

    with torch.no_grad():
        for images, labels in loader:
            predictions = model(images.to(device)).argmax(dim=1)
            labels = labels.to(device)
            correct += (predictions == labels).sum().item()
            for prediction, label in zip(
                predictions.cpu().tolist(), labels.cpu().tolist()
            ):
                per_total[label] += 1
                per_correct[label] += int(prediction == label)

    total = len(dataset)
    accuracy = correct / total * 100
    print("-" * 44)
    print(f"{'class':<12} {'correct/total':>14} {'accuracy':>10}")
    print("-" * 44)
    for index, class_name in enumerate(CIFAR10_CLASSES):
        class_correct = per_correct[index]
        class_total = per_total[index]
        print(
            f"{class_name:<12} {f'{class_correct}/{class_total}':>14} "
            f"{class_correct / class_total * 100:>9.1f}%"
        )
    print("-" * 44)
    print(f"{'OVERALL':<12} {f'{correct}/{total}':>14} {accuracy:>9.2f}%\n")
    return accuracy


def _gather_images(folder: Path) -> list[Path]:
    patterns = ("*.jpg", "*.jpeg", "*.png", "*.webp", "*.bmp")
    paths: list[Path] = []
    for pattern in patterns:
        paths.extend(Path(path) for path in glob.glob(str(folder / pattern)))
        paths.extend(Path(path) for path in glob.glob(str(folder / pattern.upper())))
    return sorted(set(paths))


def predict_custom_images(
    model: Net, device: torch.device, output: Path
) -> None:
    print(f"Custom image folder: {DEMO_DIR}")
    paths = _gather_images(DEMO_DIR)
    if not paths:
        print(
            "No images found. Add JPG/PNG images to demo_images/ and run mode 2 again.\n"
        )
        return

    pil_images = []
    tensors = []
    names = []
    for path in paths:
        try:
            image = Image.open(path).convert("RGB")
        except Exception as exc:  # noqa: BLE001 - continue past unreadable user files
            print(f"Skipped {path.name}: {exc}")
            continue
        pil_images.append(image)
        tensors.append(_custom_transform(image))
        names.append(path.name)

    if not tensors:
        print("No readable images found.\n")
        return

    with torch.no_grad():
        probabilities = F.softmax(model(torch.stack(tensors).to(device)), dim=1)
        confidence, predictions = probabilities.max(dim=1)

    predictions = predictions.cpu().tolist()
    confidence = confidence.cpu().tolist()
    print("-" * 58)
    print(f"{'file':<28} {'prediction':<12} {'confidence':>10}")
    print("-" * 58)
    for name, prediction, score in zip(names, predictions, confidence):
        display_name = name if len(name) <= 27 else name[:24] + "..."
        print(
            f"{display_name:<28} {CIFAR10_CLASSES[prediction]:<12} "
            f"{score * 100:>9.1f}%"
        )
    print()

    titles = [
        f"{CIFAR10_CLASSES[prediction]} {score * 100:.0f}%"
        for prediction, score in zip(predictions, confidence)
    ]
    save_grid(pil_images, titles, output)
    print(f"Saved labelled grid to {output}\n")


def sample_random_images(
    model: Net, device: torch.device, output: Path, count: int = SAMPLE_SIZE
) -> None:
    dataset = load_cifar10_test()
    indices = list(range(len(dataset)))
    random.Random(SEED).shuffle(indices)
    raw = dataset.select(indices[:count])

    images = [raw[index]["img"] for index in range(len(raw))]
    labels = [raw[index]["label"] for index in range(len(raw))]
    transformed = raw.with_transform(_apply_test)
    batch = torch.stack(
        [transformed[index]["img"] for index in range(len(transformed))]
    ).to(device)

    with torch.no_grad():
        probabilities = F.softmax(model(batch), dim=1)
        confidence, predictions = probabilities.max(dim=1)

    predictions = predictions.cpu().tolist()
    confidence = confidence.cpu().tolist()
    correct = 0
    print("-" * 66)
    print(f"{'#':>3} {'prediction':<12} {'actual':<12} {'confidence':>10} result")
    print("-" * 66)
    for index, (prediction, label, score) in enumerate(
        zip(predictions, labels, confidence), start=1
    ):
        is_correct = prediction == label
        correct += int(is_correct)
        print(
            f"{index:>3} {CIFAR10_CLASSES[prediction]:<12} "
            f"{CIFAR10_CLASSES[label]:<12} {score * 100:>9.1f}% "
            f"{'OK' if is_correct else 'wrong'}"
        )
    print(f"Sample result: {correct}/{len(predictions)} correct\n")

    titles = [
        f"{CIFAR10_CLASSES[prediction]} ({score * 100:.0f}%)\n"
        f"true: {CIFAR10_CLASSES[label]}"
        for prediction, label, score in zip(predictions, labels, confidence)
    ]
    colors = [
        "green" if prediction == label else "red"
        for prediction, label in zip(predictions, labels)
    ]
    save_grid(images, titles, output, colors)
    print(f"Saved labelled grid to {output}\n")


MENU = """\
+--------------------------------------------------------------------+
|                  FEDERATED MODEL - DEMO MENU                        |
+--------------------------------------------------------------------+
  [1] Full test-set accuracy
  [2] Predict images from ./demo_images
  [3] Run modes 1 and 2
  [4] Sample 20 CIFAR-10 test images
  [q] Quit
+--------------------------------------------------------------------+"""


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the federated model demo.")
    parser.add_argument("mode", nargs="?", choices=("1", "2", "3", "4"))
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument(
        "--device", choices=("auto", "cpu", "cuda", "mps"), default="auto"
    )
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--custom-output", type=Path, default=DEFAULT_CUSTOM_OUTPUT)
    parser.add_argument("--sample-output", type=Path, default=DEFAULT_SAMPLE_OUTPUT)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    choice = args.mode
    if choice is None:
        print(MENU)
        try:
            choice = input("Choose [1/2/3/4/q]: ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if choice in {"", "q", "quit", "exit"}:
            return
        if choice not in {"1", "2", "3", "4"}:
            raise SystemExit(f"Unknown mode: {choice}")

    device = pick_device(args.device)
    model = load_model(args.model, device)

    if choice == "1":
        score_full_testset(model, device)
    elif choice == "2":
        predict_custom_images(model, device, args.custom_output)
    elif choice == "3":
        score_full_testset(model, device)
        predict_custom_images(model, device, args.custom_output)
    elif choice == "4":
        sample_random_images(model, device, args.sample_output)


if __name__ == "__main__":
    main()
