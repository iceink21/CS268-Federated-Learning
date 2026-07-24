"""Load the shipped federated checkpoint and predict CIFAR-10 test images."""

from __future__ import annotations

import argparse
import os
import random
import sys
from pathlib import Path


def _offline_requested(argv: list[str]) -> bool:
    env_value = os.getenv("FL_OFFLINE", "").strip().lower()
    return "--offline" in argv or env_value in {"1", "true", "yes", "on"}


# Hugging Face reads these variables during import and dataset loading.
OFFLINE = _offline_requested(sys.argv[1:])
if OFFLINE:
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"

import datasets
import torch
from datasets import load_dataset
from torchvision.transforms import Compose, Normalize, ToTensor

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
DEFAULT_OUTPUT = SCRIPT_DIR / "prediction_demo.png"
SEED = 42

_test_transform = Compose(
    [ToTensor(), Normalize(CIFAR10_MEAN, CIFAR10_STD)]
)


def _apply_test(batch):
    batch["img"] = [_test_transform(image) for image in batch["img"]]
    return batch


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Predict a reproducible sample from the CIFAR-10 test set."
    )
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--num-images", type=int, default=20)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument(
        "--device", choices=("auto", "cpu", "cuda", "mps"), default="auto"
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="require CIFAR-10 to already exist in the local Hugging Face cache",
    )
    return parser


def load_cifar10_test():
    try:
        return load_dataset("uoft-cs/cifar10", split="test")
    except Exception as exc:
        if OFFLINE:
            raise SystemExit(
                "CIFAR-10 is not available in the local cache. Run `python predict.py` "
                "once with internet access, then retry with `--offline`."
            ) from exc
        raise SystemExit(
            "Unable to download/load CIFAR-10. Check the internet connection and retry. "
            f"Original error: {exc}"
        ) from exc


def save_grid(output: Path, pil_images, predictions, labels) -> None:
    import math

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    count = len(pil_images)
    columns = min(5, count)
    rows = math.ceil(count / columns)
    figure, axes = plt.subplots(rows, columns, figsize=(columns * 2.0, rows * 2.3))
    axes = axes.flatten() if count > 1 else [axes]

    for index, axis in enumerate(axes):
        if index < count:
            prediction = predictions[index]
            label = labels[index]
            axis.imshow(pil_images[index])
            axis.set_title(
                f"pred: {CIFAR10_CLASSES[prediction]}\n"
                f"true: {CIFAR10_CLASSES[label]}",
                fontsize=8,
                color="green" if prediction == label else "red",
            )
        axis.axis("off")

    output.parent.mkdir(parents=True, exist_ok=True)
    figure.tight_layout()
    figure.savefig(output, dpi=120)
    plt.close(figure)


def main() -> None:
    args = build_parser().parse_args()
    if args.num_images <= 0:
        raise SystemExit("--num-images must be greater than zero")
    if not args.model.exists():
        raise SystemExit(
            f"Model checkpoint not found: {args.model}\n"
            "Restore best_fl_model.pt or pass --model with another compatible checkpoint."
        )

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = pick_device(args.device)

    model = Net().to(device)
    state_dict = torch.load(
        args.model, map_location=device, weights_only=True
    )
    model.load_state_dict(state_dict, strict=True)
    model.eval()

    test_dataset = load_cifar10_test()
    indices = list(range(len(test_dataset)))
    random.Random(args.seed).shuffle(indices)
    indices = indices[: min(args.num_images, len(indices))]

    raw = test_dataset.select(indices)
    pil_images = [raw[index]["img"] for index in range(len(raw))]
    labels = [raw[index]["label"] for index in range(len(raw))]
    transformed = raw.with_transform(_apply_test)
    images = torch.stack(
        [transformed[index]["img"] for index in range(len(transformed))]
    ).to(device)

    with torch.no_grad():
        predictions = model(images).argmax(dim=1).cpu().tolist()

    print(f"Loaded {args.model.name} on {device.type}")
    print("-" * 64)
    print(f"{'#':>3}  {'prediction':<12} {'actual':<12} result")
    print("-" * 64)
    correct = 0
    for index, (prediction, label) in enumerate(zip(predictions, labels), start=1):
        is_correct = prediction == label
        correct += int(is_correct)
        print(
            f"{index:>3}  {CIFAR10_CLASSES[prediction]:<12} "
            f"{CIFAR10_CLASSES[label]:<12} {'OK' if is_correct else 'wrong'}"
        )
    print("-" * 64)
    print(f"Sample result: {correct}/{len(predictions)} correct")

    save_grid(args.output, pil_images, predictions, labels)
    print(f"Saved prediction grid to {args.output}")


if __name__ == "__main__":
    main()
