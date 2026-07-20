"""
PREDICT -- load the FedAvg-trained model and TEST it on real CIFAR-10 images.

Loads `best_fl_model.pt` (the trained 6-conv VGG shipped in this repo),
pulls a handful of held-out test images, runs the model, and shows
predicted class vs. true label for each. This is the "how I test my
model" half of the live demo.

RUN:
    source .venv/bin/activate      # or your own virtualenv
    cd CS268-Federated-Learning
    python predict.py

Notes:
- Uses the HuggingFace-cached CIFAR-10 ("uoft-cs/cifar10"). No download.
- Auto-selects device: MPS > CUDA > CPU. Seeded so the sampled images are stable.
- If matplotlib is available, also saves a labelled grid to prediction_demo.png
  (NEW file -- does not overwrite prediction_samples.png). Headless-safe.
"""

import os

# Same offline guard as train.py -- must be set BEFORE importing `datasets`.
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"

import random
import sys

import torch
import torch.nn as nn
import datasets
datasets.logging.set_verbosity_error()  # quiet the noisy warnings for a clean stage
from datasets import load_dataset
from torchvision.transforms import Compose, Normalize, ToTensor

# ---------------------------------------------------------------------------
# Config -- must match train.py so the saved weights load and inputs align
# ---------------------------------------------------------------------------
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_IN = os.path.join(SCRIPT_DIR, "best_fl_model.pt")
NUM_SHOW = 20            # how many test images to predict & display
SEED = 42
IMG_OUT = "prediction_demo.png"   # NEW file -- does not touch prediction_samples.png

# CIFAR-10 class names, index-aligned to the integer labels (0..9)
CLASSES = ["airplane", "automobile", "bird", "cat", "deer",
           "dog", "frog", "horse", "ship", "truck"]

MEAN, STD = (0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)
te_tf = Compose([ToTensor(), Normalize(MEAN, STD)])


def apply_te(batch):
    batch["img"] = [te_tf(x) for x in batch["img"]]
    return batch


# ---------------------------------------------------------------------------
# CNN architecture -- must match best_fl_model.pt (the saved state_dict).
# 6-conv VGG-style: 3 blocks (2 convs each) 64 -> 128 -> 256, then a
# 4096 -> 512 -> 10 classifier. Conv layers keep their bias.
# ---------------------------------------------------------------------------
class CNN(nn.Module):
    def __init__(self):
        super().__init__()

        def block(i, o):
            return nn.Sequential(
                nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(),
                nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(),
                nn.MaxPool2d(2))

        self.features = nn.Sequential(block(3, 64), block(64, 128), block(128, 256))
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Dropout(0.5),
            nn.Linear(256 * 4 * 4, 512), nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(512, 10))

    def forward(self, x):
        return self.classifier(self.features(x))


def pick_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def save_grid(pil_images, preds, trues):
    """Optional: save a labelled grid to IMG_OUT. Wrapped by caller in try/except."""
    import math
    import matplotlib
    matplotlib.use("Agg")  # headless backend -- no display needed
    import matplotlib.pyplot as plt

    n = len(pil_images)
    cols = min(5, n)
    rows = math.ceil(n / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.0, rows * 2.3))
    axes = axes.flatten() if n > 1 else [axes]

    for i, ax in enumerate(axes):
        if i < n:
            ax.imshow(pil_images[i])
            correct_pred = (preds[i] == trues[i])
            color = "green" if correct_pred else "red"
            ax.set_title(f"pred: {CLASSES[preds[i]]}\ntrue: {CLASSES[trues[i]]}",
                         fontsize=8, color=color)
        ax.axis("off")

    fig.tight_layout()
    fig.savefig(IMG_OUT, dpi=120)
    plt.close(fig)


def main():
    random.seed(SEED)
    torch.manual_seed(SEED)

    dev = pick_device()

    # -- Guard: model must exist -------------------------------------------
    if not os.path.exists(MODEL_IN):
        print(f"ERROR: '{MODEL_IN}' not found.", file=sys.stderr)
        print("Either it wasn't cloned with the repo, or you moved it. "
              "Re-clone the repo, or run train.py to train your own model "
              "and point MODEL_IN at fl_trained_model.pt instead.", file=sys.stderr)
        sys.exit(1)

    # -- Banner ------------------------------------------------------------
    print("+" + "-" * 68 + "+", flush=True)
    print("|" + " TESTING THE FEDERATED MODEL ".center(68) + "|", flush=True)
    print("|" + " predicted class vs. true label on held-out images ".center(68) + "|", flush=True)
    print("+" + "-" * 68 + "+", flush=True)

    # -- Load the trained global model -------------------------------------
    model = CNN().to(dev)
    state = torch.load(MODEL_IN, map_location=dev)
    model.load_state_dict(state)
    model.train(False)  # inference mode
    print(f" Loaded model: {MODEL_IN}  |  device={dev.type}", flush=True)

    # -- Pull a handful of held-out test images ----------------------------
    ds = load_dataset("uoft-cs/cifar10")
    test_full = ds["test"]

    idx = list(range(len(test_full)))
    random.Random(SEED).shuffle(idx)
    idx = idx[:NUM_SHOW]

    # Keep the raw PIL images (for the optional grid) before transforming
    raw = test_full.select(idx)
    pil_images = [raw[i]["img"] for i in range(len(raw))]
    trues = [raw[i]["label"] for i in range(len(raw))]

    # Transform the same rows into normalized tensors for the model
    tds = raw.with_transform(apply_te)
    imgs = torch.stack([tds[i]["img"] for i in range(len(tds))]).to(dev)

    # -- Run the model -----------------------------------------------------
    with torch.no_grad():
        logits = model(imgs)
        preds = logits.argmax(1).cpu().tolist()

    # -- Print a clean per-sample table ------------------------------------
    print("-" * 70, flush=True)
    print(f" {'#':>2}  {'predicted':<12} {'actual':<12} {'result':<8}", flush=True)
    print("-" * 70, flush=True)
    correct = 0
    for i in range(NUM_SHOW):
        ok = preds[i] == trues[i]
        correct += int(ok)
        mark = "OK" if ok else "x  wrong"
        print(f" {i + 1:>2}  {CLASSES[preds[i]]:<12} {CLASSES[trues[i]]:<12} {mark:<8}", flush=True)
    print("-" * 70, flush=True)

    acc = correct / NUM_SHOW * 100
    print(f" Accuracy on these {NUM_SHOW} samples: {correct}/{NUM_SHOW} = {acc:.1f}%", flush=True)
    print("+" + "-" * 68 + "+", flush=True)

    # -- Optional: save a labelled image grid ------------------------------
    try:
        save_grid(pil_images, preds, trues)
        print(f" Saved labelled grid -> {os.path.abspath(IMG_OUT)}", flush=True)
    except Exception as e:
        print(f" (matplotlib grid skipped: {e})", flush=True)


if __name__ == "__main__":
    main()
