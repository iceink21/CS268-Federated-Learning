"""
PREDICT DEMO -- two-part live demo for the FedAvg-trained VGG model.

  PART A: report the REAL accuracy of the model on the FULL CIFAR-10 test set
          (all 10,000 held-out images) + a per-class breakdown.  This is the
          honest ~91% number -- unlike a 20-image sample, it does not swing.

  PART B: run the model on YOUR OWN images downloaded from the internet.
          Drop any .jpg/.png into  ./demo_images/  (next to this script) and this script
          resizes each to 32x32, predicts the class, and prints the model's
          confidence (softmax %).  A labelled grid is saved to demo_predictions.png.

On launch it shows a MENU to pick what to run (or pass the number as an
argument to skip the menu, e.g. `python predict_demo.py 1`):
    [1] Part A -- full test-set accuracy (10,000 images)
    [2] Part B -- predict my downloaded images (./demo_images)
    [3] Both A and B
    [4] Sample N random CIFAR test images (visual, with true label)

RUN:
    source .venv/bin/activate      # or your own virtualenv
    cd CS268-Federated-Learning
    python predict_demo.py          # shows the menu
    python predict_demo.py 3         # or jump straight to a mode

Notes:
- Loads best_fl_model.pt (6-conv VGG, ~91% on full test set), shipped in this repo.
- Uses the HuggingFace-cached CIFAR-10 ("uoft-cs/cifar10") for Part A. No download.
- Auto-selects device: MPS > CUDA > CPU.
- Part B reads from the `demo_images/` folder next to this script -- drop your
  own .jpg/.png files in there. Skipped gracefully (with instructions) if empty.
"""

import os

# Offline guard -- CIFAR-10 is already in the HF cache. Must precede `datasets`.
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"

import glob
import random
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F
import datasets
datasets.logging.set_verbosity_error()  # quiet the noisy warnings for a clean stage
from datasets import load_dataset
from PIL import Image
from torch.utils.data import DataLoader
from torchvision.transforms import Compose, Normalize, Resize, ToTensor

# ---------------------------------------------------------------------------
# Config -- must match training so the weights load and inputs align
# ---------------------------------------------------------------------------
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_IN = os.path.join(SCRIPT_DIR, "best_fl_model.pt")
DEMO_DIR = os.path.join(SCRIPT_DIR, "demo_images")   # drop your own images here
IMG_OUT = "demo_predictions.png"                     # labelled grid for Part B
IMG_OUT_SAMPLE = "sample_predictions.png"            # labelled grid for the sample mode
SAMPLE_N = 20                                        # images for the random-sample mode
SEED = 42

CLASSES = ["airplane", "automobile", "bird", "cat", "deer",
           "dog", "frog", "horse", "ship", "truck"]

MEAN, STD = (0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)
te_tf = Compose([ToTensor(), Normalize(MEAN, STD)])                    # CIFAR (already 32x32)
demo_tf = Compose([Resize((32, 32)), ToTensor(), Normalize(MEAN, STD)])  # web images -> 32x32


def apply_te(batch):
    batch["img"] = [te_tf(x) for x in batch["img"]]
    return batch


def collate(x):
    return (torch.stack([b["img"] for b in x]),
            torch.tensor([b["label"] for b in x]))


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


# ---------------------------------------------------------------------------
# PART A -- honest accuracy on the full 10,000-image test set
# ---------------------------------------------------------------------------
def score_full_testset(model, dev):
    print("+" + "-" * 68 + "+", flush=True)
    print("|" + " PART A -- ACCURACY ON THE FULL CIFAR-10 TEST SET ".center(68) + "|", flush=True)
    print("|" + " all 10,000 held-out images (never trained on) ".center(68) + "|", flush=True)
    print("+" + "-" * 68 + "+", flush=True)

    ds = load_dataset("uoft-cs/cifar10")["test"].with_transform(apply_te)
    loader = DataLoader(ds, batch_size=256, collate_fn=collate)

    n_class = len(CLASSES)
    per_correct = [0] * n_class
    per_total = [0] * n_class
    correct = 0

    with torch.no_grad():
        for imgs, labels in loader:
            imgs, labels = imgs.to(dev), labels.to(dev)
            preds = model(imgs).argmax(1)
            correct += (preds == labels).sum().item()
            for p, t in zip(preds.cpu().tolist(), labels.cpu().tolist()):
                per_total[t] += 1
                per_correct[t] += int(p == t)

    total = len(ds)
    acc = correct / total * 100

    print("-" * 70, flush=True)
    print(f" {'class':<12} {'correct/total':>14} {'accuracy':>10}", flush=True)
    print("-" * 70, flush=True)
    for i, name in enumerate(CLASSES):
        c, t = per_correct[i], per_total[i]
        print(f" {name:<12} {f'{c}/{t}':>14} {c / t * 100:>9.1f}%", flush=True)
    print("-" * 70, flush=True)
    print(f" OVERALL      {f'{correct}/{total}':>14} {acc:>9.2f}%", flush=True)
    print("+" + "-" * 68 + "+\n", flush=True)
    return acc


# ---------------------------------------------------------------------------
# PART B -- predict on your own downloaded images
# ---------------------------------------------------------------------------
def gather_images(folder):
    exts = ("*.jpg", "*.jpeg", "*.png", "*.webp", "*.bmp",
            "*.JPG", "*.JPEG", "*.PNG", "*.WEBP", "*.BMP")
    paths = []
    for e in exts:
        paths.extend(glob.glob(os.path.join(folder, e)))
    return sorted(set(paths))


def predict_downloaded(model, dev):
    print("+" + "-" * 68 + "+", flush=True)
    print("|" + " PART B -- PREDICT ON YOUR DOWNLOADED IMAGES ".center(68) + "|", flush=True)
    print("+" + "-" * 68 + "+", flush=True)
    print(f" Folder: {DEMO_DIR}", flush=True)

    paths = gather_images(DEMO_DIR)
    if not paths:
        print(" (no images found -- drop .jpg/.png files into the folder above,", flush=True)
        print("  then re-run.  CIFAR-10 knows: " + ", ".join(CLASSES) + ")", flush=True)
        print("+" + "-" * 68 + "+", flush=True)
        return

    pil_images, tensors, names = [], [], []
    for p in paths:
        try:
            img = Image.open(p).convert("RGB")
        except Exception as e:
            print(f" (skipped {os.path.basename(p)}: {e})", flush=True)
            continue
        pil_images.append(img)
        tensors.append(demo_tf(img))
        names.append(os.path.basename(p))

    if not tensors:
        print(" (no readable images)", flush=True)
        print("+" + "-" * 68 + "+", flush=True)
        return

    batch = torch.stack(tensors).to(dev)
    with torch.no_grad():
        probs = F.softmax(model(batch), dim=1)
        conf, preds = probs.max(1)
    preds = preds.cpu().tolist()
    conf = conf.cpu().tolist()

    print("-" * 70, flush=True)
    print(f" {'file':<26} {'prediction':<12} {'confidence':>10}", flush=True)
    print("-" * 70, flush=True)
    for name, p, c in zip(names, preds, conf):
        short = name if len(name) <= 25 else name[:22] + "..."
        print(f" {short:<26} {CLASSES[p]:<12} {c * 100:>9.1f}%", flush=True)
    print("-" * 70, flush=True)
    print(f" {len(names)} image(s) predicted", flush=True)
    print("+" + "-" * 68 + "+", flush=True)

    # Optional labelled grid
    try:
        save_grid(pil_images, preds, conf, names)
        print(f" Saved labelled grid -> {os.path.abspath(IMG_OUT)}", flush=True)
    except Exception as e:
        print(f" (matplotlib grid skipped: {e})", flush=True)


def save_grid(pil_images, preds, conf, names, titles=None, colors=None, out=IMG_OUT):
    import math
    import matplotlib
    matplotlib.use("Agg")  # headless backend
    import matplotlib.pyplot as plt

    n = len(pil_images)
    # Default title: "class  conf%" (used by Part B); sample mode passes its own.
    if titles is None:
        titles = [f"{CLASSES[preds[i]]}  {conf[i] * 100:.0f}%" for i in range(n)]
    if colors is None:
        colors = ["black"] * n

    cols = min(5, n)
    rows = math.ceil(n / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.2, rows * 2.4))
    axes = axes.flatten() if n > 1 else [axes]

    for i, ax in enumerate(axes):
        if i < n:
            ax.imshow(pil_images[i])
            ax.set_title(titles[i], fontsize=8, color=colors[i])
        ax.axis("off")

    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)


# ---------------------------------------------------------------------------
# MODE 4 -- sample N random CIFAR test images and show pred vs. true label
# ---------------------------------------------------------------------------
def sample_random(model, dev, n=SAMPLE_N):
    print("+" + "-" * 68 + "+", flush=True)
    print("|" + f" SAMPLE {n} RANDOM CIFAR TEST IMAGES ".center(68) + "|", flush=True)
    print("+" + "-" * 68 + "+", flush=True)

    test_full = load_dataset("uoft-cs/cifar10")["test"]
    idx = list(range(len(test_full)))
    random.Random(SEED).shuffle(idx)
    idx = idx[:n]

    raw = test_full.select(idx)
    pil_images = [raw[i]["img"] for i in range(len(raw))]
    trues = [raw[i]["label"] for i in range(len(raw))]

    tds = raw.with_transform(apply_te)
    imgs = torch.stack([tds[i]["img"] for i in range(len(tds))]).to(dev)
    with torch.no_grad():
        probs = F.softmax(model(imgs), dim=1)
        conf, preds = probs.max(1)
    preds = preds.cpu().tolist()
    conf = conf.cpu().tolist()

    print("-" * 70, flush=True)
    print(f" {'#':>2}  {'predicted':<12} {'actual':<12} {'conf':>6}  result", flush=True)
    print("-" * 70, flush=True)
    correct = 0
    for i in range(len(preds)):
        ok = preds[i] == trues[i]
        correct += int(ok)
        mark = "OK" if ok else "x wrong"
        print(f" {i + 1:>2}  {CLASSES[preds[i]]:<12} {CLASSES[trues[i]]:<12} "
              f"{conf[i] * 100:>5.0f}%  {mark}", flush=True)
    print("-" * 70, flush=True)
    print(f" {correct}/{len(preds)} correct on this random sample "
          f"(NOT the model's true accuracy -- see mode 1 for that)", flush=True)
    print("+" + "-" * 68 + "+", flush=True)

    titles = [f"{CLASSES[preds[i]]} ({conf[i] * 100:.0f}%)\ntrue: {CLASSES[trues[i]]}"
              for i in range(len(preds))]
    colors = ["green" if preds[i] == trues[i] else "red" for i in range(len(preds))]
    try:
        save_grid(pil_images, None, None, None, titles=titles, colors=colors,
                  out=IMG_OUT_SAMPLE)
        print(f" Saved labelled grid -> {os.path.abspath(IMG_OUT_SAMPLE)}", flush=True)
    except Exception as e:
        print(f" (matplotlib grid skipped: {e})", flush=True)


def load_model(dev):
    if not os.path.exists(MODEL_IN):
        print(f"ERROR: '{MODEL_IN}' not found.", file=sys.stderr)
        sys.exit(1)
    model = CNN().to(dev)
    model.load_state_dict(torch.load(MODEL_IN, map_location=dev))
    model.train(False)  # inference mode
    print(f" Loaded model: {MODEL_IN}  |  device={dev.type}\n", flush=True)
    return model


MENU = """\
+--------------------------------------------------------------------+
|                  FEDERATED MODEL -- DEMO MENU                       |
+--------------------------------------------------------------------+
  [1] Full test-set accuracy       (all 10,000 images -> ~91%)
  [2] Predict my downloaded images (./demo_images)
  [3] Both  (1 + 2)
  [4] Sample 20 random CIFAR test images (visual, pred vs. true)
  [q] Quit
+--------------------------------------------------------------------+"""


def run_mode(choice, model, dev):
    if choice == "1":
        score_full_testset(model, dev)
    elif choice == "2":
        predict_downloaded(model, dev)
    elif choice == "3":
        score_full_testset(model, dev)
        predict_downloaded(model, dev)
    elif choice == "4":
        sample_random(model, dev)
    else:
        return False
    return True


def main():
    dev = pick_device()

    # Accept the mode as a CLI arg to skip the menu (e.g. `python predict_demo.py 3`)
    if len(sys.argv) > 1:
        choice = sys.argv[1].strip().lower()
        model = load_model(dev)
        if not run_mode(choice, model, dev):
            print(f"Unknown mode '{choice}'. Valid: 1, 2, 3, 4.", file=sys.stderr)
            sys.exit(1)
        return

    # Interactive menu
    print(MENU, flush=True)
    try:
        choice = input(" Choose [1/2/3/4/q]: ").strip().lower()
    except (EOFError, KeyboardInterrupt):
        print()
        return
    if choice in ("q", "quit", "exit", ""):
        print(" Bye.", flush=True)
        return

    model = load_model(dev)
    if not run_mode(choice, model, dev):
        print(f" Unknown choice '{choice}'.", flush=True)


if __name__ == "__main__":
    main()
