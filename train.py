"""
TRAIN -- custom FedAvg (no FL library) on CIFAR-10, then SAVE the global model.

Five clients each train a small CNN on their OWN private slice of CIFAR-10.
Only model weights are shared and averaged (FedAvg); raw images never leave a client.
Global accuracy is printed climbing round by round, then the trained global model's
state_dict is saved to `fl_trained_model.pt` for predict.py to load.

RUN:
    source .venv/bin/activate      # or your own virtualenv
    cd CS268-Federated-Learning
    python train.py

Notes:
- Uses the HuggingFace-cached CIFAR-10 ("uoft-cs/cifar10"). No torchvision download.
- Scaled-down live demo (subset per client): climbs from ~10% to ~50-60%.
- Auto-selects device: MPS > CUDA > CPU. Everything is seeded for a repeatable climb.
- Saves ONLY fl_trained_model.pt -- never touches final_model.pt or any *_results.json.
"""

import os

# Guarantee no network on stage: CIFAR-10 is already in the HF cache, so run
# fully offline. Must be set BEFORE importing `datasets`.
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"

import random

import torch
import torch.nn as nn
import datasets
datasets.logging.set_verbosity_error()  # quiet the noisy warnings for a clean stage
from datasets import load_dataset
from torch.utils.data import DataLoader
from torchvision.transforms import Compose, Normalize, RandomCrop, RandomHorizontalFlip, ToTensor

# ---------------------------------------------------------------------------
# Config -- same knobs as fl_demo.py (tuned for a ~60-120s live run)
# ---------------------------------------------------------------------------
NUM_CLIENTS = 5          # 5 clients, each with private data
IMGS_PER_CLIENT = 2000   # training images per client
TEST_IMGS = 2000         # test subset for fast global scoring
ROUNDS = 10              # communication rounds
LOCAL_EPOCHS = 5         # local epochs per client per round
LR = 0.04
BATCH = 128
SEED = 42
MODEL_OUT = "fl_trained_model.pt"   # NEW file -- does not clobber final_model.pt

MEAN, STD = (0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)
tr_tf = Compose([RandomCrop(32, 4), RandomHorizontalFlip(), ToTensor(), Normalize(MEAN, STD)])
te_tf = Compose([ToTensor(), Normalize(MEAN, STD)])


def apply_tr(batch):
    batch["img"] = [tr_tf(x) for x in batch["img"]]
    return batch


def apply_te(batch):
    batch["img"] = [te_tf(x) for x in batch["img"]]
    return batch


def collate(x):
    return (torch.stack([b["img"] for b in x]),
            torch.tensor([b["label"] for b in x]))


# ---------------------------------------------------------------------------
# VGG-style CNN: 3 blocks (2 convs each) 64 -> 128 -> 256, then a
# 4096 -> 512 -> 10 classifier. Conv layers keep their bias.
# (same architecture as predict.py so the saved weights load cleanly there)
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


# ---------------------------------------------------------------------------
# Custom FedAvg: weighted average of client state_dicts by example count
# (no federated-learning library used)
# ---------------------------------------------------------------------------
def fedavg(global_sd, client_sds, sizes):
    total = sum(sizes)
    agg = {}
    for k in global_sd:
        agg[k] = sum(csd[k].float() * (n / total) for csd, n in zip(client_sds, sizes))
    return agg


def pick_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def bar(acc, width=12):
    """ASCII bar scaled to accuracy (0-100%)."""
    filled = int(round(acc * width))
    return "#" * filled + "." * (width - filled)


def test_accuracy(model, loader, n, dev):
    """Return accuracy of `model` on the held-out test subset."""
    model.train(False)  # inference mode
    correct = 0
    with torch.no_grad():
        for imgs, labels in loader:
            imgs, labels = imgs.to(dev), labels.to(dev)
            out = model(imgs)
            correct += (out.argmax(1) == labels).sum().item()
    return correct / n


def main():
    random.seed(SEED)
    torch.manual_seed(SEED)

    dev = pick_device()

    # -- Banner ------------------------------------------------------------
    print("+" + "-" * 68 + "+", flush=True)
    print("|" + " FEDERATED LEARNING -- TRAINING ".center(68) + "|", flush=True)
    print("|" + " 5 clients train on their OWN private data --".center(68) + "|", flush=True)
    print("|" + " only model weights are shared, never raw data. ".center(68) + "|", flush=True)
    print("+" + "-" * 68 + "+", flush=True)

    # -- Load CIFAR-10 from HuggingFace cache (no download) ----------------
    ds = load_dataset("uoft-cs/cifar10")
    train_full = ds["train"]
    test_full = ds["test"]

    # Test subset (shuffled, fixed seed) for fast global scoring
    test_idx = list(range(len(test_full)))
    random.Random(SEED).shuffle(test_idx)
    test_idx = test_idx[:TEST_IMGS]
    test_ds = test_full.select(test_idx).with_transform(apply_te)
    test_loader = DataLoader(test_ds, batch_size=256, collate_fn=collate)

    # Partition training data into NUM_CLIENTS disjoint private slices (IID)
    all_idx = list(range(len(train_full)))
    random.Random(SEED).shuffle(all_idx)
    partitions = []
    for i in range(NUM_CLIENTS):
        start = i * IMGS_PER_CLIENT
        idx = all_idx[start:start + IMGS_PER_CLIENT]
        sub = train_full.select(idx).with_transform(apply_tr)
        loader = DataLoader(sub, batch_size=BATCH, shuffle=True, collate_fn=collate)
        partitions.append((loader, len(idx)))

    # -- Setup summary -----------------------------------------------------
    print(f" Setup: {NUM_CLIENTS} clients | {IMGS_PER_CLIENT} imgs/client | "
          f"{LOCAL_EPOCHS} local epoch(s) | {ROUNDS} rounds | device={dev.type}", flush=True)
    print(f" Test set for global scoring: {TEST_IMGS} images (held out, never trained on)", flush=True)
    print("-" * 70, flush=True)

    global_model = CNN().to(dev)
    crit = nn.CrossEntropyLoss()
    best = 0.0

    # Round 0: score the UNTRAINED (random-init) global model -- the ~10% baseline
    acc0 = test_accuracy(global_model, test_loader, len(test_ds), dev)
    best = acc0
    prev_acc = acc0
    print(f" Round  0/{ROUNDS}  loss= ----  "
          f"Global Acc {acc0 * 100:5.1f}%  [{bar(acc0)}]  (random init)", flush=True)

    for r in range(1, ROUNDS + 1):
        client_sds, sizes, round_loss = [], [], 0.0

        # Each client trains locally on its OWN data, starting from global weights
        for loader, n_samples in partitions:
            client = CNN().to(dev)
            client.load_state_dict(global_model.state_dict())
            client.train()
            opt = torch.optim.SGD(client.parameters(), lr=LR, momentum=0.9, weight_decay=5e-4)
            for _ in range(LOCAL_EPOCHS):
                for imgs, labels in loader:
                    imgs, labels = imgs.to(dev), labels.to(dev)
                    opt.zero_grad()
                    loss = crit(client(imgs), labels)
                    loss.backward()
                    opt.step()
                    round_loss += loss.item()
            client_sds.append(client.state_dict())
            sizes.append(n_samples)

        # Server aggregates client weights (custom FedAvg) -- raw data never sent
        global_model.load_state_dict(fedavg(global_model.state_dict(), client_sds, sizes))

        # Score the new global model on the held-out test subset
        acc = test_accuracy(global_model, test_loader, len(test_ds), dev)
        avg_loss = round_loss / (NUM_CLIENTS * LOCAL_EPOCHS * len(partitions[0][0]))

        # Gain marker vs previous round
        gain = (acc - prev_acc) * 100
        marker = f"  ^ +{gain:.1f} pts" if gain >= 0 else f"  v {gain:.1f} pts"
        prev_acc = acc
        best = max(best, acc)

        print(f" Round {r}/{ROUNDS}  loss={avg_loss:.3f}  "
              f"Global Acc {acc * 100:5.1f}%  [{bar(acc)}]{marker}", flush=True)

    # -- Closing summary ---------------------------------------------------
    print("-" * 70, flush=True)
    print(f" PEAK global accuracy: {best * 100:.1f}%  "
          f"(from ~10% random start, in {ROUNDS} rounds)", flush=True)
    print(" Raw data NEVER left any client -- only model weights were shared.", flush=True)
    print("+" + "-" * 68 + "+", flush=True)

    # -- Save the trained global model for predict.py ----------------------
    torch.save(global_model.state_dict(), MODEL_OUT)
    print(f" Saved trained global model -> {os.path.abspath(MODEL_OUT)}", flush=True)


if __name__ == "__main__":
    main()
