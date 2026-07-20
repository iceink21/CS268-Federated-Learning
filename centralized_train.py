"""
Centralized CNN training on CIFAR-10 with early stopping.
Same VGG-style CNN as Flower FL experiment (apples-to-apples).

Max epochs: 100   Early stopping patience: 7   Min delta: 0.001
"""
import json, torch, torch.nn as nn
from datasets import load_dataset
from torch.utils.data import DataLoader
from torchvision.transforms import (
    Compose, Normalize, RandomCrop, RandomHorizontalFlip,
    RandomRotation, ColorJitter, ToTensor,
)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

MEAN, STD = (0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)

train_tf = Compose([
    RandomCrop(32, padding=4),
    RandomHorizontalFlip(),
    RandomRotation(15),
    ColorJitter(brightness=0.2, contrast=0.2),
    ToTensor(),
    Normalize(MEAN, STD),
])
test_tf = Compose([ToTensor(), Normalize(MEAN, STD)])

def apply_tr(b): b["img"] = [train_tf(x) for x in b["img"]]; return b
def apply_te(b): b["img"] = [test_tf(x)  for x in b["img"]]; return b

def collate(batch):
    return (torch.stack([b["img"] for b in batch]),
            torch.tensor([b["label"] for b in batch]))

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        def block(i, o):
            return nn.Sequential(
                nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(True),
                nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(True),
                nn.MaxPool2d(2))
        self.features = nn.Sequential(block(3,64), block(64,128), block(128,256))
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Dropout(0.5),
            nn.Linear(256*4*4, 512), nn.ReLU(True), nn.Dropout(0.5),
            nn.Linear(512, 10))
    def forward(self, x): return self.classifier(self.features(x))

def main():
    MAX_EPOCHS = 100
    PATIENCE   = 7
    MIN_DELTA  = 0.001
    LR         = 0.05
    BATCH      = 64
    device     = torch.device("cpu")

    print(f"Centralized CNN | max_epochs={MAX_EPOCHS} patience={PATIENCE} lr={LR}", flush=True)

    ds = load_dataset("uoft-cs/cifar10")
    train_loader = DataLoader(
        ds["train"].with_transform(apply_tr), batch_size=BATCH,
        shuffle=True, collate_fn=collate)
    test_loader  = DataLoader(
        ds["test"].with_transform(apply_te),  batch_size=256, collate_fn=collate)

    model     = CNN().to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = torch.optim.SGD(model.parameters(), lr=LR, momentum=0.9, weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=MAX_EPOCHS)

    results  = []
    best_acc = 0.0
    pat_ctr  = 0
    best_state = None

    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        train_loss = 0.0
        for imgs, labels in train_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = criterion(model(imgs), labels)
            loss.backward(); optimizer.step()
            train_loss += loss.item()
        scheduler.step()
        train_loss /= len(train_loader)

        model.eval()
        test_loss, correct = 0.0, 0
        with torch.no_grad():
            for imgs, labels in test_loader:
                imgs, labels = imgs.to(device), labels.to(device)
                out = model(imgs)
                test_loss += criterion(out, labels).item()
                correct   += (out.argmax(1) == labels).sum().item()
        test_loss /= len(test_loader)
        acc = correct / len(ds["test"])

        improved = acc > best_acc + MIN_DELTA
        if improved:
            best_acc   = acc
            pat_ctr    = 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            flag = "improved ✓"
        else:
            pat_ctr += 1
            flag = f"no improve {pat_ctr}/{PATIENCE}"

        cur_lr = scheduler.get_last_lr()[0]
        print(f"Epoch {epoch:3d}/{MAX_EPOCHS}  "
              f"train_loss={train_loss:.4f}  test_loss={test_loss:.4f}  "
              f"acc={acc*100:.2f}%  lr={cur_lr:.5f}  {flag}", flush=True)

        results.append({
            "epoch": epoch, "train_loss": round(train_loss,4),
            "test_loss": round(test_loss,4),
            "acc_pct": round(acc*100, 2),
            "lr": round(cur_lr, 6),
            "patience": pat_ctr,
            "early_stop": pat_ctr >= PATIENCE,
        })

        if pat_ctr >= PATIENCE:
            print(f"\nEarly stopping at epoch {epoch}. Best acc: {best_acc*100:.2f}%", flush=True)
            break

    # Restore best model
    if best_state:
        model.load_state_dict(best_state)
    torch.save(model.state_dict(), "best_centralized_model.pt")

    with open("centralized_results.json", "w") as f:
        json.dump(results, f, indent=2)

    # Plot
    epochs = [r["epoch"] for r in results]
    accs   = [r["acc_pct"] for r in results]
    losses = [r["test_loss"] for r in results]
    fig, ax1 = plt.subplots(figsize=(10, 5))
    ax2 = ax1.twinx()
    ax1.plot(epochs, accs,   "b-o", markersize=3, label="Test Accuracy (%)")
    ax2.plot(epochs, losses, "r-s", markersize=3, label="Test Loss")
    ax1.set_xlabel("Epoch"); ax1.set_ylabel("Accuracy (%)", color="b")
    ax2.set_ylabel("Loss", color="r")
    plt.title(f"Centralized CNN on CIFAR-10 (Best: {best_acc*100:.2f}%)")
    fig.tight_layout()
    plt.savefig("centralized_training_curve.png", dpi=150)
    plt.close()

    print(f"\nSaved centralized_results.json + centralized_training_curve.png")
    print(f"\n{'Epoch':>6}  {'TrainLoss':>10}  {'TestLoss':>9}  {'Acc%':>7}")
    for r in results[::5] + ([results[-1]] if results[-1] not in results[::5] else []):
        stop = " ← STOP" if r["early_stop"] else ""
        print(f"{r['epoch']:>6}  {r['train_loss']:>10.4f}  {r['test_loss']:>9.4f}  {r['acc_pct']:>6.2f}%{stop}")

if __name__ == "__main__":
    main()
