"""
FL simulation — 30 rounds, 5 clients, with early stopping.
Same CNN arch as centralized_train.py for apples-to-apples comparison.
"""
import json, torch, torch.nn as nn
from datasets import load_dataset
from torch.utils.data import DataLoader
from torchvision.transforms import (
    Compose, Normalize, RandomCrop, RandomHorizontalFlip, ToTensor,
)

MEAN, STD = (0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)
train_tf = Compose([RandomCrop(32,4), RandomHorizontalFlip(), ToTensor(), Normalize(MEAN,STD)])
test_tf  = Compose([ToTensor(), Normalize(MEAN,STD)])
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

def fedavg(gs, css, sizes):
    total = sum(sizes); agg = {}
    for k in gs:
        agg[k] = sum(cs[k].float() * (n/total) for cs, n in zip(css, sizes))
    return agg

def main():
    N, R, E = 5, 30, 2
    LR, PAT, MIN_DELTA = 0.05, 5, 0.002
    device = torch.device("cpu")
    print(f"FL-CNN | {R} rounds {N} clients lr={LR} local_epochs={E} patience={PAT}", flush=True)

    ds = load_dataset("uoft-cs/cifar10")
    n_total   = len(ds["train"])
    part_size = n_total // N
    partitions = []
    for i in range(N):
        idx  = list(range(i*part_size, (i+1)*part_size if i < N-1 else n_total))
        part = ds["train"].select(idx).with_transform(apply_tr)
        loader = DataLoader(part, batch_size=64, shuffle=True, collate_fn=collate)
        partitions.append((loader, len(idx)))

    test_loader = DataLoader(ds["test"].with_transform(apply_te),
                             batch_size=256, collate_fn=collate)

    gm = CNN().to(device)
    criterion = nn.CrossEntropyLoss()
    results   = []
    best_acc  = 0.0
    pat_ctr   = 0
    best_state = None

    for r in range(1, R + 1):
        css, sizes = [], []
        for loader, n_samples in partitions:
            c = CNN().to(device); c.load_state_dict(gm.state_dict()); c.train()
            opt = torch.optim.SGD(c.parameters(), lr=LR, momentum=0.9, weight_decay=5e-4)
            for _ in range(E):
                for imgs, labels in loader:
                    imgs, labels = imgs.to(device), labels.to(device)
                    opt.zero_grad(); criterion(c(imgs), labels).backward(); opt.step()
            css.append(c.state_dict()); sizes.append(n_samples)
        gm.load_state_dict(fedavg(gm.state_dict(), css, sizes))

        gm.eval(); loss, correct = 0.0, 0
        with torch.no_grad():
            for imgs, labels in test_loader:
                imgs, labels = imgs.to(device), labels.to(device); out = gm(imgs)
                loss += criterion(out, labels).item()
                correct += (out.argmax(1) == labels).sum().item()
        loss /= len(test_loader); acc = correct / len(ds["test"])

        improved = acc > best_acc + MIN_DELTA
        if improved:
            best_acc   = acc; pat_ctr = 0
            best_state = {k: v.clone() for k, v in gm.state_dict().items()}
            flag = "improved ✓"
        else:
            pat_ctr += 1
            flag = f"no improve {pat_ctr}/{PAT}"

        print(f"Round {r:2d}/{R}  loss={loss:.4f}  acc={acc*100:.2f}%  {flag}", flush=True)
        results.append({"round": r, "loss": round(loss,4), "acc_pct": round(acc*100,2),
                        "patience": pat_ctr, "early_stop": pat_ctr >= PAT})
        if pat_ctr >= PAT:
            print(f"\nEarly stopping at round {r}. Best: {best_acc*100:.2f}%", flush=True)
            break

    if best_state: gm.load_state_dict(best_state)
    torch.save(gm.state_dict(), "best_fl_model.pt")
    with open("fl_long_results.json", "w") as f: json.dump(results, f, indent=2)
    print(f"\nSaved fl_long_results.json")
    print(f"\n{'Rnd':>4}  {'Loss':>7}  {'Acc%':>8}")
    for row in results:
        stop = " ← STOP" if row["early_stop"] else ""
        print(f"{row['round']:>4}  {row['loss']:>7.4f}  {row['acc_pct']:>7.2f}%{stop}")

if __name__ == "__main__":
    main()
