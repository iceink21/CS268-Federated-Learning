"""
FL simulation with a lightweight CNN for report comparison.
Produces per-round accuracy for inclusion in the FL report.

Usage:
    source .venv/bin/activate      # or your own virtualenv
    cd CS268-Federated-Learning
    python fl_cnn_simulate.py
"""
import json
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

MEAN = (0.4914, 0.4822, 0.4465)
STD  = (0.2023, 0.1994, 0.2010)

train_tf = transforms.Compose([
    transforms.RandomCrop(32, padding=4),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])
test_tf = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])


class SimpleCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.MaxPool2d(2), nn.Dropout2d(0.2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.MaxPool2d(2), nn.Dropout2d(0.3),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.MaxPool2d(2), nn.Dropout2d(0.4),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 256), nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(256, 10),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def get_partition(pid, n_parts, batch=64):
    full = datasets.CIFAR10("~/.cache/cifar10", train=True, download=True, transform=train_tf)
    size = len(full) // n_parts
    idx  = list(range(pid * size, (pid+1) * size if pid < n_parts-1 else len(full)))
    cut  = int(0.2 * len(idx))
    tr = DataLoader(Subset(full, idx[cut:]), batch_size=batch, shuffle=True)
    val_full = datasets.CIFAR10("~/.cache/cifar10", train=True, download=False, transform=test_tf)
    vl = DataLoader(Subset(val_full, idx[:cut]), batch_size=batch)
    return tr, vl


def get_test_loader():
    ts = datasets.CIFAR10("~/.cache/cifar10", train=False, download=True, transform=test_tf)
    return DataLoader(ts, batch_size=256)


def local_train(model, loader, lr, epochs, device):
    model.train()
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=5e-4)
    crit = nn.CrossEntropyLoss()
    for _ in range(epochs):
        for imgs, labels in loader:
            imgs, labels = imgs.to(device), labels.to(device)
            opt.zero_grad()
            loss = crit(model(imgs), labels)
            loss.backward()
            opt.step()


def global_test(model, loader, device):
    model.to(device).train(False)
    crit = nn.CrossEntropyLoss()
    total_loss, correct = 0.0, 0
    with torch.no_grad():
        for imgs, labels in loader:
            imgs, labels = imgs.to(device), labels.to(device)
            out = model(imgs)
            total_loss += crit(out, labels).item()
            correct += (out.argmax(1) == labels).sum().item()
    return total_loss / len(loader), correct / len(loader.dataset)


def fedavg(global_sd, client_sds, sizes):
    total = sum(sizes)
    agg = {}
    for k in global_sd:
        agg[k] = sum(sd[k].float() * (n / total) for sd, n in zip(client_sds, sizes))
    return agg


def main():
    N_CLIENTS = 5
    N_ROUNDS  = 10
    L_EPOCHS  = 2
    LR        = 0.05
    PATIENCE  = 3
    MIN_DELTA = 0.005
    device    = torch.device("cpu")

    print(f"FL-CNN | {N_ROUNDS} rounds, {N_CLIENTS} clients, lr={LR}, local_epochs={L_EPOCHS}")
    print(f"Early stopping | patience={PATIENCE}, min_delta={MIN_DELTA}\n")

    partitions  = [get_partition(i, N_CLIENTS) for i in range(N_CLIENTS)]
    test_loader = get_test_loader()

    global_model = SimpleCNN().to(device)
    results, best_acc, pat = [], 0.0, 0

    for r in range(1, N_ROUNDS + 1):
        client_sds, sizes = [], []
        for i in range(N_CLIENTS):
            c = SimpleCNN().to(device)
            c.load_state_dict(global_model.state_dict())
            tr, _ = partitions[i]
            local_train(c, tr, LR, L_EPOCHS, device)
            client_sds.append(c.state_dict())
            sizes.append(len(tr.dataset))
        global_model.load_state_dict(fedavg(global_model.state_dict(), client_sds, sizes))
        loss, acc = global_test(global_model, test_loader, device)
        improved  = acc > best_acc + MIN_DELTA
        if improved:
            best_acc, pat = acc, 0
            flag = "improved"
        else:
            pat += 1
            flag = f"no improvement {pat}/{PATIENCE}"
        print(f"Round {r:2d}/{N_ROUNDS}  loss={loss:.4f}  acc={acc*100:.2f}%  {flag}")
        results.append({"round": r, "loss": round(loss,4), "acc_pct": round(acc*100,2),
                        "patience": pat, "early_stop": pat >= PATIENCE})
        if pat >= PATIENCE:
            print(f"\nEarly stopping triggered at round {r}. Best: {best_acc*100:.2f}%")
            break

    with open("fl_cnn_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved -> fl_cnn_results.json")
    print(f"\n{'Round':>5}  {'Loss':>8}  {'Accuracy':>10}")
    for row in results:
        stop = " <- STOP" if row["early_stop"] else ""
        print(f"{row['round']:>5}  {row['loss']:>8.4f}  {row['acc_pct']:>9.2f}%{stop}")


if __name__ == "__main__":
    main()
