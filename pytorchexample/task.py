"""pytorchexample: A Flower / PyTorch app."""

import torch
import torch.nn as nn
from datasets import load_dataset
from flwr_datasets import FederatedDataset
from flwr_datasets.partitioner import IidPartitioner
from torch.utils.data import DataLoader
from torchvision.transforms import (
    Compose, Normalize, RandomCrop, RandomHorizontalFlip, ToTensor,
)

# CIFAR-10 channel mean/std (standard values)
_MEAN = (0.4914, 0.4822, 0.4465)
_STD  = (0.2023, 0.1994, 0.2010)

train_transforms = Compose([
    RandomCrop(32, padding=4),
    RandomHorizontalFlip(),
    ToTensor(),
    Normalize(_MEAN, _STD),
])

test_transforms = Compose([
    ToTensor(),
    Normalize(_MEAN, _STD),
])


def _conv_block(in_ch, out_ch):
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2, 2),
    )


class Net(nn.Module):
    """Simple VGG-style CNN for CIFAR-10 (32×32 → 3 conv blocks → FC).

    3-block architecture trained from scratch — matches the centralized
    Colab baseline so FL vs. centralised comparisons are apples-to-apples.
    """

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            _conv_block(3,   64),   # 32×32 → 16×16
            _conv_block(64,  128),  # 16×16 →  8×8
            _conv_block(128, 256),  #  8×8  →  4×4
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.5),
            nn.Linear(256 * 4 * 4, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(512, 10),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


fds = None  # Cache FederatedDataset


def _apply_train(batch):
    batch["img"] = [train_transforms(img) for img in batch["img"]]
    return batch


def _apply_test(batch):
    batch["img"] = [test_transforms(img) for img in batch["img"]]
    return batch


def load_data(partition_id: int, num_partitions: int, batch_size: int):
    """Load partition CIFAR-10 data with train augmentation."""
    global fds
    if fds is None:
        partitioner = IidPartitioner(num_partitions=num_partitions)
        fds = FederatedDataset(
            dataset="uoft-cs/cifar10",
            partitioners={"train": partitioner},
        )
    partition = fds.load_partition(partition_id)
    split = partition.train_test_split(test_size=0.2, seed=42)

    trainloader = DataLoader(
        split["train"].with_transform(_apply_train),
        batch_size=batch_size,
        shuffle=True,
    )
    testloader = DataLoader(
        split["test"].with_transform(_apply_test),
        batch_size=batch_size,
    )
    return trainloader, testloader


def load_centralized_dataset():
    """Load full CIFAR-10 test set for global evaluation."""
    test_dataset = load_dataset("uoft-cs/cifar10", split="test")
    dataset = test_dataset.with_format("torch").with_transform(_apply_test)
    return DataLoader(dataset, batch_size=128)


def train(net, trainloader, epochs, lr, device):
    """Train the model on the training set."""
    net.to(device)
    criterion = nn.CrossEntropyLoss().to(device)
    optimizer = torch.optim.SGD(
        net.parameters(), lr=lr, momentum=0.9, weight_decay=5e-4
    )
    net.train()
    running_loss = 0.0
    for _ in range(epochs):
        for batch in trainloader:
            images = batch["img"].to(device)
            labels = batch["label"].to(device)
            optimizer.zero_grad()
            loss = criterion(net(images), labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
    return running_loss / (epochs * len(trainloader))


def test(net, testloader, device):
    """Validate the model on the test set."""
    net.to(device)
    criterion = nn.CrossEntropyLoss()
    correct, loss = 0, 0.0
    with torch.no_grad():
        for batch in testloader:
            images = batch["img"].to(device)
            labels = batch["label"].to(device)
            outputs = net(images)
            loss += criterion(outputs, labels).item()
            correct += (torch.max(outputs.data, 1)[1] == labels).sum().item()
    accuracy = correct / len(testloader.dataset)
    loss = loss / len(testloader)
    return loss, accuracy
