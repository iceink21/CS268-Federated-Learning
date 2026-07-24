"""Model training and CIFAR-10 data loading utilities."""

from __future__ import annotations

import random

import torch
from datasets import load_dataset
from flwr_datasets import FederatedDataset
from flwr_datasets.partitioner import IidPartitioner
from torch import nn
from torch.utils.data import DataLoader
from torchvision.transforms import (
    Compose,
    Normalize,
    RandomCrop,
    RandomHorizontalFlip,
    ToTensor,
)

from pytorchexample.model import CIFAR10_MEAN, CIFAR10_STD, Net

train_transforms = Compose(
    [
        RandomCrop(32, padding=4),
        RandomHorizontalFlip(),
        ToTensor(),
        Normalize(CIFAR10_MEAN, CIFAR10_STD),
    ]
)

test_transforms = Compose(
    [
        ToTensor(),
        Normalize(CIFAR10_MEAN, CIFAR10_STD),
    ]
)

_federated_datasets: dict[int, FederatedDataset] = {}


def seed_everything(seed: int) -> None:
    """Seed the common random number generators used by this project."""

    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _apply_train(batch):
    batch["img"] = [train_transforms(img) for img in batch["img"]]
    return batch


def _apply_test(batch):
    batch["img"] = [test_transforms(img) for img in batch["img"]]
    return batch


def load_data(
    partition_id: int,
    num_partitions: int,
    batch_size: int,
    seed: int = 42,
    max_train_samples: int = 0,
    max_validation_samples: int = 0,
):
    """Load one IID CIFAR-10 partition and split it into train/validation sets."""

    if num_partitions not in _federated_datasets:
        partitioner = IidPartitioner(num_partitions=num_partitions)
        _federated_datasets[num_partitions] = FederatedDataset(
            dataset="uoft-cs/cifar10",
            partitioners={"train": partitioner},
        )

    partition = _federated_datasets[num_partitions].load_partition(partition_id)
    split = partition.train_test_split(test_size=0.2, seed=seed)
    if max_train_samples > 0:
        split["train"] = split["train"].select(
            range(min(max_train_samples, len(split["train"])))
        )
    if max_validation_samples > 0:
        split["test"] = split["test"].select(
            range(min(max_validation_samples, len(split["test"])))
        )

    generator = torch.Generator().manual_seed(seed + partition_id)
    trainloader = DataLoader(
        split["train"].with_transform(_apply_train),
        batch_size=batch_size,
        shuffle=True,
        generator=generator,
    )
    testloader = DataLoader(
        split["test"].with_transform(_apply_test),
        batch_size=batch_size,
        shuffle=False,
    )
    return trainloader, testloader


def load_centralized_dataset(batch_size: int = 128, max_samples: int = 0):
    """Load the complete CIFAR-10 test set for global evaluation."""

    test_dataset = load_dataset("uoft-cs/cifar10", split="test")
    if max_samples > 0:
        test_dataset = test_dataset.select(range(min(max_samples, len(test_dataset))))
    dataset = test_dataset.with_transform(_apply_test)
    return DataLoader(dataset, batch_size=batch_size, shuffle=False)


def train(net, trainloader, epochs: int, lr: float, device: torch.device) -> float:
    """Train the model on one client's local dataset."""

    if epochs <= 0:
        raise ValueError("epochs must be greater than zero")
    if len(trainloader) == 0:
        raise ValueError("trainloader is empty")

    net.to(device)
    net.train()
    criterion = nn.CrossEntropyLoss().to(device)
    optimizer = torch.optim.SGD(
        net.parameters(), lr=lr, momentum=0.9, weight_decay=5e-4
    )

    running_loss = 0.0
    for _ in range(epochs):
        for batch in trainloader:
            images = batch["img"].to(device)
            labels = batch["label"].to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(net(images), labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

    return running_loss / (epochs * len(trainloader))


@torch.no_grad()
def test(net, testloader, device: torch.device) -> tuple[float, float]:
    """Evaluate the model without updating Dropout or BatchNorm state."""

    if len(testloader) == 0:
        raise ValueError("testloader is empty")

    net.to(device)
    net.eval()
    criterion = nn.CrossEntropyLoss().to(device)
    correct = 0
    total_loss = 0.0

    for batch in testloader:
        images = batch["img"].to(device)
        labels = batch["label"].to(device)
        outputs = net(images)
        total_loss += criterion(outputs, labels).item()
        correct += (outputs.argmax(dim=1) == labels).sum().item()

    accuracy = correct / len(testloader.dataset)
    average_loss = total_loss / len(testloader)
    return average_loss, accuracy


__all__ = [
    "Net",
    "load_centralized_dataset",
    "load_data",
    "seed_everything",
    "test",
    "train",
]
