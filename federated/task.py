"""pytorchexample: A Flower / PyTorch app."""

import torch
from torch.utils.data import DataLoader, Subset
from dataset import get_train_dataset, get_dataloaders
from fedlab.utils.dataset.partition import VisionPartitioner
import numpy as np

train_dataset = None
fds = None  # Cache FederatedDataset

def load_data(partition_id: int, num_partitions: int, batch_size: int):
    """Load partition data."""
    # Only initialize `FederatedDataset` once
    global train_dataset, fds

    if train_dataset is None:
        train_dataset = get_train_dataset(download=True)

    if fds is None:
        labels = np.asarray(train_dataset.labels).reshape(-1)

        partitioner = VisionPartitioner(
            targets=labels,
            num_clients=num_partitions,
            partition="noniid-labeldir",
            dir_alpha=0.5,
            seed=42,
        )
        partitioner.dataset = train_dataset
        fds = partitioner


    indices = fds[partition_id]

    partition = Subset(train_dataset, indices)

    # Divide data on each node: 80% train, 20% test
    train_len = int(0.8 * len(partition))
    val_len = len(partition) - train_len
    local_train, local_val = torch.utils.data.random_split(
        partition,
        [train_len, val_len],
        generator=torch.Generator().manual_seed(42 + partition_id)
    )

    # Construct dataloaders
    trainloader = DataLoader(local_train, batch_size=batch_size, shuffle=True)
    valloader = DataLoader(local_val, batch_size=batch_size)

    return trainloader, valloader


def load_centralized_dataset():
    """Load test set and return dataloader."""
    # Load entire test set
    _, _, test_loader, _ = get_dataloaders(batch_size=128, download=True)
    
    return test_loader


def train(net, trainloader, epochs, lr, device):
    """Train the model on the training set."""
    net.to(device)  # move model to GPU if available
    criterion = torch.nn.CrossEntropyLoss().to(device)
    optimizer = torch.optim.SGD(net.parameters(), lr=lr, momentum=0.9)

    net.train()

    running_loss = 0.0
    total_batches = 0

    for _ in range(epochs):
        for images, labels in trainloader:
            images = images.to(device)
            labels = labels.to(device).view(-1).long()

            optimizer.zero_grad()
            loss = criterion(net(images), labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            total_batches += 1

    avg_trainloss = running_loss / max(1, total_batches)
    return avg_trainloss


def test(net, testloader, device):
    """Validate the model on the test set."""
    net.to(device)
    criterion = torch.nn.CrossEntropyLoss()

    correct, loss = 0, 0.0
    total = 0

    net.eval()
    with torch.no_grad():
        for images, labels in testloader:
            images = images.to(device)
            labels = labels.to(device).squeeze().long()
            
            outputs = net(images)
            loss += criterion(outputs, labels).item()
            _, predicted = outputs.max(1)
            correct += predicted.eq(labels).sum().item()
            total += labels.size(0)

    accuracy = correct / max(1, total)
    loss = loss / max(1, len(testloader))

    return loss, accuracy
