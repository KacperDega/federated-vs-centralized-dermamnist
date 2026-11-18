"""pytorchexample: A Flower / PyTorch app."""

import torch
from torch.utils.data import DataLoader, Subset
from dataset import get_train_dataset, get_dataloaders
from fedlab.utils.dataset.partition import VisionPartitioner
import numpy as np

train_dataset = None
_partitioner = None
_partitioner_key = None

def load_data(partition_id: int, num_partitions: int, batch_size: int,
              partition: str = "noniid-labeldir", dir_alpha: float = 0.5):
    """Zwraca (trainloader, None): klient trenuje na CAŁEJ swojej partycji."""
    global train_dataset, _partitioner, _partitioner_key

    if train_dataset is None:
        train_dataset = get_train_dataset(download=True)

    key = (num_partitions, partition, dir_alpha)
    if _partitioner is None or _partitioner_key != key:
        labels = np.asarray(train_dataset.labels).reshape(-1)
        _partitioner = VisionPartitioner(
            targets=labels,
            num_clients=num_partitions,
            partition=partition,
            dir_alpha=dir_alpha,
            seed=42,
        )
        _partitioner.dataset = train_dataset
        _partitioner_key = key

    indices = _partitioner[partition_id]
    
    trainloader = DataLoader(Subset(train_dataset, indices),
                             batch_size=batch_size, shuffle=True)

    return trainloader, None


def load_centralized_dataset():
    """Load test set and return dataloader."""
    # Load entire test set
    _, _, test_loader, _ = get_dataloaders(batch_size=128, download=True)
    
    return test_loader

def load_global_val():
    """Load global validation set loader."""
    _, val_loader, _, _ = get_dataloaders(batch_size=128, download=True)
    return val_loader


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
