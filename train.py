import torch
import torch.nn as nn
import torch.optim as optim
from dataset import get_dataloaders
from model import CNN


def train_epoch(model, train_loader, loss_fn, optimizer):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for inputs, targets in train_loader:
        targets = targets.squeeze().long()

        optimizer.zero_grad()

        outputs = model(inputs)

        loss = loss_fn(outputs, targets)
        loss.backward()

        optimizer.step()

        running_loss += loss.item() * inputs.size(0)
        _, predicted = outputs.max(1)
        total += targets.size(0)
        correct += predicted.eq(targets).sum().item()

    epoch_loss = running_loss / total
    epoch_acc = correct / total

    return epoch_loss, epoch_acc