import torch
import torch.nn as nn
import torch.optim as optim
from dataset import get_dataloaders


def train_epoch(model, train_loader, loss_fn, optimizer, device):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for inputs, targets in train_loader:
        inputs = inputs.to(device)
        targets = targets.to(device).view(-1).long()

        optimizer.zero_grad()
        outputs = model(inputs)
        loss = loss_fn(outputs, targets)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * inputs.size(0)
        _, predicted = outputs.max(1)
        total += targets.size(0)
        correct += predicted.eq(targets).sum().item()

    return running_loss / max(1, total), correct / max(1, total)


def train(net, trainloader, epochs, lr, device, momentum=0.9, on_epoch_end=None):
    net.to(device)
    loss_fn = nn.CrossEntropyLoss().to(device)
    optimizer = optim.SGD(net.parameters(), lr=lr, momentum=momentum)

    total_loss = 0.0
    for epoch in range(1, epochs + 1):
        epoch_loss, epoch_acc = train_epoch(net, trainloader, loss_fn, optimizer, device)
        total_loss += epoch_loss
        if on_epoch_end is not None:
            on_epoch_end(epoch, epoch_loss, epoch_acc)

    return total_loss / max(1, epochs)