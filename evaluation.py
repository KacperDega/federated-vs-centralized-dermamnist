import torch
import torch.nn as nn
import numpy as np

def evaluate_model(model, data_loader, criterion):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    all_targets = []
    all_predictions = []
    all_probabilities = []

    with torch.no_grad():
        for inputs, targets in data_loader:
            targets = targets.squeeze().long()

            outputs = model(inputs)
            loss = criterion(outputs, targets)

            running_loss += loss.item() * inputs.size(0)
            
            probs = torch.softmax(outputs, dim=1)
            _, predicted = outputs.max(1)

            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()

            all_targets.extend(targets.numpy())
            all_predictions.extend(predicted.numpy())
            all_probabilities.extend(probs.numpy())

    total_loss = running_loss / total
    accuracy = correct / total

    return {
        "loss": total_loss,
        "accuracy": accuracy,
        "y_true": np.array(all_targets),
        "y_pred": np.array(all_predictions),
        "y_probs": np.array(all_probabilities)
    }


