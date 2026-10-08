# https://github.com/PRIS-CV/Fine-Grained-or-Not/blob/main/air/Airs_ours_resnet.py
from __future__ import print_function
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[3]))

import torch
import torch.nn as nn

use_cuda = torch.cuda.is_available()
device = torch.device("cuda" if use_cuda else "cpu")

def evaluate(epoch,net,testloader):

    net.eval()
    running_loss = 0

    levels = ["order", "family", "genus", "species"]
    correct = {level: 0 for level in levels}
    total = {level: 0 for level in levels}

    criterion = nn.CrossEntropyLoss()

    for inputs, targets in testloader:
        with torch.no_grad():
            inputs = inputs.to(device)
            targets = {
                level: target.to(device)
                for level, target in targets.items()
            }

            preds = net(inputs)
            losses = {
                level: criterion(preds[level], targets[level])
                for level in levels
            }

            loss = torch.stack(list(losses.values())).sum()

            running_loss += loss.item()

            for level in levels:
                predicted = preds[level].argmax(dim=1)

                total[level] += targets[level].size(0)
                correct[level] += (
                    predicted == targets[level]
                ).sum().item()        

    accuracies = {
        level: 100.*correct[level]/total[level]
        for level in levels
    }

    test_loss = running_loss / len(testloader)

    print(
        f"Epoch {epoch}: "
        f"order_acc={accuracies['order']:.2f}, "
        f"family_acc={accuracies['family']:.2f}, "
        f"genus_acc={accuracies['genus']:.2f}, "
        f"species_acc={accuracies['species']:.2f}, "
        f"loss={test_loss:.4f}"
    )
    return accuracies, test_loss