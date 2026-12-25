"""
Step 3b. Train the small neural net.

This is the model we will later copy into federated learning.
FedAvg averages neural net weights, so we need this one, not sklearn.

Called by: run_one_dataset.py
The net class itself is in ids_net.py
"""

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from ids_net import HIDDEN_1, HIDDEN_2, SmallIDSNet

SEED = 42
EPOCHS = 10
BATCH = 2048
LR = 0.001


def train_neural_net(x_train, y_train, weights):
    print("Step 3b. Training the small neural net...")
    print("  layers:", x_train.shape[1], "->", HIDDEN_1, "->", HIDDEN_2, "-> 2")
    print("  epochs:", EPOCHS, " batch:", BATCH, " lr:", LR)

    torch.manual_seed(SEED)
    np.random.seed(SEED)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("  using:", device)

    model = SmallIDSNet(x_train.shape[1]).to(device)
    loss_fn = nn.CrossEntropyLoss(
        weight=torch.tensor([weights[0], weights[1]], dtype=torch.float32, device=device)
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    data = TensorDataset(
        torch.from_numpy(np.ascontiguousarray(x_train)),
        torch.from_numpy(np.ascontiguousarray(y_train.astype(np.int64))),
    )
    loader = DataLoader(data, batch_size=BATCH, shuffle=True)

    model.train()
    for epoch in range(1, EPOCHS + 1):
        total = 0.0
        seen = 0
        for features, labels in loader:
            features = features.to(device)
            labels = labels.to(device)
            optimizer.zero_grad()
            loss = loss_fn(model(features), labels)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(labels)
            seen += len(labels)
        print("  epoch %02d/%d  loss %.4f" % (epoch, EPOCHS, total / seen))

    model.eval()
    return model, device


def predict_neural_net(model, device, x):
    labels, _probs = predict_with_probs(model, device, x)
    return labels


def predict_with_probs(model, device, x):
    """Returns predicted class AND the attack probability (for the alert page)."""
    model.eval()
    labels = []
    probs = []
    with torch.no_grad():
        start = 0
        while start < len(x):
            end = start + BATCH
            batch = torch.from_numpy(np.ascontiguousarray(x[start:end]))
            logits = model(batch.to(device))
            chance = torch.softmax(logits, dim=1)
            labels.append(chance.argmax(dim=1).cpu().numpy())
            probs.append(chance[:, 1].cpu().numpy())
            start = end
    return np.concatenate(labels), np.concatenate(probs)
