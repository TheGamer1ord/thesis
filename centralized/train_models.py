"""
Step 3 of the centralized detector.

Called by:  run_centralized.py
Reads:      X_train and y_train from prepare_data.py
Produces:   a fitted logistic regression model
            a fitted small neural net
Next step:  score_models.py calls predict_logistic() and predict_neural_net()
            on the test matrix

Two models are trained on purpose.
  Logistic regression is the simple baseline. If the neural net cannot
  beat it, the neural net is not ready to be the federated model.
  The neural net is the model the later federated chapter will copy,
  because FedAvg averages neural-net weights. It cannot average a
  logistic regression fitted by scikit-learn in the same way.

Hyperparameters below were chosen before looking at the test score
and then left alone. Epochs, width, and learning rate are not picked
by whichever run scored highest on the test file.
"""

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


RANDOM_SEED = 42
EPOCHS = 10
BATCH_SIZE = 2048
LEARNING_RATE = 1e-3
HIDDEN_LAYER_1 = 64
HIDDEN_LAYER_2 = 32


class SmallIDSNet(nn.Module):
    """Two hidden layers. Input width depends on the encoded features."""

    def __init__(self, input_dim):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_dim, HIDDEN_LAYER_1),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(HIDDEN_LAYER_1, HIDDEN_LAYER_2),
            nn.ReLU(),
            nn.Linear(HIDDEN_LAYER_2, 2),
        )

    def forward(self, features):
        return self.layers(features)


def class_weights(y_train):
    """
    Balanced weights: total / (2 * count of that class).
    The same numbers are given to both models.
    """
    total = len(y_train)
    benign = max(int((y_train == 0).sum()), 1)
    attack = max(int((y_train == 1).sum()), 1)
    weights = {
        0: total / (2.0 * benign),
        1: total / (2.0 * attack),
    }
    print(
        f"  class weights from the training file: "
        f"benign {weights[0]:.3f}, attack {weights[1]:.3f}"
    )
    print("  The smaller class gets the larger weight.")
    return weights


def train_logistic_regression(X_train, y_train, weights):
    """Step 3a. Simple baseline."""
    print("Step 3a. Training logistic regression on the full training file.")
    # scikit-learn expects 64-bit floats. The neural net keeps 32-bit floats.
    # saga was still moving after 200 steps on this file, so the baseline
    # uses lbfgs, which settles on the scaled features.
    X_train = np.asarray(X_train, dtype=np.float64)
    model = LogisticRegression(
        class_weight=weights,
        solver="lbfgs",
        max_iter=500,
        random_state=RANDOM_SEED,
    )
    model.fit(X_train, y_train)
    print(f"  solver finished in {model.n_iter_[0]} iterations.")
    return model


def predict_logistic(model, features):
    return model.predict(features)


def train_neural_net(X_train, y_train, weights):
    """Step 3b. The model that will be reused in the federated chapter."""
    print("Step 3b. Training the small neural net.")
    print(f"  layers: {X_train.shape[1]} -> {HIDDEN_LAYER_1} -> {HIDDEN_LAYER_2} -> 2")
    print(f"  epochs: {EPOCHS}, batch size: {BATCH_SIZE}, learning rate: {LEARNING_RATE}")

    torch.manual_seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  training on: {device}")

    model = SmallIDSNet(X_train.shape[1]).to(device)
    loss_fn = nn.CrossEntropyLoss(
        weight=torch.tensor([weights[0], weights[1]], dtype=torch.float32, device=device)
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    dataset = TensorDataset(
        torch.from_numpy(np.ascontiguousarray(X_train)),
        torch.from_numpy(np.ascontiguousarray(y_train.astype(np.int64))),
    )
    # shuffle=True mixes the rows inside each epoch. The test file is never in here.
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

    model.train()
    for epoch in range(1, EPOCHS + 1):
        total_loss = 0.0
        seen = 0
        for features, labels in loader:
            features = features.to(device)
            labels = labels.to(device)
            optimizer.zero_grad()
            loss = loss_fn(model(features), labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(labels)
            seen += len(labels)
        print(f"  epoch {epoch:02d}/{EPOCHS}  training loss {total_loss / seen:.4f}")

    model.eval()
    return model, device


def predict_neural_net(model, device, features):
    """Run the net in batches so the whole test file is not one giant tensor."""
    model.eval()
    predictions = []
    with torch.no_grad():
        for start in range(0, len(features), BATCH_SIZE):
            batch = torch.from_numpy(np.ascontiguousarray(features[start:start + BATCH_SIZE]))
            logits = model(batch.to(device))
            predictions.append(logits.argmax(dim=1).cpu().numpy())
    return np.concatenate(predictions)
