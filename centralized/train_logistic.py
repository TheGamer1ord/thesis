"""
Step 3a. Logistic regression.

This is the simple baseline. If the neural net cannot beat this,
the neural net is not ready.

Called by: run_one_dataset.py
"""

import numpy as np
from sklearn.linear_model import LogisticRegression

SEED = 42


def make_class_weights(y_train):
    """
    Attacks and benign rows are not 50/50.
    The smaller class gets a bigger weight so the model does not
    just predict the common class every time.
    """
    total = len(y_train)
    n_benign = max(int((y_train == 0).sum()), 1)
    n_attack = max(int((y_train == 1).sum()), 1)
    weights = {
        0: total / (2.0 * n_benign),
        1: total / (2.0 * n_attack),
    }
    print("  class weights: benign %.3f, attack %.3f" % (weights[0], weights[1]))
    print("  (smaller class = bigger weight)")
    return weights


def train_logistic(x_train, y_train, weights):
    print("Step 3a. Training logistic regression...")
    # sklearn likes 64-bit floats
    x_train = np.asarray(x_train, dtype=np.float64)
    model = LogisticRegression(
        class_weight=weights,
        solver="lbfgs",
        max_iter=500,
        random_state=SEED,
    )
    model.fit(x_train, y_train)
    print("  done in", model.n_iter_[0], "iterations")
    return model


def predict_logistic(model, x):
    return model.predict(x)
