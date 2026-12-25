"""
The training loop that every dataset uses.

I wrote this once so I dont copy it into run_unsw, run_cicids2017
and run_ton_iot.

What it does:
    1. train logistic regression     (train_logistic.py)
    2. train the small neural net    (train_neural_net.py)
    3. score both on the test split  (score_models.py)
    4. save models + csv + chart
"""

from pathlib import Path

import joblib
import pandas as pd
import torch

import score_models
from train_logistic import make_class_weights, predict_logistic, train_logistic
from train_neural_net import predict_neural_net, train_neural_net


def run_one_dataset(name, prepared, results_folder):
    results_folder = Path(results_folder)
    results_folder.mkdir(parents=True, exist_ok=True)

    x_train = prepared["X_train"]
    y_train = prepared["y_train"]
    x_test = prepared["X_test"]
    y_test = prepared["y_test"]

    print()
    print("==========", name, "==========")

    weights = make_class_weights(y_train)
    logistic = train_logistic(x_train, y_train, weights)
    print()
    net, device = train_neural_net(x_train, y_train, weights)
    print()

    print("Step 4. Score both models on the test split")
    log_pred = predict_logistic(logistic, x_test)
    net_pred = predict_neural_net(net, device, x_test)

    rows = [
        score_models.score_one_model("logistic regression", y_test, log_pred),
        score_models.score_one_model("small neural net", y_test, net_pred),
    ]

    train_counts = score_models.attack_category_counts(prepared["attack_cat_train"])
    test_counts = score_models.attack_category_counts(prepared["attack_cat_test"])
    print("Attack names in the test split (NOT given to the model):")
    print(test_counts.to_string(index=False))
    print()

    score_models.save_results(
        rows,
        train_counts,
        test_counts,
        results_folder,
        feature_count=x_train.shape[1],
        dataset_name=name,
        split_note=prepared["split_note"],
    )

    joblib.dump(logistic, results_folder / "logistic_regression.joblib")
    joblib.dump(prepared["preprocess"], results_folder / "preprocess.joblib")
    torch.save(net.state_dict(), results_folder / "small_ids_net.pt")
    print("  saved models in", results_folder)

    table = pd.DataFrame(rows)
    table.insert(0, "dataset", name)
    return table
