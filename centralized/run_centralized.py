"""
Centralized intrusion detector.

This is stage 1 of the thesis. Nothing in this folder is federated.
The point of the run is a pair of scores on the official UNSW-NB15
test file: logistic regression, and a small neural net.

How the files connect
---------------------

    run_centralized.py          this file. It only calls the four steps in order.
            |
            | 1
            v
    download_data.py            gets the two CSV files
            |
            | paths of the two CSV files
            v
    prepare_data.py             cleans them into X_train, y_train, X_test, y_test
            |
            | X_train, y_train
            v
    train_models.py             fits logistic regression, then the neural net
            |
            | predictions on X_test
            v
    score_models.py             writes results/centralized_metrics.csv
                                and results/model_comparison.png

What is saved for the next chapter
----------------------------------
    results/small_ids_net.pt            the neural net weights
    results/logistic_regression.joblib  the baseline
    results/preprocess.joblib           the scaler and column lists
    results/centralized_metrics.csv     the numbers for the thesis table

Run it from the thesis folder, after the libraries are installed:

    .venv\\Scripts\\activate
    python centralized\\run_centralized.py
"""

import sys
from pathlib import Path


# This file lives in centralized/. The thesis folder is its parent.
THESIS_ROOT = Path(__file__).resolve().parent.parent
THIS_FOLDER = Path(__file__).resolve().parent
DATA_DIR = THESIS_ROOT / "data"
RESULTS_DIR = THESIS_ROOT / "results"

# So "import download_data" works even if the command is run from another folder.
sys.path.insert(0, str(THIS_FOLDER))


def check_libraries():
    missing = []
    for library in ("pandas", "numpy", "sklearn", "torch", "matplotlib", "joblib"):
        try:
            __import__(library)
        except ImportError:
            missing.append(library)
    if missing:
        print("These libraries are not installed:", ", ".join(missing))
        print("From the thesis folder, run:")
        print("  python -m venv .venv")
        print("  .venv\\Scripts\\activate")
        print("  pip install -r requirements.txt")
        raise SystemExit(1)


def main():
    check_libraries()

    import joblib
    import torch

    import download_data
    import prepare_data
    import score_models
    import train_models

    print("Centralized detector")
    print("Stage 1. One training file, one test file, no federation yet.")
    print()

    # Step 1. CSV files on disk.
    train_csv, test_csv = download_data.download_dataset(DATA_DIR)
    print()

    # Step 2. Matrices. y is the label. attack_cat is only for the counts.
    prepared = prepare_data.prepare_features(train_csv, test_csv)
    X_train = prepared["X_train"]
    y_train = prepared["y_train"]
    X_test = prepared["X_test"]
    y_test = prepared["y_test"]
    print()

    # Step 3. Same training rows, two models.
    weights = train_models.class_weights(y_train)
    logistic_model = train_models.train_logistic_regression(X_train, y_train, weights)
    print()
    neural_net, device = train_models.train_neural_net(X_train, y_train, weights)
    print()

    # Step 4. Both models are scored on the same test rows.
    print("Step 4. Scoring both models on the official test file.")
    logistic_predictions = train_models.predict_logistic(logistic_model, X_test)
    neural_predictions = train_models.predict_neural_net(neural_net, device, X_test)

    rows = [
        score_models.score_one_model("logistic regression", y_test, logistic_predictions),
        score_models.score_one_model("small neural net", y_test, neural_predictions),
    ]
    print()

    train_counts = score_models.attack_category_counts(prepared["attack_cat_train"])
    test_counts = score_models.attack_category_counts(prepared["attack_cat_test"])
    print("Attack names in the test file (not used as features):")
    print(test_counts.to_string(index=False))
    print()

    score_models.save_results(
        rows,
        train_counts,
        test_counts,
        RESULTS_DIR,
        feature_count=X_train.shape[1],
    )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(logistic_model, RESULTS_DIR / "logistic_regression.joblib")
    joblib.dump(prepared["preprocess"], RESULTS_DIR / "preprocess.joblib")
    torch.save(neural_net.state_dict(), RESULTS_DIR / "small_ids_net.pt")
    print(f"  {RESULTS_DIR / 'logistic_regression.joblib'}")
    print(f"  {RESULTS_DIR / 'preprocess.joblib'}")
    print(f"  {RESULTS_DIR / 'small_ids_net.pt'}")
    print()
    _print_comparison(rows)


def _print_comparison(rows):
    logistic = rows[0]
    network = rows[1]
    print("What this run is for")
    print("  The logistic regression row is the simple baseline.")
    print("  The neural net row is the ceiling the federated model has to be compared with.")
    gap = network["attack_f1"] - logistic["attack_f1"]
    if gap >= 0:
        print(f"  On attack F1, the neural net is {gap:.4f} above logistic regression.")
    else:
        print(f"  On attack F1, the neural net is {abs(gap):.4f} below logistic regression.")
        print("  That is allowed. The number still goes in the table. Do not hide it.")
    print("  Next chapter, not this one: split the training rows across 10 sites.")


if __name__ == "__main__":
    main()
