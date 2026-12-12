# Thesis stage 1: centralized detector

This folder trains one intrusion detector on the whole UNSW-NB15 training file and scores it on the official test file. Federation is not in this stage. These scores are the ceiling the later federated model gets compared against.

## How the code is connected

`centralized/run_centralized.py` is the only file to run. It calls the other files in this order:

1. `download_data.py` saves the two CSV files in `data/`.
2. `prepare_data.py` reads those files and returns `X_train`, `y_train`, `X_test`, `y_test`.
3. `train_models.py` fits logistic regression and a small neural net on `X_train`.
4. `score_models.py` scores both predictions on `y_test` and writes `results/`.

The neural net weights are saved as `results/small_ids_net.pt`. That file is the model the federated chapter should start from. Logistic regression is only the simple baseline.

## How to run

From this folder, in PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
python centralized\run_centralized.py
```

The first run downloads the official UNSW-NB15 training and testing CSV files (about 50 MB). Later runs reuse `data/` and train again.

CPU-only PyTorch is enough:

```powershell
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

## What to put in the thesis

Use `results/centralized_metrics.csv`.

Quote attack F1 and the false positive rate. The attack-name counts in `results/attack_cat_counts_test.csv` are there so the later poisoning experiment can pick one class to hide. Those names were not given to the model.
