"""
Step 2 for CICIDS2017.

Reads the 8 day files from download_cicids2017.py
CICIDS has no official train/test split, so I:
    1. stick all days together
    2. take 400000 rows (the full set is 2.8 million, too slow)
    3. 80/20 split, seed 42

Next file: run_one_dataset.py
"""

from pathlib import Path

import pandas as pd

from scale_features import scale_train_and_test
from split_helpers import (
    clean_column_names,
    drop_id_columns,
    find_column,
    print_label_counts,
    split_80_20,
    take_sample,
)

SAMPLE_SIZE = 400000

# these columns identify a machine or a time. do not train on them.
DROP = [
    "flow id",
    "source ip",
    "source port",
    "destination ip",
    "destination port",
    "timestamp",
    "label",
    "attack_cat",
]


def prepare_cicids2017(file_paths):
    print("Step 2. Clean CICIDS2017")
    df = _read_all_days(file_paths)

    label_col = find_column(df, ["label"])
    df["attack_cat"] = df[label_col].map(_clean_label)
    # binary: 0 = BENIGN, 1 = anything else
    df["label"] = (df["attack_cat"].str.lower() != "benign").astype(int)

    df = take_sample(df, SAMPLE_SIZE, "CICIDS2017")
    return _finish(df, "CICIDS2017")


def _read_all_days(file_paths):
    parts = []
    for path in file_paths:
        part = pd.read_parquet(path)
        part = clean_column_names(part)
        parts.append(part)
        print("  ", Path(path).name, ":", len(part), "rows")
    df = pd.concat(parts, ignore_index=True)
    print("  combined:", len(df), "rows")
    return df


def _clean_label(value):
    text = str(value).strip().replace("–", "-").replace("—", "-")
    text = " ".join(text.split())
    if text.lower() in {"nan", "none", ""}:
        return "Unknown"
    return text


def _finish(df, dataset_name):
    train_df, test_df = split_80_20(df)
    y_train = train_df["label"].astype(int).to_numpy()
    y_test = test_df["label"].astype(int).to_numpy()

    x_train_df = drop_id_columns(train_df, DROP)
    x_test_df = drop_id_columns(test_df, DROP)
    x_train, x_test, info = scale_train_and_test(x_train_df, x_test_df)

    print("  train rows:", len(y_train))
    print("  test rows: ", len(y_test))
    print("  features:  ", x_train.shape[1])
    print_label_counts("train", y_train)
    print_label_counts("test", y_test)

    return {
        "X_train": x_train,
        "y_train": y_train,
        "X_test": x_test,
        "y_test": y_test,
        "attack_cat_train": train_df["attack_cat"],
        "attack_cat_test": test_df["attack_cat"],
        "preprocess": info,
        "split_note": "no official split; 400000 sample then 80/20, seed 42",
    }
