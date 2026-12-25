"""
Step 2 for NF-ToN-IoT-v2.

Reads the csv from download_ton_iot.py
Same idea as CICIDS: sample if huge, then 80/20.

Next file: run_one_dataset.py
"""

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

DROP = [
    "ipv4_src_addr",
    "l4_src_port",
    "ipv4_dst_addr",
    "l4_dst_port",
    "label",
    "attack",
    "attack_cat",
]


def prepare_ton_iot(csv_path):
    print("Step 2. Clean NF-ToN-IoT-v2")
    df = pd.read_csv(csv_path, low_memory=False)
    df = clean_column_names(df)

    attack_col = find_column(df, ["attack"])
    label_col = find_column(df, ["label"])
    df["attack_cat"] = df[attack_col].astype(str).str.strip()

    # this dataset already has a 0/1 Label column
    numbers = pd.to_numeric(df[label_col], errors="coerce")
    if numbers.notna().mean() > 0.9:
        df["label"] = numbers.fillna(0).astype(int)
    else:
        df["label"] = (~df["attack_cat"].str.lower().isin(["benign", "normal"])).astype(int)

    df = take_sample(df, SAMPLE_SIZE, "NF-ToN-IoT-v2")
    return _finish(df)


def _finish(df):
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
        "split_note": "NF-ToN-IoT-v2 val.csv, 400000 sample then 80/20, seed 42",
    }
