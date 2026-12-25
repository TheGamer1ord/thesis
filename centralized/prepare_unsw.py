"""
Step 2 for UNSW-NB15.

Reads the two official csv files from download_unsw.py
Makes x_train, y_train, x_test, y_test
Next file: run_one_dataset.py  (training)

Things I drop on purpose:
    id          just a row number
    attack_cat  the attack NAME. if I keep it the model is cheating
    label       this becomes y, so it cannot also be an input
    stcpb, dtcpb   tcp sequence numbers, they identify one connection
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from split_helpers import print_label_counts

WORD_COLS = ["proto", "service", "state"]
DROP_COLS = ["id", "attack_cat", "label", "stcpb", "dtcpb"]
EXPECTED_TRAIN = 175341
EXPECTED_TEST = 82332


def prepare_unsw(train_csv, test_csv):
    print("Step 2. Clean UNSW-NB15")
    train_df = _read(train_csv)
    test_df = _read(test_csv)

    if len(train_df) != EXPECTED_TRAIN or len(test_df) != EXPECTED_TEST:
        print("  warning: row counts are not the official split")
        print("  got", len(train_df), "and", len(test_df))

    attack_train = _fix_attack_names(train_df["attack_cat"])
    attack_test = _fix_attack_names(test_df["attack_cat"])
    y_train = train_df["label"].astype(int).to_numpy()
    y_test = test_df["label"].astype(int).to_numpy()

    x_train_df = train_df.drop(columns=DROP_COLS)
    x_test_df = test_df.drop(columns=DROP_COLS)
    x_train, x_test, info = _encode_unsw(x_train_df, x_test_df)

    print("  train rows:", len(y_train))
    print("  test rows: ", len(y_test))
    print("  features:  ", x_train.shape[1])
    print("  0 = benign, 1 = attack")
    print_label_counts("train", y_train)
    print_label_counts("test", y_test)

    return {
        "X_train": x_train,
        "y_train": y_train,
        "X_test": x_test,
        "y_test": y_test,
        "attack_cat_train": attack_train,
        "attack_cat_test": attack_test,
        "preprocess": info,
        "split_note": "official training file and official testing file",
    }


def _read(path):
    df = pd.read_csv(path, low_memory=False)
    df.columns = [str(c).replace("\ufeff", "").strip() for c in df.columns]
    return df


def _fix_attack_names(series):
    names = series.astype(str).str.strip()
    names = names.replace({"Backdoors": "Backdoor"})
    return names


def _encode_unsw(x_train_df, x_test_df):
    """Numbers get scaled. proto/service/state become 0/1 columns."""
    x_train_df = x_train_df.copy()
    x_test_df = x_test_df.copy()
    num_cols = [c for c in x_train_df.columns if c not in WORD_COLS]

    for c in num_cols:
        x_train_df[c] = pd.to_numeric(x_train_df[c], errors="coerce")
        x_test_df[c] = pd.to_numeric(x_test_df[c], errors="coerce")

    x_train_df[num_cols] = x_train_df[num_cols].replace([np.inf, -np.inf], np.nan)
    x_test_df[num_cols] = x_test_df[num_cols].replace([np.inf, -np.inf], np.nan)

    medians = x_train_df[num_cols].median()
    x_train_df[num_cols] = x_train_df[num_cols].fillna(medians)
    x_test_df[num_cols] = x_test_df[num_cols].fillna(medians)

    scaler = StandardScaler()
    train_num = scaler.fit_transform(x_train_df[num_cols]).astype(np.float32)
    test_num = scaler.transform(x_test_df[num_cols]).astype(np.float32)

    for c in WORD_COLS:
        x_train_df[c] = x_train_df[c].astype(str).str.strip().replace({"": "unknown", "nan": "unknown"})
        x_test_df[c] = x_test_df[c].astype(str).str.strip().replace({"": "unknown", "nan": "unknown"})

    train_words = pd.get_dummies(x_train_df[WORD_COLS], prefix=WORD_COLS)
    test_words = pd.get_dummies(x_test_df[WORD_COLS], prefix=WORD_COLS)
    test_words = test_words.reindex(columns=train_words.columns, fill_value=0)

    x_train = np.hstack([train_num, train_words.to_numpy(dtype=np.float32)])
    x_test = np.hstack([test_num, test_words.to_numpy(dtype=np.float32)])

    info = {
        "numeric_columns": num_cols,
        "category_columns": list(train_words.columns),
        "medians": medians,
        "scaler": scaler,
        "dropped_columns": list(DROP_COLS),
    }
    return x_train, x_test, info


def encode_with_saved_preprocess(df, info):
    """Used by view_alerts.py so new rows use the SAME scaler as training."""
    df = df.copy()
    num_cols = list(info["numeric_columns"])
    dummy_cols = list(info["category_columns"])

    for c in num_cols:
        if c not in df.columns:
            df[c] = np.nan
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df[num_cols] = df[num_cols].replace([np.inf, -np.inf], np.nan)
    df[num_cols] = df[num_cols].fillna(info["medians"])
    numbers = info["scaler"].transform(df[num_cols]).astype(np.float32)

    for c in WORD_COLS:
        if c not in df.columns:
            df[c] = "unknown"
        df[c] = df[c].astype(str).str.strip().replace({"": "unknown", "nan": "unknown"})
    dummies = pd.get_dummies(df[WORD_COLS], prefix=WORD_COLS)
    dummies = dummies.reindex(columns=dummy_cols, fill_value=0)
    return np.hstack([numbers, dummies.to_numpy(dtype=np.float32)])
