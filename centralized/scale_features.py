"""
Turn a table of numbers into model inputs.

Both CICIDS2017 and ToN-IoT use this file.
UNSW-NB15 has extra word columns (proto, service, state) so that
dataset has its own file: prepare_unsw.py

What this does, in order:
  1. make sure every column is a number
  2. turn inf into NaN (happens a lot in CICIDS2017)
  3. fill holes with the training median
  4. drop columns that are still empty
  5. StandardScaler  (fit on train only!!!)
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


def scale_train_and_test(x_train_df, x_test_df):
    x_train_df = x_train_df.copy()
    x_test_df = x_test_df.copy()
    cols = list(x_train_df.columns)

    for col in cols:
        x_train_df[col] = pd.to_numeric(x_train_df[col], errors="coerce")
        x_test_df[col] = pd.to_numeric(x_test_df[col], errors="coerce")

    x_train_df[cols] = x_train_df[cols].replace([np.inf, -np.inf], np.nan)
    x_test_df[cols] = x_test_df[cols].replace([np.inf, -np.inf], np.nan)

    medians = x_train_df[cols].median()
    x_train_df[cols] = x_train_df[cols].fillna(medians)
    x_test_df[cols] = x_test_df[cols].fillna(medians)

    # some CICIDS columns are 100% infinity, so median is still NaN
    keep = []
    dropped = []
    for col in cols:
        if x_train_df[col].isna().all():
            dropped.append(col)
        else:
            keep.append(col)
    if dropped:
        print("  dropped empty columns:", dropped)
    cols = keep
    x_train_df[cols] = x_train_df[cols].fillna(0)
    x_test_df[cols] = x_test_df[cols].fillna(0)

    scaler = StandardScaler()
    x_train = scaler.fit_transform(x_train_df[cols]).astype(np.float32)
    x_test = scaler.transform(x_test_df[cols]).astype(np.float32)
    x_train = np.nan_to_num(x_train, nan=0.0, posinf=0.0, neginf=0.0)
    x_test = np.nan_to_num(x_test, nan=0.0, posinf=0.0, neginf=0.0)

    info = {
        "numeric_columns": cols,
        "category_columns": [],
        "medians": medians,
        "scaler": scaler,
        "dropped_columns": dropped,
    }
    return x_train, x_test, info
