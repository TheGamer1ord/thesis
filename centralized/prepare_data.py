"""
Step 2 of the centralized detector.

Called by:  run_centralized.py
Reads:      the two CSV paths returned by download_data.py
Produces:   numpy matrices the models can train on
            X_train, y_train, X_test, y_test
Next step:  train_models.py uses X_train and y_train

What this file deliberately throws away
----------------------------------------
id            a row number. It is not a property of the traffic.
attack_cat    the name of the attack. Keeping it would tell the model
              the answer. The counts are still returned so the thesis
              can say which attacks are in the test set.
label         this is y, the thing we are predicting. It cannot also be
              an input.
stcpb, dtcpb  TCP sequence numbers. They identify one connection, so a
              model can memorise them instead of learning behaviour.

The scaler is fit on the training file only, then applied to the test
file. Fitting it on both files would leak test information into training.
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


# These three columns are words, not numbers. Everything else is numeric
# after the columns above have been dropped.
CATEGORY_COLUMNS = ["proto", "service", "state"]

# Official split sizes, used as a sanity check on the download.
EXPECTED_TRAIN_ROWS = 175_341
EXPECTED_TEST_ROWS = 82_332

DROPPED_FROM_FEATURES = ["id", "attack_cat", "label", "stcpb", "dtcpb"]


def prepare_features(train_csv, test_csv):
    """Turn the two official CSV files into model inputs."""
    print("Step 2. Cleaning the CSV files.")

    train_df = _read_csv(train_csv)
    test_df = _read_csv(test_csv)
    _check_row_counts(train_df, test_df)

    # Kept for the write-up, never passed to the model.
    attack_cat_train = _clean_attack_name(train_df["attack_cat"])
    attack_cat_test = _clean_attack_name(test_df["attack_cat"])

    y_train = train_df["label"].astype(int).to_numpy()
    y_test = test_df["label"].astype(int).to_numpy()

    X_train_df = train_df.drop(columns=DROPPED_FROM_FEATURES)
    X_test_df = test_df.drop(columns=DROPPED_FROM_FEATURES)

    X_train, X_test, preprocess = _encode(X_train_df, X_test_df)

    print(f"  training rows: {len(y_train)}")
    print(f"  testing rows:  {len(y_test)}")
    print(f"  features after encoding: {X_train.shape[1]}")
    print("  label 0 = benign, label 1 = attack")
    _print_label_counts("training", y_train)
    _print_label_counts("testing", y_test)

    return {
        "X_train": X_train,
        "y_train": y_train,
        "X_test": X_test,
        "y_test": y_test,
        "attack_cat_train": attack_cat_train,
        "attack_cat_test": attack_cat_test,
        "preprocess": preprocess,
    }


def _read_csv(path):
    frame = pd.read_csv(path, low_memory=False)
    # The raw header sometimes has a space or a hidden character on "label".
    frame.columns = [str(column).replace("\ufeff", "").strip() for column in frame.columns]
    missing = [column for column in DROPPED_FROM_FEATURES + CATEGORY_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(f"{path} is missing columns {missing}. The header was: {list(frame.columns)}")
    return frame


def _check_row_counts(train_df, test_df):
    if len(train_df) != EXPECTED_TRAIN_ROWS or len(test_df) != EXPECTED_TEST_ROWS:
        print("  Warning: row counts do not match the official UNSW-NB15 split.")
        print(f"  got {len(train_df)} training rows and {len(test_df)} testing rows.")
        print(f"  expected {EXPECTED_TRAIN_ROWS} and {EXPECTED_TEST_ROWS}.")
        print("  Training will continue, but check that the download was the official files.")


def _clean_attack_name(series):
    names = series.astype(str).str.strip()
    # The dataset uses both "Backdoor" and "Backdoors" in different files.
    names = names.replace({"Backdoors": "Backdoor"})
    return names


def _encode(X_train_df, X_test_df):
    """Numbers are scaled. Words are turned into 0/1 columns."""
    numeric_columns = [column for column in X_train_df.columns if column not in CATEGORY_COLUMNS]

    for column in numeric_columns:
        X_train_df[column] = pd.to_numeric(X_train_df[column], errors="coerce")
        X_test_df[column] = pd.to_numeric(X_test_df[column], errors="coerce")

    # Infinity shows up in rate columns when a flow has a duration of zero.
    X_train_df[numeric_columns] = X_train_df[numeric_columns].replace([np.inf, -np.inf], np.nan)
    X_test_df[numeric_columns] = X_test_df[numeric_columns].replace([np.inf, -np.inf], np.nan)

    # Medians come from training rows only, then fill holes in both files.
    medians = X_train_df[numeric_columns].median()
    X_train_df[numeric_columns] = X_train_df[numeric_columns].fillna(medians)
    X_test_df[numeric_columns] = X_test_df[numeric_columns].fillna(medians)

    scaler = StandardScaler()
    train_numbers = scaler.fit_transform(X_train_df[numeric_columns]).astype(np.float32)
    test_numbers = scaler.transform(X_test_df[numeric_columns]).astype(np.float32)

    for column in CATEGORY_COLUMNS:
        X_train_df[column] = X_train_df[column].astype(str).str.strip().replace({"": "unknown", "nan": "unknown"})
        X_test_df[column] = X_test_df[column].astype(str).str.strip().replace({"": "unknown", "nan": "unknown"})

    train_categories = pd.get_dummies(X_train_df[CATEGORY_COLUMNS], prefix=CATEGORY_COLUMNS)
    test_categories = pd.get_dummies(X_test_df[CATEGORY_COLUMNS], prefix=CATEGORY_COLUMNS)
    # The test file may contain a protocol the training file never saw.
    # Those columns are added as zeros so both matrices have the same width.
    test_categories = test_categories.reindex(columns=train_categories.columns, fill_value=0)

    X_train = np.hstack([train_numbers, train_categories.to_numpy(dtype=np.float32)])
    X_test = np.hstack([test_numbers, test_categories.to_numpy(dtype=np.float32)])

    preprocess = {
        "numeric_columns": numeric_columns,
        "category_columns": list(train_categories.columns),
        "medians": medians,
        "scaler": scaler,
        "dropped_columns": list(DROPPED_FROM_FEATURES),
    }
    return X_train, X_test, preprocess


def _print_label_counts(split_name, labels):
    benign = int((labels == 0).sum())
    attack = int((labels == 1).sum())
    print(f"  {split_name} class counts: benign {benign}, attack {attack}")
