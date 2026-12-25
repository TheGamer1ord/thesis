"""
Little helpers used by more than one dataset.

I put them here so prepare_cicids2017.py and prepare_ton_iot.py
dont copy-paste the same 20 lines.
"""

import pandas as pd
from sklearn.model_selection import train_test_split

SEED = 42


def clean_column_names(df):
    """CICIDS files have spaces in front of names like ' Destination Port'."""
    df = df.copy()
    new_names = []
    for name in df.columns:
        name = str(name).replace("\ufeff", "").strip()
        new_names.append(name)
    df.columns = new_names
    return df


def find_column(df, maybe_names):
    """Column names are not always the same spelling. Try a few."""
    lookup = {}
    for col in df.columns:
        lookup[col.lower()] = col
    for name in maybe_names:
        if name.lower() in lookup:
            return lookup[name.lower()]
    raise ValueError("Could not find " + str(maybe_names) + " in " + str(list(df.columns)))


def drop_id_columns(df, names_to_drop):
    """
    Drop IPs, ports, timestamps, and the label.
    Those would let the model cheat (memorise a machine instead of the traffic).
    """
    lookup = {}
    for col in df.columns:
        lookup[col.lower()] = col

    drop = []
    for name in names_to_drop:
        if name.lower() in lookup:
            drop.append(lookup[name.lower()])

    # also drop leftover text columns, they cannot be scaled
    kept = df.drop(columns=drop, errors="ignore")
    extra = []
    for col in kept.columns:
        if not pd.api.types.is_numeric_dtype(kept[col]):
            extra.append(col)
    if extra:
        print("  also dropped text columns:", extra)
        kept = kept.drop(columns=extra)
    return kept


def take_sample(df, how_many, dataset_name):
    """If the dataset is huge, take a stratified sample. Write the size in the thesis."""
    if len(df) <= how_many:
        return df
    print("  %s has %d rows. Taking %d (seed %d)." % (dataset_name, len(df), how_many, SEED))
    print("  put this sample size in the thesis, do not hide it")

    groups = df["attack_cat"]
    counts = groups.value_counts()
    rare = set(counts[counts < 2].index)
    if rare:
        # sklearn cannot stratify a class with 1 row
        groups = groups.where(~groups.isin(rare), df["label"].astype(str))

    sampled, leftover = train_test_split(
        df,
        train_size=how_many,
        random_state=SEED,
        stratify=groups,
    )
    return sampled.reset_index(drop=True)


def split_80_20(df):
    """80% train, 20% test. Same seed every time so the run is repeatable."""
    train_df, test_df = train_test_split(
        df,
        test_size=0.2,
        random_state=SEED,
        stratify=df["label"],
    )
    return train_df.reset_index(drop=True), test_df.reset_index(drop=True)


def print_label_counts(which, y):
    n_benign = int((y == 0).sum())
    n_attack = int((y == 1).sum())
    print("  %s: benign %d, attack %d" % (which, n_benign, n_attack))
