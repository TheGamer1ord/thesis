"""
Train the detector on UNSW-NB15.

This is the main run. Federation is not in this file.

    python centralized\\run_centralized.py

See HOW_THE_FILES_CONNECT.txt if you forget which file does what.
"""

import sys

from folder_paths import CODE_FOLDER, RESULTS_FOLDER

sys.path.insert(0, str(CODE_FOLDER))

from download_unsw import download_unsw
from prepare_unsw import prepare_unsw
from run_one_dataset import run_one_dataset


def main():
    print("UNSW-NB15 run (main thesis dataset)")
    print("one train file, one official test file, no federation yet")
    print()
    train_csv, test_csv = download_unsw()
    print()
    prepared = prepare_unsw(train_csv, test_csv)
    table = run_one_dataset("UNSW-NB15", prepared, RESULTS_FOLDER)

    log_f1 = float(table.loc[table["model"] == "logistic regression", "attack_f1"].iloc[0])
    net_f1 = float(table.loc[table["model"] == "small neural net", "attack_f1"].iloc[0])
    print()
    print("What this run is for")
    print("  logistic regression = simple baseline")
    print("  neural net = ceiling for the federated chapter")
    print("  attack F1 gap (net - logistic): %.4f" % (net_f1 - log_f1))


if __name__ == "__main__":
    main()
