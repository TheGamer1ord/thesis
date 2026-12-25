"""
Step 1 for UNSW-NB15.

Gets the official train csv and test csv.
Next file: prepare_unsw.py

Called by: run_centralized.py
"""

from download_file import download_one_file
from folder_paths import DATA_FOLDER

TRAIN_LINKS = [
    "https://huggingface.co/datasets/Mouwiya/UNSW-NB15-small/resolve/main/UNSW_NB15_training-set.csv",
]
TEST_LINKS = [
    "https://huggingface.co/datasets/Mouwiya/UNSW-NB15-small/resolve/main/UNSW_NB15_testing-set.csv",
]


def download_unsw():
    print("Step 1. Download UNSW-NB15 (if we dont already have it)")
    train_path = DATA_FOLDER / "UNSW_NB15_training-set.csv"
    test_path = DATA_FOLDER / "UNSW_NB15_testing-set.csv"
    download_one_file(train_path, TRAIN_LINKS, 20_000_000)
    download_one_file(test_path, TEST_LINKS, 8_000_000)
    print("  train:", train_path)
    print("  test: ", test_path)
    return train_path, test_path
