"""
Train the detector on CICIDS2017 only.

    python centralized\\run_cicids2017.py

Saves to results/cicids2017/  (does not touch the UNSW scores)
"""

import sys

from folder_paths import CODE_FOLDER, RESULTS_FOLDER

sys.path.insert(0, str(CODE_FOLDER))

from download_cicids2017 import download_cicids2017
from prepare_cicids2017 import prepare_cicids2017
from run_one_dataset import run_one_dataset


def main():
    print("CICIDS2017 run")
    print("same model as UNSW-NB15, different traffic")
    print()
    files = download_cicids2017()
    print()
    prepared = prepare_cicids2017(files)
    run_one_dataset("CICIDS2017", prepared, RESULTS_FOLDER / "cicids2017")


if __name__ == "__main__":
    main()
