"""
Train the detector on NF-ToN-IoT-v2 only.

    python centralized\\run_ton_iot.py

Saves to results/nf_ton_iot/  (does not touch the UNSW scores)
"""

import sys

from folder_paths import CODE_FOLDER, RESULTS_FOLDER

sys.path.insert(0, str(CODE_FOLDER))

from download_ton_iot import download_ton_iot
from prepare_ton_iot import prepare_ton_iot
from run_one_dataset import run_one_dataset


def main():
    print("NF-ToN-IoT-v2 run")
    print("same model as UNSW-NB15, IoT traffic")
    print()
    csv_path = download_ton_iot()
    print()
    prepared = prepare_ton_iot(csv_path)
    run_one_dataset("NF-ToN-IoT-v2", prepared, RESULTS_FOLDER / "nf_ton_iot")


if __name__ == "__main__":
    main()
