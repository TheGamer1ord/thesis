"""
Train CICIDS2017 and then NF-ToN-IoT-v2.

This is just a shortcut. You can also run them one by one:
    python centralized\\run_cicids2017.py
    python centralized\\run_ton_iot.py
"""

import pandas as pd

from folder_paths import RESULTS_FOLDER
from run_cicids2017 import main as run_cic
from run_ton_iot import main as run_ton


def main():
    print("Extra datasets (same detector, two more traffic sets)")
    print()
    run_cic()
    print()
    run_ton()

    parts = []
    for folder, name in (("cicids2017", "CICIDS2017"), ("nf_ton_iot", "NF-ToN-IoT-v2")):
        csv_path = RESULTS_FOLDER / folder / "centralized_metrics.csv"
        if csv_path.exists():
            table = pd.read_csv(csv_path)
            table.insert(0, "dataset", name)
            parts.append(table)
    if parts:
        summary = pd.concat(parts, ignore_index=True)
        out = RESULTS_FOLDER / "extra_dataset_summary.csv"
        summary.to_csv(out, index=False)
        print()
        print("Combined scores:")
        print(summary[["dataset", "model", "attack_f1", "false_positive_rate", "accuracy"]].to_string(index=False))
        print("wrote", out)
    print()
    print("UNSW-NB15 scores in results/ were not changed.")


if __name__ == "__main__":
    main()
