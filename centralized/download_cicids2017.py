"""
Step 1 for CICIDS2017.

The dataset is 8 parquet files (one for each day / attack window).
Next file: prepare_cicids2017.py

Called by: run_cicids2017.py
"""

from download_file import download_one_file
from folder_paths import DATA_FOLDER

FILES = [
    "Monday-WorkingHours.pcap_ISCX.csv.parquet",
    "Tuesday-WorkingHours.pcap_ISCX.csv.parquet",
    "Wednesday-workingHours.pcap_ISCX.csv.parquet",
    "Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv.parquet",
    "Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv.parquet",
    "Friday-WorkingHours-Morning.pcap_ISCX.csv.parquet",
    "Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv.parquet",
    "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv.parquet",
]

BASE = "https://huggingface.co/datasets/bvsam/cic-ids-2017/resolve/main/machine_learning/"


def download_cicids2017():
    print("Step 1. Download CICIDS2017 day files")
    folder = DATA_FOLDER / "cicids2017"
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    for name in FILES:
        path = download_one_file(folder / name, [BASE + name], 1_000_000)
        paths.append(path)
    print("  all files in", folder)
    return paths
