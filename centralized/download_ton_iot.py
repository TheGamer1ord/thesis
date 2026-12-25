"""
Step 1 for NF-ToN-IoT-v2.

I use the published val.csv (about 263 MB).
The full train.csv is almost 2 GB which is too big for this laptop.

Next file: prepare_ton_iot.py
Called by: run_ton_iot.py
"""

from download_file import download_one_file
from folder_paths import DATA_FOLDER

LINKS = [
    "https://huggingface.co/datasets/Hmehdi515/NF-ToN-IoT-v2.csv/resolve/main/val.csv",
]


def download_ton_iot():
    print("Step 1. Download NF-ToN-IoT-v2 val.csv")
    folder = DATA_FOLDER / "nf_ton_iot"
    path = download_one_file(folder / "NF-ToN-IoT-v2-val.csv", LINKS, 20_000_000)
    print("  file:", path)
    return path
