"""
Step 1 of the centralized detector.

Called by:  run_centralized.py
Reads:      nothing, unless the CSV files are already in the data folder
Writes:     data/UNSW_NB15_training-set.csv
            data/UNSW_NB15_testing-set.csv
Next step:  prepare_data.py reads those two files

The files are the official UNSW-NB15 split from Moustafa and Slay
(175,341 training rows and 82,332 testing rows). The Hugging Face copy
is only where the files are stored. It is the same split, not a toy sample.
"""

import urllib.request
from pathlib import Path


# One address per file. If the first host fails, the second is tried.
TRAIN_URLS = [
    "https://huggingface.co/datasets/Mouwiya/UNSW-NB15-small/resolve/main/UNSW_NB15_training-set.csv",
]
TEST_URLS = [
    "https://huggingface.co/datasets/Mouwiya/UNSW-NB15-small/resolve/main/UNSW_NB15_testing-set.csv",
]

# A real CSV starts with the column name "id". A failed download often
# saves a web page or a Git LFS pointer instead, and those are tiny.
MIN_TRAIN_BYTES = 20_000_000
MIN_TEST_BYTES = 8_000_000


def download_dataset(data_dir):
    """Download the two CSV files if they are not already on disk."""
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)

    train_path = data_dir / "UNSW_NB15_training-set.csv"
    test_path = data_dir / "UNSW_NB15_testing-set.csv"

    _fetch_if_needed(train_path, TRAIN_URLS, MIN_TRAIN_BYTES)
    _fetch_if_needed(test_path, TEST_URLS, MIN_TEST_BYTES)

    print("Step 1 done. Both CSV files are in the data folder.")
    print(f"  training file: {train_path}")
    print(f"  testing file:  {test_path}")
    return train_path, test_path


def _fetch_if_needed(destination, urls, min_bytes):
    if _looks_like_csv(destination, min_bytes):
        print(f"Already downloaded: {destination.name}")
        return

    last_error = None
    for url in urls:
        print(f"Downloading {destination.name}")
        print(f"  from {url}")
        try:
            _download(url, destination)
        except Exception as error:
            last_error = error
            print(f"  that address failed: {error}")
            continue

        if _looks_like_csv(destination, min_bytes):
            return

        print("  the file that arrived is not the CSV. Trying the next address.")

    raise RuntimeError(
        f"Could not download {destination.name}. Last error: {last_error}"
    )


def _download(url, destination):
    request = urllib.request.Request(
        url,
        headers={"User-Agent": "thesis-centralized-detector"},
    )
    with urllib.request.urlopen(request, timeout=180) as response:
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_suffix(".part")
        downloaded = 0
        with open(temporary, "wb") as handle:
            while True:
                chunk = response.read(1024 * 256)
                if not chunk:
                    break
                handle.write(chunk)
                downloaded += len(chunk)
                print(f"\r  {downloaded / 1_000_000:.1f} MB", end="", flush=True)
        print()
        temporary.replace(destination)


def _looks_like_csv(path, min_bytes):
    path = Path(path)
    if not path.exists() or path.stat().st_size < min_bytes:
        return False
    # Read a few characters only. We just want to reject HTML and LFS pointers.
    with open(path, "r", encoding="utf-8", errors="replace") as handle:
        first_line = handle.readline(200).lstrip("\ufeff").lower()
    return first_line.startswith("id,")
