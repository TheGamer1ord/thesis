"""
Tiny helper: download one file from the internet.

Used by:
    download_unsw.py
    download_cicids2017.py
    download_ton_iot.py

If the file is already on the disk and big enough, we skip the download.
"""

import urllib.request
from pathlib import Path


def download_one_file(save_path, url_list, smallest_ok_size):
    """
    save_path = where to put the file
    url_list  = one or more web addresses (if the first fails, try the next)
    smallest_ok_size = if the file is smaller than this, it is probably a broken download
    """
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    if save_path.exists() and save_path.stat().st_size >= smallest_ok_size:
        print("Already have:", save_path.name)
        return save_path

    last_error = None
    for url in url_list:
        print("Downloading", save_path.name)
        print("  from", url)
        try:
            _actually_download(url, save_path)
        except Exception as error:
            last_error = error
            print("  that link failed:", error)
            continue

        if save_path.exists() and save_path.stat().st_size >= smallest_ok_size:
            return save_path
        print("  file looks too small, trying next link")

    raise RuntimeError("Could not download " + save_path.name + ". Last error: " + str(last_error))


def _actually_download(url, save_path):
    # User-Agent is just so some websites dont block python
    request = urllib.request.Request(url, headers={"User-Agent": "thesis-student-downloader"})
    with urllib.request.urlopen(request, timeout=180) as response:
        temp_path = save_path.with_suffix(save_path.suffix + ".part")
        already = 0
        with open(temp_path, "wb") as out:
            while True:
                chunk = response.read(1024 * 256)
                if not chunk:
                    break
                out.write(chunk)
                already += len(chunk)
                print("\r  %.1f MB" % (already / 1_000_000), end="", flush=True)
        print()
        temp_path.replace(save_path)
