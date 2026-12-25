"""
Where the files live.

I got tired of copying the same 4 lines into every script,
so they all import from here.

    thesis/
      data/        csv and parquet downloads
      results/     scores, charts, saved models
      centralized/ this code
"""

from pathlib import Path

# this file is inside centralized/
CODE_FOLDER = Path(__file__).resolve().parent
THESIS_FOLDER = CODE_FOLDER.parent
DATA_FOLDER = THESIS_FOLDER / "data"
RESULTS_FOLDER = THESIS_FOLDER / "results"
