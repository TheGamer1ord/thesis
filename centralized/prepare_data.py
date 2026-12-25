"""
Old name. UNSW cleaning is now in prepare_unsw.py
Numeric scaling (CICIDS / ToN) is in scale_features.py

This file just points at those so old imports still work.
"""

from prepare_unsw import (
    DROP_COLS as DROPPED_FROM_FEATURES,
    WORD_COLS as CATEGORY_COLUMNS,
    _fix_attack_names as _clean_attack_name,
    _read as _read_csv,
    encode_with_saved_preprocess,
    prepare_unsw as prepare_features,
)
from scale_features import scale_train_and_test as encode_numeric_tables
from split_helpers import print_label_counts as _print_label_counts
