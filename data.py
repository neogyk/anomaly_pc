"""
Data loading using centralized utilities that cache to /dev/disk4.
"""

from data_utils import (
    download_dataset,
    load_as_numpy,
    load_as_dataframe,
    load_normalized_data,
    print_data_status
)

# Load datasets using centralized utilities
normal = download_dataset("normal")
signal = download_dataset("signal")
menu = download_dataset("menu")
