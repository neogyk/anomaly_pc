"""
Data utilities for managing HuggingFace datasets with centralized storage on /dev/disk4.
Provides downloading, caching, and loading functionality.
"""

import os
import logging
from pathlib import Path
from typing import Optional, Tuple
import pandas as pd
import numpy as np
from datasets import load_dataset, Dataset

# Configure data directory
DATA_DIR = Path("./fasttrigger_data")
DATA_DIR.mkdir(parents=True, exist_ok=True)

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Dataset configurations
DATASETS = {
    "normal": {
        "repo": "podagiu/anomaly_detection_cmsl1t",
        "subset": "ZB_run396102",
        "split": "train",
        "description": "Normal data from ZB_run396102"
    },
    "signal": {
        "repo": "podagiu/anomaly_detection_cmsl1t",
        "subset": "WtoTauto3Mu",
        "split": "validation",
        "description": "Signal data from WtoTauto3Mu"
    },
    "menu": {
        "repo": "podagiu/anomaly_detection_cmsl1t",
        "subset": "WtoTauto3Mu-seeds",
        "split": "validation",
        "description": "Menu data from WtoTauto3Mu-seeds"
    }
}


def get_cache_path(dataset_key: str) -> Path:
    """Get the cache path for a dataset."""
    cache_dir = DATA_DIR / dataset_key
    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir


def download_dataset(dataset_key: str, force_download: bool = False) -> Dataset:
    """
    Download and cache a dataset to /dev/disk4.

    Args:
        dataset_key: Key from DATASETS dict (e.g., 'normal', 'signal', 'menu')
        force_download: If True, re-download even if cached

    Returns:
        HuggingFace Dataset object
    """
    if dataset_key not in DATASETS:
        raise ValueError(f"Unknown dataset key: {dataset_key}. Available: {list(DATASETS.keys())}")

    config = DATASETS[dataset_key]
    cache_path = get_cache_path(dataset_key)

    logger.info(f"Loading dataset '{dataset_key}' ({config['description']})...")

    dataset = load_dataset(
        config["repo"],
        config["subset"],
        split=config["split"],
        cache_dir=str(cache_path),
        keep_in_memory=False,
        download_mode="force_redownload" if force_download else "reuse_cache_if_exists"
    )

    logger.info(f"Dataset '{dataset_key}' loaded with {len(dataset)} samples")
    return dataset


def load_as_numpy(dataset_key: str, force_download: bool = False, single_file: bool = False) -> np.ndarray:
    """
    Load a dataset and convert to numeric numpy array.

    Args:
        dataset_key: Key from DATASETS dict
        force_download: If True, re-download even if cached
        single_file: If True, load only the first file worth of data (approximately 10K samples)

    Returns:
        Numeric numpy array of shape (N, features)
    """
    dataset = download_dataset(dataset_key, force_download=force_download)

    # If single_file is True, load only first ~10K samples
    if single_file:
        single_file_size = min(10000, len(dataset))
        dataset = dataset.select(range(single_file_size))
        logger.info(f"Using single file mode: loading {single_file_size} samples")

    df = pd.DataFrame(dataset)

    # Remove non-numeric columns and handle missing values
    numeric_df = df.select_dtypes(include=[np.number])
    numeric_df = numeric_df.fillna(numeric_df.mean())

    data = numeric_df.values.astype(np.float32)
    logger.info(f"Converted '{dataset_key}' to numpy array: shape={data.shape}")

    return data


def load_as_dataframe(dataset_key: str, numeric_only: bool = True,
                     force_download: bool = False) -> pd.DataFrame:
    """
    Load a dataset and convert to pandas DataFrame.

    Args:
        dataset_key: Key from DATASETS dict
        numeric_only: If True, return only numeric columns
        force_download: If True, re-download even if cached

    Returns:
        Pandas DataFrame
    """
    dataset = download_dataset(dataset_key, force_download=force_download)
    df = pd.DataFrame(dataset)

    if numeric_only:
        numeric_df = df.select_dtypes(include=[np.number])
        numeric_df = numeric_df.fillna(numeric_df.mean())
        logger.info(f"Converted '{dataset_key}' to DataFrame (numeric only): shape={numeric_df.shape}")
        return numeric_df

    logger.info(f"Converted '{dataset_key}' to DataFrame: shape={df.shape}")
    return df


def load_normalized_data(dataset_key: str, force_download: bool = False) -> Tuple[np.ndarray, dict]:
    """
    Load a dataset, convert to numeric, and normalize to [0, 1] range.

    Args:
        dataset_key: Key from DATASETS dict
        force_download: If True, re-download even if cached

    Returns:
        Tuple of (normalized_data, scaler_params)
        where scaler_params contains 'min' and 'max' for each feature
    """
    data = load_as_numpy(dataset_key, force_download=force_download)

    # Store scaling parameters
    scaler_params = {
        'min': np.min(data, axis=0),
        'max': np.max(data, axis=0)
    }

    # Avoid division by zero
    range_vals = scaler_params['max'] - scaler_params['min']
    range_vals[range_vals == 0] = 1

    normalized = (data - scaler_params['min']) / range_vals
    normalized = np.clip(normalized, 0, 1)

    logger.info(f"Normalized '{dataset_key}' to [0, 1] range")

    return normalized, scaler_params


def list_cached_datasets() -> dict:
    """
    List all cached datasets and their sizes.

    Returns:
        Dictionary with dataset info
    """
    cached = {}

    for dataset_key in DATASETS.keys():
        cache_path = get_cache_path(dataset_key)
        if cache_path.exists():
            # Calculate size
            total_size = sum(
                f.stat().st_size
                for f in cache_path.rglob('*')
                if f.is_file()
            )
            cached[dataset_key] = {
                "path": str(cache_path),
                "size_mb": total_size / (1024 * 1024),
                "exists": True
            }
        else:
            cached[dataset_key] = {
                "path": str(cache_path),
                "size_mb": 0,
                "exists": False
            }

    return cached


def clear_cache(dataset_key: Optional[str] = None):
    """
    Clear cached data.

    Args:
        dataset_key: Specific dataset to clear. If None, clears all.
    """
    if dataset_key:
        cache_path = get_cache_path(dataset_key)
        import shutil
        if cache_path.exists():
            shutil.rmtree(cache_path)
            logger.info(f"Cleared cache for '{dataset_key}'")
    else:
        import shutil
        if DATA_DIR.exists():
            shutil.rmtree(DATA_DIR)
            DATA_DIR.mkdir(parents=True, exist_ok=True)
            logger.info("Cleared all cached datasets")


def get_dataset_info(dataset_key: str) -> dict:
    """Get metadata about a dataset."""
    if dataset_key not in DATASETS:
        raise ValueError(f"Unknown dataset key: {dataset_key}")

    config = DATASETS[dataset_key]
    cache_info = list_cached_datasets().get(dataset_key, {})

    return {
        **config,
        **cache_info,
        "data_dir": str(DATA_DIR)
    }


def print_data_status():
    """Print information about cached datasets."""
    print("\n" + "="*60)
    print("FastTrigger Data Status")
    print("="*60)
    print(f"Data directory: {DATA_DIR}")
    print(f"Directory exists: {DATA_DIR.exists()}")

    cached = list_cached_datasets()
    total_size = sum(info["size_mb"] for info in cached.values())

    print(f"\nCached Datasets ({total_size:.2f} MB total):")
    for key, info in cached.items():
        status = "✓" if info["exists"] else "✗"
        print(f"  {status} {key:10} - {info['size_mb']:10.2f} MB - {DATASETS[key]['description']}")

    print("="*60 + "\n")


if __name__ == "__main__":
    print_data_status()
