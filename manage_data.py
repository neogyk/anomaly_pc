#!/usr/bin/env python3
"""
Data management CLI for FastTrigger project.
Download, cache, and manage HuggingFace datasets to /dev/disk4.

Usage:
    python manage_data.py download [all|normal|signal|menu]  - Download datasets
    python manage_data.py status                              - Show data status
    python manage_data.py clear [all|normal|signal|menu]      - Clear cache
    python manage_data.py info                                - Show dataset info
"""

import argparse
import sys
from data_utils import (
    download_dataset,
    load_as_numpy,
    load_as_dataframe,
    load_normalized_data,
    list_cached_datasets,
    clear_cache,
    get_dataset_info,
    print_data_status,
    DATASETS,
    DATA_DIR
)


def cmd_download(args):
    """Download datasets."""
    datasets_to_download = []

    if args.which == "all":
        datasets_to_download = list(DATASETS.keys())
    else:
        datasets_to_download = [args.which]

    for dataset_key in datasets_to_download:
        try:
            print(f"\n{'='*60}")
            print(f"Downloading '{dataset_key}'...")
            print(f"{'='*60}")
            download_dataset(dataset_key, force_download=args.force)
            print(f"✓ Successfully downloaded '{dataset_key}'")
        except Exception as e:
            print(f"✗ Error downloading '{dataset_key}': {e}")
            return 1

    print_data_status()
    return 0


def cmd_status(args):
    """Show data status."""
    print_data_status()
    return 0


def cmd_clear(args):
    """Clear cache."""
    if args.which == "all":
        print(f"Clearing all cached data from {DATA_DIR}...")
        response = input("Are you sure? (yes/no): ")
        if response.lower() != "yes":
            print("Cancelled.")
            return 0
        clear_cache(None)
        print("✓ All cache cleared")
    else:
        print(f"Clearing cache for '{args.which}'...")
        response = input("Are you sure? (yes/no): ")
        if response.lower() != "yes":
            print("Cancelled.")
            return 0
        clear_cache(args.which)
        print(f"✓ Cache cleared for '{args.which}'")

    print_data_status()
    return 0


def cmd_info(args):
    """Show dataset information."""
    print(f"\n{'='*60}")
    print("Dataset Information")
    print(f"{'='*60}")
    print(f"Data Directory: {DATA_DIR}")

    for key in DATASETS.keys():
        info = get_dataset_info(key)
        print(f"\n{key.upper()}:")
        print(f"  Repository: {info['repo']}")
        print(f"  Subset: {info['subset']}")
        print(f"  Split: {info['split']}")
        print(f"  Description: {info['description']}")
        print(f"  Cached: {'Yes' if info['exists'] else 'No'}")
        print(f"  Size: {info['size_mb']:.2f} MB")
        print(f"  Path: {info['path']}")

    print(f"\n{'='*60}\n")
    return 0


def cmd_inspect(args):
    """Inspect dataset contents."""
    try:
        print(f"\nInspecting '{args.dataset}'...")
        data = load_as_dataframe(args.dataset, numeric_only=False)

        print(f"Shape: {data.shape}")
        print(f"\nColumns ({len(data.columns)}):")
        for col in data.columns:
            print(f"  - {col}: {data[col].dtype}")

        print(f"\nFirst 5 rows:")
        print(data.head())

        print(f"\nData info:")
        print(f"  Rows: {len(data)}")
        print(f"  Columns: {len(data.columns)}")
        print(f"  Memory: {data.memory_usage(deep=True).sum() / 1024**2:.2f} MB")

        return 0
    except Exception as e:
        print(f"Error inspecting dataset: {e}")
        return 1


def cmd_load_test(args):
    """Test loading datasets in different formats."""
    dataset = args.dataset

    print(f"\n{'='*60}")
    print(f"Testing data loading for '{dataset}'")
    print(f"{'='*60}")

    try:
        # Test numpy loading
        print("\n1. Loading as NumPy array...")
        data_np = load_as_numpy(dataset)
        print(f"   Shape: {data_np.shape}")
        print(f"   dtype: {data_np.dtype}")
        print(f"   Memory: {data_np.nbytes / 1024**2:.2f} MB")

        # Test dataframe loading
        print("\n2. Loading as DataFrame (numeric only)...")
        data_df = load_as_dataframe(dataset, numeric_only=True)
        print(f"   Shape: {data_df.shape}")
        print(f"   Memory: {data_df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")

        # Test normalized loading
        print("\n3. Loading as normalized [0,1] NumPy array...")
        data_norm, scaler = load_normalized_data(dataset)
        print(f"   Shape: {data_norm.shape}")
        print(f"   Min value: {data_norm.min():.4f}")
        print(f"   Max value: {data_norm.max():.4f}")
        print(f"   Mean value: {data_norm.mean():.4f}")

        print(f"\n✓ All loading methods successful for '{dataset}'")
        return 0

    except Exception as e:
        print(f"✗ Error during load test: {e}")
        return 1


def main():
    parser = argparse.ArgumentParser(
        description="FastTrigger data management utility",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python manage_data.py download all              # Download all datasets
  python manage_data.py download normal           # Download specific dataset
  python manage_data.py status                    # Show cache status
  python manage_data.py info                      # Show dataset info
  python manage_data.py inspect normal            # Inspect dataset
  python manage_data.py load-test signal          # Test data loading
  python manage_data.py clear signal              # Clear specific cache
        """
    )

    subparsers = parser.add_subparsers(dest="command", help="Command to run")

    # Download command
    download_parser = subparsers.add_parser("download", help="Download datasets")
    download_parser.add_argument(
        "which",
        choices=["all"] + list(DATASETS.keys()),
        help="Which dataset(s) to download"
    )
    download_parser.add_argument(
        "--force",
        action="store_true",
        help="Force re-download even if cached"
    )
    download_parser.set_defaults(func=cmd_download)

    # Status command
    status_parser = subparsers.add_parser("status", help="Show cache status")
    status_parser.set_defaults(func=cmd_status)

    # Info command
    info_parser = subparsers.add_parser("info", help="Show dataset info")
    info_parser.set_defaults(func=cmd_info)

    # Clear command
    clear_parser = subparsers.add_parser("clear", help="Clear cache")
    clear_parser.add_argument(
        "which",
        choices=["all"] + list(DATASETS.keys()),
        help="Which cache to clear"
    )
    clear_parser.set_defaults(func=cmd_clear)

    # Inspect command
    inspect_parser = subparsers.add_parser("inspect", help="Inspect dataset contents")
    inspect_parser.add_argument(
        "dataset",
        choices=list(DATASETS.keys()),
        help="Dataset to inspect"
    )
    inspect_parser.set_defaults(func=cmd_inspect)

    # Load test command
    loadtest_parser = subparsers.add_parser("load-test", help="Test data loading")
    loadtest_parser.add_argument(
        "dataset",
        choices=list(DATASETS.keys()),
        help="Dataset to test"
    )
    loadtest_parser.set_defaults(func=cmd_load_test)

    args = parser.parse_args()

    if not args.command:
        parser.print_help()
        return 0

    try:
        return args.func(args)
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
