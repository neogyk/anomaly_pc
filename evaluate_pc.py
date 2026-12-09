"""
Evaluation script for Probabilistic Circuit model on anomaly detection.
Uses trained model to detect anomalies in signal and menu data.
Data loaded from /dev/disk4 cache via data_utils.
"""

import numpy as np
import pandas as pd
from pc_model import PCModel
from data_utils import load_as_numpy
import argparse
import matplotlib.pyplot as plt


def evaluate_dataset(model, dataset_key, title):
    """
    Evaluate the model on a specific dataset from /dev/disk4 cache.

    Args:
        model: Trained PCModel
        dataset_key: Key from data_utils.DATASETS (e.g., 'normal', 'signal', 'menu')
        title: Title for printing results
    """
    print(f"\nEvaluating on {title}...")

    # Load data from /dev/disk4 cache
    eval_data = load_as_numpy(dataset_key)

    # Compute anomaly scores
    scores, labels = model.detect_anomalies(eval_data)

    print(f"  - Samples: {len(eval_data)}")
    print(f"  - Anomalies: {labels.sum()} ({100*labels.sum()/len(labels):.1f}%)")
    print(f"  - Mean likelihood: {scores.mean():.6f}")
    print(f"  - Std likelihood: {scores.std():.6f}")
    print(f"  - Min likelihood: {scores.min():.6f}")
    print(f"  - Max likelihood: {scores.max():.6f}")

    return scores, labels


def plot_comparison(normal_scores, signal_scores, menu_scores, output_path="anomaly_scores.png"):
    """
    Plot likelihood scores comparison.

    Args:
        normal_scores: Scores from normal data
        signal_scores: Scores from signal data
        menu_scores: Scores from menu data
        output_path: Path to save the plot
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    axes[0].hist(normal_scores, bins=50, alpha=0.7, color='blue', edgecolor='black')
    axes[0].set_title('Normal Data')
    axes[0].set_xlabel('Log-Likelihood')
    axes[0].set_ylabel('Frequency')
    axes[0].axvline(np.median(normal_scores), color='red', linestyle='--', label='Median')
    axes[0].legend()

    axes[1].hist(signal_scores, bins=50, alpha=0.7, color='green', edgecolor='black')
    axes[1].set_title('Signal Data')
    axes[1].set_xlabel('Log-Likelihood')
    axes[1].set_ylabel('Frequency')
    axes[1].axvline(np.median(normal_scores), color='red', linestyle='--', label='Normal Threshold')
    axes[1].legend()

    axes[2].hist(menu_scores, bins=50, alpha=0.7, color='orange', edgecolor='black')
    axes[2].set_title('Menu Data')
    axes[2].set_xlabel('Log-Likelihood')
    axes[2].set_ylabel('Frequency')
    axes[2].axvline(np.median(normal_scores), color='red', linestyle='--', label='Normal Threshold')
    axes[2].legend()

    plt.tight_layout()
    plt.savefig(output_path, dpi=100)
    print(f"\nPlot saved to: {output_path}")
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Evaluate probabilistic circuit model")
    parser.add_argument("--model", type=str, default="pc_model.pkl", help="Path to trained model")
    parser.add_argument("--output", type=str, default="anomaly_scores.png", help="Output plot path")

    args = parser.parse_args()

    print("=" * 60)
    print("Probabilistic Circuit Model Evaluation")
    print("=" * 60)

    # Load the trained model
    print(f"\nLoading model from: {args.model}")
    model = PCModel()
    model.load_model(args.model)

    # Evaluate on different datasets (all from /dev/disk4 cache)
    # Normal data (training data - for reference)
    print("\n" + "=" * 60)
    print("Normal Data (Reference)")
    print("=" * 60)
    normal_scores, normal_labels = evaluate_dataset(
        model, "normal",
        "Normal Data (ZB_run396102)"
    )

    # Signal data
    print("\n" + "=" * 60)
    print("Signal Data")
    print("=" * 60)
    signal_scores, signal_labels = evaluate_dataset(
        model, "signal",
        "Signal Data (WtoTauto3Mu)"
    )

    # Menu data
    print("\n" + "=" * 60)
    print("Menu Data")
    print("=" * 60)
    menu_scores, menu_labels = evaluate_dataset(
        model, "menu",
        "Menu Data (WtoTauto3Mu-seeds)"
    )

    # Summary statistics
    print("\n" + "=" * 60)
    print("Summary Statistics")
    print("=" * 60)

    threshold = np.median(normal_scores)
    print(f"\nAnomaly Detection Threshold (median normal): {threshold:.6f}")

    signal_anomaly_rate = (signal_scores < threshold).sum() / len(signal_scores)
    menu_anomaly_rate = (menu_scores < threshold).sum() / len(menu_scores)

    print(f"\nSignal Data - Anomaly Detection Rate: {signal_anomaly_rate:.1%}")
    print(f"Menu Data - Anomaly Detection Rate: {menu_anomaly_rate:.1%}")

    # Create visualization
    try:
        plot_comparison(normal_scores, signal_scores, menu_scores, args.output)
    except Exception as e:
        print(f"Warning: Could not create plot: {e}")

    print("\n" + "=" * 60)
    print("Evaluation Complete")
    print("=" * 60)


if __name__ == "__main__":
    main()
